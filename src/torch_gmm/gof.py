"""Gaussian occupancy and PDF-weighted semantic aggregation."""

import math

import torch

from .gmm import (
    Cov_from_SR,
    Information_from_SR,
    LocalGMMDensityCudaFunction,
    LocalGMMDensityFunction,
    LocalGMMFeatCudaFunction,
    LocalGMMFeatFunction,
    _reorder_local_pairs,
    _resolve_local_agg_cuda_strategy,
    torch_aggregate1D,
)
from .torch_pairing import _C, find_pairs_3D


_PDF_FACTOR = (2.0 * math.pi) ** -1.5
_MIN_WEIGHT = 1e-9


def _empty_semantics(feat):
    channels = feat.shape[-1]
    if channels < 2:
        raise ValueError("feat must include at least one object and one empty channel")
    empty = feat.new_zeros((channels,))
    empty[:-1] = 1.0 / (channels - 1)
    return empty


def _global_agg_gof_ref(x, m, s, R, feat=None, opacity=None, pdf_factor=None):
    """Dense autograd oracle for tests; inputs include a batch dimension."""
    I = Information_from_SR(s, R)
    delta = x.detach().unsqueeze(-2) - m.unsqueeze(-3)
    mahal = (delta.unsqueeze(-2) @ I.unsqueeze(-4) @ delta.unsqueeze(-1))[..., 0, 0]
    kernel = torch.exp(-0.5 * mahal)
    occupancy = 1.0 - (1.0 - kernel).clamp_min(0.0).prod(dim=-1)
    density_sum = kernel.sum(dim=-1)
    if feat is None:
        return occupancy, None, density_sum

    if opacity is None:
        opacity = torch.ones_like(m[..., 0])
    opacity = opacity.reshape(m.shape[:-1])
    factor = _PDF_FACTOR * torch.linalg.det(I).sqrt() if pdf_factor is None else pdf_factor
    weight = kernel * (opacity * factor).unsqueeze(-2)
    weight_sum = weight.sum(dim=-1)
    numerator = (weight.unsqueeze(-1) * feat.unsqueeze(-3)).sum(dim=-2)
    semantic = torch.where(
        (weight_sum > _MIN_WEIGHT).unsqueeze(-1),
        numerator / weight_sum.clamp_min(_MIN_WEIGHT).unsqueeze(-1),
        _empty_semantics(feat),
    )
    return occupancy, semantic, density_sum


class _GOFOccupancyTorchFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kernel_pair, idx_pts, num_points):
        zero_pair = kernel_pair >= 1.0
        zero_count = torch_aggregate1D(
            num_points, zero_pair.to(torch.int32), idx_pts, reduce="sum",
        )
        log_pair = torch.where(zero_pair, 0.0, torch.log1p(-kernel_pair))
        log_nonzero = torch_aggregate1D(num_points, log_pair, idx_pts, reduce="sum")
        occupancy = torch.where(zero_count > 0, 1.0, -torch.expm1(log_nonzero))
        ctx.save_for_backward(kernel_pair, idx_pts, log_nonzero, zero_count)
        return occupancy

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_occupancy):
        kernel_pair, idx_pts, log_nonzero, zero_count = ctx.saved_tensors
        if grad_occupancy is None:
            return None, None, None
        zero_pair = kernel_pair >= 1.0
        excluded = torch.where(
            zero_count[idx_pts] == 0,
            torch.exp(log_nonzero[idx_pts] - torch.log1p(-kernel_pair.clamp(max=1.0 - 1e-12))),
            torch.where((zero_count[idx_pts] == 1) & zero_pair,
                        torch.exp(log_nonzero[idx_pts]), 0.0),
        )
        return grad_occupancy[idx_pts] * excluded, None, None


class _GOFOccupancyCudaFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kernel_pair, idx_pts, num_points, sorted_by_point):
        occupancy, log_nonzero, zero_count = _C.local_agg_gof_occupancy_forward(
            kernel_pair.contiguous().float(), idx_pts.contiguous().to(torch.int32),
            num_points, bool(sorted_by_point),
        )
        ctx.save_for_backward(kernel_pair, idx_pts, log_nonzero, zero_count)
        return occupancy

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_occupancy):
        kernel_pair, idx_pts, log_nonzero, zero_count = ctx.saved_tensors
        if grad_occupancy is None:
            return None, None, None, None
        (grad_pair,) = _C.local_agg_gof_occupancy_backward(
            grad_occupancy.contiguous().float(), kernel_pair, idx_pts,
            log_nonzero, zero_count,
        )
        return grad_pair, None, None, None


class _GOFWeightTorchFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kernel_pair, I, opacity, idx_pts, idx_gs, num_points, pdf_factor, sorted_by_point):
        use_pdf = pdf_factor is None
        factor = (_PDF_FACTOR * torch.linalg.det(I).sqrt() if use_pdf
                  else opacity.new_full(opacity.shape, pdf_factor))
        weight = kernel_pair * (opacity * factor)[idx_gs]
        weight_sum = torch_aggregate1D(num_points, weight, idx_pts, reduce="sum")
        active = weight_sum > _MIN_WEIGHT
        safe_sum = torch.where(active, weight_sum, 1.0)
        ctx.save_for_backward(kernel_pair, I, opacity, idx_gs, factor, weight)
        ctx.use_pdf = use_pdf
        ctx.mark_non_differentiable(safe_sum, active)
        return weight, safe_sum, active

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_weight, grad_safe_sum, grad_active):
        kernel_pair, I, opacity, idx_gs, factor, weight = ctx.saved_tensors
        if grad_weight is None:
            return (None,) * 8
        grad_kernel = grad_weight * (opacity * factor)[idx_gs]
        grad_opacity = torch_aggregate1D(
            opacity.shape[0], grad_weight * factor[idx_gs] * kernel_pair,
            idx_gs, reduce="sum",
        )
        grad_I = None
        if ctx.use_pdf:
            det_scale = torch_aggregate1D(
                opacity.shape[0], grad_weight * weight, idx_gs, reduce="sum",
            )
            grad_I = 0.5 * det_scale[:, None, None] * torch.linalg.inv(I).transpose(-1, -2)
        return grad_kernel, grad_I, grad_opacity, None, None, None, None, None


class _GOFWeightCudaFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kernel_pair, I, opacity, idx_pts, idx_gs, num_points, pdf_factor, sorted_by_point):
        use_pdf = pdf_factor is None
        weight, safe_sum, active, factor = _C.local_agg_gof_weight_forward(
            kernel_pair.contiguous().float(), I.contiguous().float(),
            opacity.contiguous().float(), idx_pts.contiguous().to(torch.int32),
            idx_gs.contiguous().to(torch.int32), num_points, use_pdf,
            1.0 if use_pdf else pdf_factor, _MIN_WEIGHT, bool(sorted_by_point),
        )
        ctx.save_for_backward(kernel_pair, I, opacity, idx_gs, factor, weight)
        ctx.use_pdf = use_pdf
        ctx.mark_non_differentiable(safe_sum, active)
        return weight, safe_sum, active

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_weight, grad_safe_sum, grad_active):
        kernel_pair, I, opacity, idx_gs, factor, weight = ctx.saved_tensors
        if grad_weight is None:
            return (None,) * 8
        grad_kernel, grad_I, grad_opacity = _C.local_agg_gof_weight_backward(
            grad_weight.contiguous().float(), kernel_pair.contiguous().float(),
            I.contiguous().float(), opacity.contiguous().float(),
            idx_gs.contiguous().to(torch.int32), factor.contiguous().float(),
            weight.contiguous().float(), ctx.use_pdf,
        )
        return grad_kernel, grad_I if ctx.use_pdf else None, grad_opacity, None, None, None, None, None


class _GOFSemanticTorchFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, semantic, active):
        ctx.save_for_backward(active)
        return torch.where(active[:, None], semantic, _empty_semantics(semantic))

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_semantic):
        (active,) = ctx.saved_tensors
        return grad_semantic * active[:, None], None


class _GOFSemanticCudaFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, semantic, active):
        ctx.save_for_backward(active)
        return _C.local_agg_gof_semantic_forward(semantic.contiguous().float(), active.contiguous())

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_semantic):
        (active,) = ctx.saved_tensors
        return _C.local_agg_gof_semantic_backward(grad_semantic.contiguous().float(), active), None


def local_agg_gof(
    x, m, s, R, feat=None, opacity=None, num_sigma=3,
    axes_order=(2, 0, 1), ret_idx=False, mahal_filter=False,
    perf_mode="train", pair_sort_mode=None, recompute_backward=None,
    pdf_factor=None, backend="auto",
):
    """Return occupancy, weighted semantics, and the raw kernel sum.

    ``feat`` contains per-Gaussian semantic probabilities, with the empty
    class last. ``pdf_factor=None`` uses the Gaussian PDF coefficient;
    a positive constant replaces it for every Gaussian. No gradient is
    propagated to query points or pair selection. ``backend`` selects the
    torch or CUDA pair aggregation path.
    """
    if feat is not None and feat.shape[0] != m.shape[0]:
        raise ValueError("feat and m must have the same Gaussian count")
    if feat is not None and (feat.ndim != 2 or feat.shape[1] < 2):
        raise ValueError("feat must be [G, C] with at least two channels")
    if backend not in ("auto", "torch", "cuda"):
        raise ValueError("backend must be one of: 'auto', 'torch', 'cuda'")
    if pdf_factor is not None:
        pdf_factor = float(pdf_factor)
        if not math.isfinite(pdf_factor) or pdf_factor <= 0:
            raise ValueError("pdf_factor must be a positive finite constant")
    if opacity is None:
        opacity = m.new_ones((m.shape[0],))
    else:
        opacity = opacity.reshape(-1)
        if opacity.shape[0] != m.shape[0]:
            raise ValueError("opacity and m must have the same Gaussian count")
    if any(t.device != x.device for t in (m, s, R, opacity)) or (
        feat is not None and feat.device != x.device
    ):
        raise ValueError("all inputs must be on the same device")

    use_cuda = backend == "cuda" or (backend == "auto" and _C is not None and x.is_cuda)
    if use_cuda and (_C is None or not x.is_cuda):
        raise RuntimeError("backend='cuda' requires CUDA tensors and a built torch_gmm._C extension")
    I = Information_from_SR(s, R)
    idx_pts, idx_gs = find_pairs_3D(
        x.detach(), m.detach(), Cov_from_SR(s.detach(), R.detach()),
        num_sigma=num_sigma, axes_order=axes_order, mahal_filter=mahal_filter,
        backend="cuda" if use_cuda else "torch", iCovs=I.detach(),
    )
    if use_cuda:
        pair_sort_mode, recompute_backward = _resolve_local_agg_cuda_strategy(
            perf_mode, pair_sort_mode, recompute_backward,
        )
        idx_pts, idx_gs = _reorder_local_pairs(
            idx_pts, idx_gs, m.shape[0], pair_sort_mode,
        )
        sorted_by_point = pair_sort_mode in ("point", "point_gaussian")
        density_sum, kernel_pair = LocalGMMDensityCudaFunction.apply(
            x, m, I, idx_pts, idx_gs, recompute_backward, sorted_by_point,
        )
    else:
        sorted_by_point = False
        density_sum, kernel_pair = LocalGMMDensityFunction.apply(
            x, idx_pts, m, I, idx_gs,
        )

    if use_cuda:
        occupancy = _GOFOccupancyCudaFunction.apply(
            kernel_pair, idx_pts, x.shape[0], sorted_by_point,
        )
    else:
        occupancy = _GOFOccupancyTorchFunction.apply(kernel_pair, idx_pts, x.shape[0])
    semantic = None
    if feat is not None:
        if use_cuda:
            weight_pair, safe_sum, active = _GOFWeightCudaFunction.apply(
                kernel_pair, I, opacity, idx_pts, idx_gs, x.shape[0], pdf_factor, sorted_by_point,
            )
            raw_semantic = LocalGMMFeatCudaFunction.apply(
                weight_pair, safe_sum, feat, idx_pts, idx_gs, True, sorted_by_point, 0.0,
            )
            semantic = _GOFSemanticCudaFunction.apply(raw_semantic, active)
        else:
            weight_pair, safe_sum, active = _GOFWeightTorchFunction.apply(
                kernel_pair, I, opacity, idx_pts, idx_gs, x.shape[0], pdf_factor, False,
            )
            raw_semantic = LocalGMMFeatFunction.apply(
                weight_pair, safe_sum, feat, idx_pts, idx_gs, True, 0.0,
            )
            semantic = _GOFSemanticTorchFunction.apply(raw_semantic, active)

    if ret_idx:
        return occupancy, semantic, density_sum, idx_pts, idx_gs
    return occupancy, semantic, density_sum
