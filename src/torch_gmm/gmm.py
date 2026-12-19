
import torch
from torch import Tensor
import torch.nn.functional as F


from .torch_pairing import find_pairs_3D, _C


E = 1e-8


def _disable_dynamo_if_available(fn):
    if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
        return torch.compiler.disable(fn)
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "disable"):
        return torch._dynamo.disable(fn)
    return fn

def compute_mahalanobis_sqdist(x, m, I, ret_d=False):
    d = (x.unsqueeze(-2) - m.unsqueeze(-3))[..., None]           # [B, P, G, 3, 1]
    # [B, P, G, 1, 3]  @  [B, 1, G, 3, 3]  @  [B, P, G, 3, 1]  =>  [B, P, G, 1, 1]
    mdist = (d.transpose(-1, -2) @ I.unsqueeze(-4) @ d)          # [B, P, G, 1, 1]
    
    if not ret_d:
        return mdist[..., 0]                                     # [B, P, G, 1]
    else:
        return mdist[..., 0], d[..., 0]                          # [B, P, G, 1], [B, P, G, 3]


def _global_agg_gmm_fwd0(x, m, I, o, feat, sum_=True):
    _density = torch.exp(-0.5 * compute_mahalanobis_sqdist(x, m, I))
                                                                 # [B, P, G, 1]
    if sum_:
        density = _density.sum([-2, -1])                         # [B, P]
    else:
        density = _density                                       # [B, P, G, 1]
    
    if feat is not None:
        odensity = _density
        if o is not None:
            odensity = o.unsqueeze(-3) * _density                # [B, P, G, 1]
        sum_odensity = odensity.sum(-2, keepdim=True)            # [B, P, 1, 1]
        if sum_:
            sum_odensity = sum_odensity[..., 0]                  # [B, P, 1]
            # [B, P, G, 1]  *  [B, 1, G, C]  =>  [B, P, G, C]  =>  [B, P, C]
            feat_wsum = (odensity * feat.unsqueeze(-3)).sum(-2) / (sum_odensity + E) # [B, P, C]
        else:
            # [B, P, G, 1]  *  [B, 1, G, C]   =>   [B, P, G, C]   =>  [B, P, G, C]
            feat_w = (odensity * feat.unsqueeze(-3)) / (sum_odensity + E) # [B, P, G, C]
    del odensity, sum_odensity
            
    if feat is not None:
        return density, feat_wsum if sum_ else feat_w
    else:
        return density


def _global_agg_gmm_fwd(x, m, I, o, feat, sum_=True, normalize_feat=True):
    sq_dist = compute_mahalanobis_sqdist(x, m, I)
    log_density = -0.5 * sq_dist

    if o is not None:
        log_density = log_density + torch.log(o.unsqueeze(-3) + 1e-10)

    if sum_:
        # sum over gaussian and the last dummy dim for feature channels
        density = torch.exp(torch.logsumexp(log_density, dim=[-2, -1]))
    else:
        density = torch.exp(log_density)

    feat_w = None
    feat_wsum = None
    if feat is not None:
        if normalize_feat:
            log_sum_density = torch.logsumexp(log_density, dim=-2, keepdim=True)
            feat_density = torch.exp(log_density - log_sum_density)
        else:
            feat_density = torch.exp(log_density)
        
        # [..., P, G, 1] * [..., 1, G, C] -> [..., P, G, C]
        feat_w = feat_density * feat.unsqueeze(-3)
        
        if sum_:
            feat_wsum = feat_w.sum(-2)

    if feat is not None:
        return density, feat_wsum if sum_ else feat_w
    else:
        return density


def Cov_from_SR(S, R):
    """_summary_

    S (Tensor): [..., M, 3], scales along local axes
    R (Tensor): [..., M, 3, 3], rotation from local to others
    """
    SR_T = S.unsqueeze(-1) * R.transpose(-1, -2)
    Cov = SR_T.transpose(-1, -2) @ SR_T # syrk
    
    return Cov


def Information_from_SR(S, R):
    SR_T = S.reciprocal().unsqueeze(-1) * R.transpose(-1, -2)
    I = SR_T.transpose(-1, -2) @ SR_T # syrk

    return I


def SR_to_6d(scales: torch.Tensor, rotations: torch.Tensor) -> torch.Tensor:
    """
    Args:
        scales:    [..., M, 3]
        rotations: [..., M, 3, 3]

    Returns:
        info_6d:   [..., M, 6]  (xx, yy, zz, xy, xz, yz)
    """
    inv_s2 = scales.reciprocal().square()  # [..., M, 3]

    # I = R * diag(inv_s2) * R^T
    I = torch.einsum(
        '...mij,...mj,...mkj->...mik',
        rotations, inv_s2, rotations
    )  # [..., M, 3, 3]

    return torch.stack(
        (
            I[..., 0, 0],
            I[..., 1, 1],
            I[..., 2, 2],
            I[..., 0, 1],
            I[..., 0, 2],
            I[..., 1, 2],
        ),
        dim=-1
    )


@torch.compile
def global_agg_gmm(x, m, s, R, o, feat, normalize_feat=True):
    """
    Kernel volume-weighted Gaussian Mixture Model (GMM) aggregation.
    
    Notes:
        The output likelihoods would not be normalized.
        They are normalized only in the loss function.
    """
    # xyz  [B, P, 3]
    # m    [B, G, 3]
    # s    [B, G, 3]
    # R    [B, G, 3, 3] # world to local rotation
    # feat [B, G, C]
    # density [B, P]
    # feat_wsum  [B, P, C]
    
    I = Information_from_SR(s, R)
    
    return _global_agg_gmm_fwd(x, m, I, o, feat, normalize_feat=normalize_feat)


class GlobalGMMDensityFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, m, I):
        """Geometry path: compute per-gaussian density without opacity."""
        geo_density = _global_agg_gmm_fwd(x, m, I, o=None, feat=None, sum_=False)
        ctx.save_for_backward(x, m, I, geo_density)
        return geo_density

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_geo_density):
        x, m, I, geo_density = ctx.saved_tensors

        grad_w = grad_geo_density
        grad_exp = grad_w * geo_density
        grad_exp = grad_exp.unsqueeze(-1)

        d = (x.unsqueeze(-2) - m.unsqueeze(-3))[..., None]
        I_expanded = I.unsqueeze(-4)

        grad_m = (grad_exp * (I_expanded @ d)).sum(dim=[-4, -1])
        grad_I = (grad_exp * -0.5 * (d @ d.transpose(-1, -2))).sum(dim=-4)

        del grad_w, grad_exp, d, I_expanded

        # As requested, do not propagate gradient to x.
        return None, grad_m, grad_I


class GlobalGMMFeatFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, geo_density, feat, normalize_feat=True):
        """Feature path: aggregate density and feature from geometric density only."""
        density = geo_density.sum([-2, -1])

        feat_wsum = None
        D = geo_density.sum(-2, keepdim=True) + E
        if feat is not None:
            feat_wsum = (geo_density * feat.unsqueeze(-3)).sum(-2)
            if normalize_feat:
                feat_wsum = feat_wsum / D[..., 0]

        saved_feat = feat if feat is not None else geo_density.new_empty(0)
        saved_feat_wsum = feat_wsum if feat_wsum is not None else geo_density.new_empty(0)
        ctx.save_for_backward(geo_density, D, saved_feat, saved_feat_wsum)
        ctx.has_feat = feat is not None
        ctx.normalize_feat = bool(normalize_feat)

        return density, feat_wsum

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_density, grad_feat_wsum):
        geo_density, D, feat, feat_wsum = ctx.saved_tensors
        has_feat = ctx.has_feat
        normalize_feat = ctx.normalize_feat

        if grad_density is None:
            grad_geo_density = geo_density.new_zeros(geo_density.shape)
        else:
            grad_geo_density = grad_density[..., None, None]
        grad_feat = None

        if has_feat and grad_feat_wsum is not None:
            if normalize_feat:
                inv_D = 1.0 / D
                grad_feat = (grad_feat_wsum.unsqueeze(-2) * (geo_density * inv_D)).sum(dim=-3)

                diff = feat.unsqueeze(-3) - feat_wsum.unsqueeze(-2)
                grad_from_feat = (grad_feat_wsum.unsqueeze(-2) * diff).sum(dim=-1, keepdim=True)
                grad_geo_density = grad_geo_density + grad_from_feat * inv_D
                del inv_D, diff, grad_from_feat
            else:
                grad_feat = (grad_feat_wsum.unsqueeze(-2) * geo_density).sum(dim=-3)
                grad_from_feat = (
                    grad_feat_wsum.unsqueeze(-2) * feat.unsqueeze(-3)
                ).sum(dim=-1, keepdim=True)
                grad_geo_density = grad_geo_density + grad_from_feat
                del grad_from_feat

        return grad_geo_density, grad_feat, None


@torch.compile
def global_agg_gmm_mgrad(x, m, s, R, feat, chunk_size=4096*2, normalize_feat=True):
    I = Information_from_SR(s, R)
    
    cs = chunk_size
    list_density = []
    list_feat = []
    for i in range(0, x.shape[1], cs):
        x_chunk = x[:, i : i + cs]
        geo_density_chunk = GlobalGMMDensityFunction.apply(x_chunk, m, I)
        density_chunk, feat_chunk = GlobalGMMFeatFunction.apply(
            geo_density_chunk,
            feat,
            normalize_feat,
        )

        if feat is not None:
            list_feat.append(feat_chunk)
            del feat_chunk

        list_density.append(density_chunk)
        del geo_density_chunk, density_chunk, x_chunk
    density = torch.cat(list_density, dim=-1)
    del list_density
    
    if feat is not None:
        feat_wsum = torch.cat(list_feat, dim=-2)
        del list_feat
        return density, feat_wsum
    else:
        return density


# ------------------------------------ LOCAL GMM AGGREGATOR ------------------------------------ #
def torch_aggregate1D(numel: int, src: Tensor, index: Tensor, reduce):
    assert index.ndim == 1, "index must be 1D tensor"
    assert reduce == "sum", "only sum reduction is supported"

    out = src.new_zeros((numel, *src.shape[1:]))
    return out.index_add_(0, index, src)


def _local_agg_gmm_point_geo(x, m, I, idx_pts=..., idx_gs=..., ret_d=False):
    d = x[idx_pts] - m[idx_gs]  # [M1, 3]
        
    # [M1, 1, 3] @ [M1, 3, 3] @ [M1, 3, 1] => [M1, 1, 1] => [M1,]
    # ls_term = -0.5 * (d[:,None,:] @ I @ d[..., None])[:, 0, 0]
    # Below is way faster than the above
    I = I[idx_gs]
    score = (
        # 对角线项
        d[:, 0]**2 * I[:, 0, 0] +
        d[:, 1]**2 * I[:, 1, 1] + 
        d[:, 2]**2 * I[:, 2, 2] +
        # 非对角线项*2
        2 * d[:, 0] * I[:, 0, 1] * d[:, 1] +
        2 * d[:, 0] * I[:, 0, 2] * d[:, 2] +
        2 * d[:, 1] * I[:, 1, 2] * d[:, 2]
    )
    del I
    if not ret_d:
        del d
    
    ##
    # ls_term = -0.5 * result
    # density = torch.exp(ls_term) # [M1,]
    score.mul_(-0.5)
    score.exp_()
    density = score
    
    if ret_d:
        return density, d
    else:
        return density


def _local_agg_gmm_point_feat(density, density_agg, feat, idx_pts, idx_gs, normalize_feat=True, eps=E):
    numel_out = density_agg.shape[0]

    feat_wsum = None
    density = density[:, None]          # [M1, 1]
    if feat is not None:
        feat = feat[idx_gs]
        
        # [numel_out, C]
        ##
        # feat_w = odensity * feat
        feat *= density
        feat_w = feat
        ##
        feat_wsum = torch_aggregate1D(numel_out, feat_w, idx_pts, reduce='sum')
        if normalize_feat:
            feat_wsum = feat_wsum / (density_agg[..., None] + eps)

    return feat_wsum


def _local_agg_gmm_point_fwd(x, m, I, feat, idx_pts, idx_gs, normalize_feat=True):
    density = _local_agg_gmm_point_geo(x, m, I, idx_pts, idx_gs)
    density_sum = torch_aggregate1D(x.shape[0], density, idx_pts, reduce='sum')
    
    feat_wsum = _local_agg_gmm_point_feat(
        density,
        density_sum,
        feat,
        idx_pts,
        idx_gs,
        normalize_feat=normalize_feat,
    )
    
    return density_sum, feat_wsum


class LocalGMMDensityFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, idx_pts, m, I, idx_gs):
        density = _local_agg_gmm_point_geo(x, m, I, idx_pts, idx_gs)
        density_sum = torch_aggregate1D(x.shape[0], density, idx_pts, reduce='sum')

        ctx.save_for_backward(x, m, I, idx_pts, idx_gs, density)

        return density_sum, density
    
    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_den, grad_density):
        x, m, I, idx_pts, idx_gs, density = ctx.saved_tensors

        num_gs = m.shape[0]

        grad_w = grad_den[idx_pts]
        if grad_density is not None:
            grad_w = grad_w + grad_density

        grad_exp_common = (grad_w * density)[:, None]

        _, d = _local_agg_gmm_point_geo(x, m, I, idx_pts=idx_pts, idx_gs=idx_gs, ret_d=True)

        grad_m = grad_exp_common * (I[idx_gs] @ d[..., None])[..., 0]
        grad_m = torch_aggregate1D(num_gs, grad_m, idx_gs, reduce='sum')
        
        grad_I = (grad_exp_common * -0.5)[..., None] * (d[..., None] @ d[:, None, :])
        del d, grad_exp_common, grad_w
        grad_I = torch_aggregate1D(num_gs, grad_I, idx_gs, reduce='sum')

        return None, None, grad_m, grad_I, None


class LocalGMMFeatFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, density, density_sum, feat, idx_pts, idx_gs, normalize_feat=True, eps=E):
        feat_wsum = _local_agg_gmm_point_feat(
            density,
            density_sum,
            feat,
            idx_pts,
            idx_gs,
            normalize_feat=normalize_feat,
            eps=eps,
        )

        ctx.save_for_backward(density, density_sum, feat, idx_pts, idx_gs, feat_wsum)
        ctx.normalize_feat = bool(normalize_feat)
        ctx.eps = float(eps)

        return feat_wsum

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_feat):
        density, density_sum, feat, idx_pts, idx_gs, feat_wsum = ctx.saved_tensors
        normalize_feat = ctx.normalize_feat

        num_gs = feat.shape[0]
        if grad_feat is None:
            return density.new_zeros(density.shape), None, feat.new_zeros(feat.shape), None, None, None, None

        grad_feat_pt = grad_feat[idx_pts]

        if normalize_feat:
            D = density_sum[idx_pts, None]
            inv_D = 1.0 / (D + ctx.eps)

            feat_diff = feat[idx_gs] - feat_wsum[idx_pts]
            grad_density = (grad_feat_pt * feat_diff).sum(dim=-1, keepdim=True) * inv_D
            grad_density = grad_density[:, 0]

            weight = density[:, None] * inv_D
            grad_feat_per = grad_feat_pt * weight
        else:
            grad_density = (grad_feat_pt * feat[idx_gs]).sum(dim=-1)
            grad_feat_per = grad_feat_pt * density[:, None]

        grad_feat_out = torch_aggregate1D(num_gs, grad_feat_per, idx_gs, reduce='sum')

        return grad_density, None, grad_feat_out, None, None, None, None


class LocalGMMDensityCudaFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, m, I, idx_pts, idx_gs, recompute_backward=False, sorted_by_point=False):
        if _C is None:
            raise RuntimeError(
                "torch_gmm._C is not available. Build extension first with: pip install -e ."
            )

        x_f = x.contiguous().float()
        m_f = m.contiguous().float()
        I_f = I.contiguous().float()
        idx_pts_i = idx_pts.contiguous().to(torch.int32)
        idx_gs_i = idx_gs.contiguous().to(torch.int32)

        density_sum, density_pair = _C.local_agg_gmm_density_forward(
            x_f,
            m_f,
            I_f,
            idx_pts_i,
            idx_gs_i,
            bool(sorted_by_point),
        )

        ctx.recompute_backward = bool(recompute_backward)
        ctx.sorted_by_point = bool(sorted_by_point)
        if ctx.recompute_backward:
            ctx.save_for_backward(x_f, m_f, I_f, idx_pts_i, idx_gs_i)
        else:
            ctx.save_for_backward(x_f, m_f, I_f, idx_pts_i, idx_gs_i, density_pair)

        return density_sum, density_pair

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_density, grad_density_pair):
        if grad_density is None and grad_density_pair is None:
            return None, None, None, None, None, None, None

        if ctx.recompute_backward:
            x, m, I, idx_pts, idx_gs = ctx.saved_tensors
            _, density_pair = _C.local_agg_gmm_density_forward(
                x,
                m,
                I,
                idx_pts,
                idx_gs,
                bool(ctx.sorted_by_point),
            )
        else:
            x, m, I, idx_pts, idx_gs, density_pair = ctx.saved_tensors

        if grad_density is None:
            grad_density_f = x.new_zeros((x.shape[0],))
        else:
            grad_density_f = grad_density.contiguous().float()
        if grad_density_pair is None:
            grad_density_pair_f = density_pair.new_empty((0,))
            has_grad_density_pair = False
        else:
            grad_density_pair_f = grad_density_pair.contiguous().float()
            has_grad_density_pair = True

        grad_m, grad_I = _C.local_agg_gmm_density_backward(
            grad_density_f,
            grad_density_pair_f,
            x,
            m,
            I,
            idx_pts,
            idx_gs,
            density_pair,
            has_grad_density_pair,
        )

        # Symmetrize grad_I: information matrix is symmetric, so its gradient should be too.
        # atomicAdd accumulation in CUDA can break symmetry due to float rounding.
        grad_I = (grad_I + grad_I.transpose(-1, -2)) * 0.5

        return None, grad_m, grad_I, None, None, None, None


class LocalGMMFeatCudaFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, density_pair, density_sum, feat, idx_pts, idx_gs, normalize_feat=True, sorted_by_point=False, eps=E):
        if _C is None:
            raise RuntimeError(
                "torch_gmm._C is not available. Build extension first with: pip install -e ."
            )

        density_pair_f = density_pair.contiguous().float()
        density_sum_f = density_sum.contiguous().float()
        feat_f = feat.contiguous().float()
        idx_pts_i = idx_pts.contiguous().to(torch.int32)
        idx_gs_i = idx_gs.contiguous().to(torch.int32)

        (feat_wsum,) = _C.local_agg_gmm_feat_forward(
            density_pair_f,
            density_sum_f,
            feat_f,
            idx_pts_i,
            idx_gs_i,
            float(eps),
            bool(normalize_feat),
            bool(sorted_by_point),
        )

        ctx.normalize_feat = bool(normalize_feat)
        ctx.eps = float(eps)
        ctx.save_for_backward(
            density_pair_f,
            density_sum_f,
            feat_f,
            idx_pts_i,
            idx_gs_i,
            feat_wsum,
        )

        return feat_wsum

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_feat):
        density_pair, density_sum, feat, idx_pts, idx_gs, feat_wsum = ctx.saved_tensors

        if grad_feat is None:
            return density_pair.new_zeros(density_pair.shape), None, feat.new_zeros(feat.shape), None, None, None, None, None, None

        grad_feat_f = grad_feat.contiguous().float()
        grad_density_pair, grad_feat_out = _C.local_agg_gmm_feat_backward(
            grad_feat_f,
            density_pair,
            density_sum,
            feat,
            idx_pts,
            idx_gs,
            feat_wsum,
            ctx.eps,
            bool(ctx.normalize_feat),
        )

        return grad_density_pair, None, grad_feat_out, None, None, None, None, None


class LocalGMMTrainCudaFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        m,
        I,
        feat,
        idx_pts,
        idx_gs,
        recompute_backward=False,
        sorted_by_point=False,
        normalize_feat=True,
    ):
        if _C is None:
            raise RuntimeError(
                "torch_gmm._C is not available. Build extension first with: pip install -e ."
            )

        x_f = x.contiguous().float()
        m_f = m.contiguous().float()
        I_f = I.contiguous().float()
        feat_f = feat.contiguous().float()
        idx_pts_i = idx_pts.contiguous().to(torch.int32)
        idx_gs_i = idx_gs.contiguous().to(torch.int32)

        density_sum, feat_wsum, density_pair = _C.local_agg_gmm_forward(
            x_f,
            m_f,
            I_f,
            feat_f,
            idx_pts_i,
            idx_gs_i,
            float(E),
            bool(sorted_by_point),
            bool(normalize_feat),
        )

        ctx.recompute_backward = bool(recompute_backward)
        ctx.sorted_by_point = bool(sorted_by_point)
        ctx.normalize_feat = bool(normalize_feat)
        if ctx.recompute_backward:
            ctx.save_for_backward(
                x_f,
                m_f,
                I_f,
                feat_f,
                idx_pts_i,
                idx_gs_i,
                density_sum,
            )
        else:
            ctx.save_for_backward(
                x_f,
                m_f,
                I_f,
                feat_f,
                idx_pts_i,
                idx_gs_i,
                density_pair,
                density_sum,
                feat_wsum,
            )

        return density_sum, feat_wsum

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_density, grad_feat):
        if ctx.recompute_backward:
            (
                x,
                m,
                I,
                feat,
                idx_pts,
                idx_gs,
                density_sum,
            ) = ctx.saved_tensors
            _, feat_wsum, density_pair = _C.local_agg_gmm_forward(
                x,
                m,
                I,
                feat,
                idx_pts,
                idx_gs,
                float(E),
                bool(ctx.sorted_by_point),
                bool(ctx.normalize_feat),
            )
        else:
            (
                x,
                m,
                I,
                feat,
                idx_pts,
                idx_gs,
                density_pair,
                density_sum,
                feat_wsum,
            ) = ctx.saved_tensors

        grad_density_f = grad_density.contiguous().float()
        grad_feat_f = grad_feat.contiguous().float()

        grad_m, grad_I, grad_feat_out = _C.local_agg_gmm_backward(
            grad_density_f,
            grad_feat_f,
            x,
            m,
            I,
            feat,
            idx_pts,
            idx_gs,
            density_pair,
            density_sum,
            feat_wsum,
            float(E),
            bool(ctx.normalize_feat),
        )

        # Symmetrize grad_I: information matrix is symmetric, so its gradient should be too.
        # atomicAdd accumulation in CUDA can break symmetry due to float rounding.
        grad_I = (grad_I + grad_I.transpose(-1, -2)) * 0.5

        return None, grad_m, grad_I, grad_feat_out, None, None, None, None, None


class LocalGMMInferCudaFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, m, I, feat, idx_pts, idx_gs, sorted_by_point=False, normalize_feat=True):
        if _C is None:
            raise RuntimeError(
                "torch_gmm._C is not available. Build extension first with: pip install -e ."
            )

        x_f = x.contiguous().float()
        m_f = m.contiguous().float()
        I_f = I.contiguous().float()
        feat_f = feat.contiguous().float()
        idx_pts_i = idx_pts.contiguous().to(torch.int32)
        idx_gs_i = idx_gs.contiguous().to(torch.int32)

        density_sum, feat_wsum = _C.local_agg_gmm_forward_infer(
            x_f,
            m_f,
            I_f,
            feat_f,
            idx_pts_i,
            idx_gs_i,
            float(E),
            bool(sorted_by_point),
            bool(normalize_feat),
        )

        ctx.normalize_feat = bool(normalize_feat)
        ctx.save_for_backward(
            x_f,
            m_f,
            I_f,
            feat_f,
            idx_pts_i,
            idx_gs_i,
            density_sum,
            feat_wsum,
        )

        return density_sum, feat_wsum

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_density, grad_feat):
        (
            x,
            m,
            I,
            feat,
            idx_pts,
            idx_gs,
            density_sum,
            feat_wsum,
        ) = ctx.saved_tensors

        grad_density_f = grad_density.contiguous().float()
        grad_feat_f = grad_feat.contiguous().float()

        grad_m, grad_I, grad_feat_out = _C.local_agg_gmm_backward_infer(
            grad_density_f,
            grad_feat_f,
            x,
            m,
            I,
            feat,
            idx_pts,
            idx_gs,
            density_sum,
            feat_wsum,
            float(E),
            bool(ctx.normalize_feat),
        )

        # Symmetrize grad_I: information matrix is symmetric, so its gradient should be too.
        # atomicAdd accumulation in CUDA can break symmetry due to float rounding.
        grad_I = (grad_I + grad_I.transpose(-1, -2)) * 0.5

        return None, grad_m, grad_I, grad_feat_out, None, None, None, None


def _reorder_local_pairs(idx_pts, idx_gs, num_gs, mode):
    if mode == 'none' or idx_pts.numel() == 0:
        return idx_pts, idx_gs
    if mode == 'point':
        order = torch.argsort(idx_pts)
        return idx_pts[order], idx_gs[order]
    if mode == 'point_gaussian':
        key = idx_pts.to(torch.int64) * int(num_gs) + idx_gs.to(torch.int64)
        order = torch.argsort(key)
        return idx_pts[order], idx_gs[order]
    raise ValueError("pair_sort_mode must be one of: 'none', 'point', 'point_gaussian'")


def _resolve_local_agg_cuda_strategy(perf_mode, pair_sort_mode, recompute_backward):
    if perf_mode not in ('train', 'infer'):
        raise ValueError("perf_mode must be one of: 'train', 'infer'")

    default_pair_sort = 'point' if perf_mode == 'train' else 'none'
    default_recompute = False if perf_mode == 'train' else True

    resolved_pair_sort = default_pair_sort if pair_sort_mode is None else pair_sort_mode
    resolved_recompute = default_recompute if recompute_backward is None else bool(recompute_backward)

    return resolved_pair_sort, resolved_recompute


@torch.compile
def local_agg_gmm_torch(
    x,
    m,
    s,
    R,
    feat,
    num_sigma=3,
    axes_order=[2,0,1],
    ret_idx=False,
    mahal_filter=False,
    normalize_feat=True,
):
    """
    Kernel volume-weighted Gaussian Mixture Model (GMM) aggregation.
    
    Notes:
        The output likelihoods would not be normalized.
        They are normalized only in the loss function.
    """
    # xyz [P, 3]
    # m   [G, 3]
    # s   [G, 3]
    # R   [G, 3, 3] # world to local rotation
    # feature [G, C]
    
    Covs = Cov_from_SR(s, R)
    I = Information_from_SR(s, R)
    # chunk_size = 4096*(1**1)
    # if x.shape[0] > int(chunk_size*1.5):
    if False:
        list_idx_pts, list_idx_gs = [], []
        for i in range(0, x.shape[0], chunk_size):
            x_sub = x[i : i + chunk_size]
            idx_pts, idx_gs = find_pairs_3D(
                x_sub,
                m,
                Covs,
                num_sigma=num_sigma,
                axes_order=axes_order,
                backend='torch',
                iCovs=I,
            )
            list_idx_pts.append(idx_pts + i)
            list_idx_gs.append(idx_gs)
        idx_pts = torch.cat(list_idx_pts, dim=0)
        idx_gs  = torch.cat(list_idx_gs,  dim=0)
    else:
        idx_pts, idx_gs = find_pairs_3D(
            x,
            m,
            Covs,
            num_sigma=num_sigma,
            axes_order=axes_order,
            mahal_filter=mahal_filter,
            backend='torch',
            iCovs=I,
        )
    densities, density = LocalGMMDensityFunction.apply(x, idx_pts, m, I, idx_gs)
    feats = None
    if feat is not None:
        feats = LocalGMMFeatFunction.apply(
            density,
            densities,
            feat,
            idx_pts,
            idx_gs,
            normalize_feat,
            E,
        )
    del density
    
    if ret_idx:
        return densities, feats, idx_pts, idx_gs
    else:
        return densities, feats


@torch.compile
def local_agg_gmm_chunk(
    x,
    m,
    s,
    R,
    feat,
    num_sigma=3,
    axes_order=[2,0,1],
    ret_idx=False,
    chunk_size=1024*16,
    normalize_feat=True,
):
    """
    Kernel volume-weighted Gaussian Mixture Model (GMM) aggregation.
    
    Notes:
        The output likelihoods would not be normalized.
        They are normalized only in the loss function.
    """
    # xyz [P, 3]
    # m   [G, 3]
    # s   [G, 3]
    # R   [G, 3, 3] # world to local rotation
    # feature [G, C]
    
    Covs = Cov_from_SR(s, R)
    I = Information_from_SR(s, R)
    cs1 = chunk_size if chunk_size > 1 else int(x.shape[0] * chunk_size)

    list_idx_pts,list_idx_gs = [], []
    for i in range(0, x.shape[0], cs1):
        x_sub = x[i:i+cs1]
        idx_pts, idx_gs = find_pairs_3D(
            x_sub,
            m,
            Covs,
            num_sigma=num_sigma,
            axes_order=axes_order,
            backend='torch',
            iCovs=I,
        )
        list_idx_pts.append(idx_pts + i)
        list_idx_gs.append(idx_gs)

    idx_pts = torch.cat(list_idx_pts, dim=0)
    del list_idx_pts
    idx_gs  = torch.cat(list_idx_gs,  dim=0)
    del list_idx_gs

    # idx_pts_sorted, sort_order = torch.sort(idx_pts)
    # del idx_pts
    # idx_gs_sorted = idx_gs[sort_order]
    # del idx_gs, sort_order
    # TODO Why sorting??? Maybe just to increate cache hits if idx_pts's are contiguous.
    idx_pts_sorted = idx_pts
    idx_gs_sorted  = idx_gs
    

    # chunked aggregation
    # limit the max chunk size to avoid OOM
    cs2 = cs1 * 8
    densities = torch.zeros([x.shape[0]], dtype=x.dtype, device=x.device)
    feats = None if feat is None else torch.zeros([x.shape[0], feat.shape[1]], dtype=feat.dtype, device=feat.device)
    for i in range(0, idx_pts_sorted.shape[0], cs2):
        idx_pts_chunk = idx_pts_sorted[i:i+cs2]
        idx_gs_chunk = idx_gs_sorted[i:i+cs2]

        densities_chunk, density_chunk = LocalGMMDensityFunction.apply(
            x, idx_pts_chunk,
            m, I, idx_gs_chunk
        )

        densities = densities + densities_chunk
        if feat is not None:
            feats_chunk = LocalGMMFeatFunction.apply(
                density_chunk,
                densities_chunk,
                feat,
                idx_pts_chunk,
                idx_gs_chunk,
                normalize_feat,
                E,
            )
            feats = feats + feats_chunk
            del feats_chunk
        del densities_chunk, density_chunk, idx_pts_chunk, idx_gs_chunk

    if ret_idx:
        return densities, feats, idx_pts_sorted, idx_gs_sorted
    else:
        return densities, feats


def local_agg_gmm_cuda(
    x,
    m,
    s,
    R,
    feat,
    num_sigma=3,
    axes_order=[2,0,1],
    ret_idx=False,
    mahal_filter=False,
    perf_mode='train',
    pair_sort_mode=None,
    recompute_backward=None,
    normalize_feat=True,
):
    """
    CUDA local GMM aggregation.

    Pairing stage reuses csrc CUDA find_pairs_3D;
    density/feature forward+backward reuses csrc CUDA local aggregation kernels.

    Args:
        perf_mode: one of ['train', 'infer'].
            - train: prioritize forward+backward throughput (default)
            - infer: prioritize forward efficiency and lower activation/memory overhead
        pair_sort_mode: one of ['none', 'point', 'point_gaussian'].
            Optional manual override. When None, derived from perf_mode.
        recompute_backward: if True, recomputes pair density/feature weights in backward
            to reduce saved activation memory. Optional manual override.
    """
    if _C is None:
        raise RuntimeError(
            "torch_gmm._C is not available. Build extension first with: pip install -e ."
        )

    if not (x.is_cuda and m.is_cuda and s.is_cuda and R.is_cuda):
        raise ValueError("local_agg_gmm_cuda expects CUDA tensors for x, m, s, R")
    if feat is not None and (not feat.is_cuda):
        raise ValueError("feat must be CUDA tensor when provided")

    Covs = Cov_from_SR(s, R)
    I = Information_from_SR(s, R)

    pair_sort_mode, recompute_backward = _resolve_local_agg_cuda_strategy(
        perf_mode,
        pair_sort_mode,
        recompute_backward,
    )

    idx_pts, idx_gs = find_pairs_3D(
        x,
        m,
        Covs,
        num_sigma=num_sigma,
        axes_order=axes_order,
        mahal_filter=mahal_filter,
        backend='cuda',
        iCovs=I,
    )

    idx_pts, idx_gs = _reorder_local_pairs(idx_pts, idx_gs, m.shape[0], pair_sort_mode)
    sorted_by_point = pair_sort_mode in ('point', 'point_gaussian')

    if feat is None:
        densities, density_pair = LocalGMMDensityCudaFunction.apply(
            x,
            m,
            I,
            idx_pts,
            idx_gs,
            recompute_backward,
            sorted_by_point,
        )
        del density_pair
        if ret_idx:
            return densities, None, idx_pts, idx_gs
        return densities, None

    if perf_mode == 'infer' and recompute_backward:
        density, feats = LocalGMMInferCudaFunction.apply(
            x,
            m,
            I,
            feat,
            idx_pts,
            idx_gs,
            sorted_by_point,
            normalize_feat,
        )
    else:
        density, feats = LocalGMMTrainCudaFunction.apply(
            x,
            m,
            I,
            feat,
            idx_pts,
            idx_gs,
            recompute_backward,
            sorted_by_point,
            normalize_feat,
        )

    if ret_idx:
        return density, feats, idx_pts, idx_gs
    else:
        return density, feats


local_agg_gmm_cuda = _disable_dynamo_if_available(local_agg_gmm_cuda)


def local_agg_gmm_density(
    x,
    m,
    s,
    R,
    num_sigma=3,
    axes_order=[2,0,1],
    mahal_filter=False,
    perf_mode='train',
    pair_sort_mode=None,
    recompute_backward=None,
):
    Covs = Cov_from_SR(s, R)
    I = Information_from_SR(s, R)

    use_cuda = (
        _C is not None
        and x.is_cuda
        and m.is_cuda
        and s.is_cuda
        and R.is_cuda
    )

    if use_cuda:
        pair_sort_mode, recompute_backward = _resolve_local_agg_cuda_strategy(
            perf_mode,
            pair_sort_mode,
            recompute_backward,
        )
        idx_pts, idx_gs = find_pairs_3D(
            x,
            m,
            Covs,
            num_sigma=num_sigma,
            axes_order=axes_order,
            mahal_filter=mahal_filter,
            backend='cuda',
            iCovs=I,
        )
        idx_pts, idx_gs = _reorder_local_pairs(idx_pts, idx_gs, m.shape[0], pair_sort_mode)
        sorted_by_point = pair_sort_mode in ('point', 'point_gaussian')
        density_sum, density_pair = LocalGMMDensityCudaFunction.apply(
            x,
            m,
            I,
            idx_pts,
            idx_gs,
            recompute_backward,
            sorted_by_point,
        )
        return density_sum, density_pair, idx_pts, idx_gs

    idx_pts, idx_gs = find_pairs_3D(
        x,
        m,
        Covs,
        num_sigma=num_sigma,
        axes_order=axes_order,
        mahal_filter=mahal_filter,
        backend='torch',
        iCovs=I,
    )
    density_sum, density_pair = LocalGMMDensityFunction.apply(x, idx_pts, m, I, idx_gs)
    return density_sum, density_pair, idx_pts, idx_gs


def local_agg_gmm_feat(
    density_pair,
    density_sum,
    feat,
    idx_pts,
    idx_gs,
    normalize_feat=True,
    sorted_by_point=False,
    eps=E,
):
    use_cuda = (
        _C is not None
        and density_pair.is_cuda
        and density_sum.is_cuda
        and feat.is_cuda
        and idx_pts.is_cuda
        and idx_gs.is_cuda
    )

    if use_cuda:
        return LocalGMMFeatCudaFunction.apply(
            density_pair,
            density_sum,
            feat,
            idx_pts,
            idx_gs,
            normalize_feat,
            sorted_by_point,
            eps,
        )

    return LocalGMMFeatFunction.apply(
        density_pair,
        density_sum,
        feat,
        idx_pts,
        idx_gs,
        normalize_feat,
        eps,
    )


def local_agg_gmm(
    x,
    m,
    s,
    R,
    feat,
    num_sigma=3,
    axes_order=[2,0,1],
    ret_idx=False,
    mahal_filter=False,
    perf_mode='train',
    pair_sort_mode=None,
    recompute_backward=None,
    normalize_feat=True,
):
    use_cuda = (
        _C is not None
        and x.is_cuda
        and m.is_cuda
        and s.is_cuda
        and R.is_cuda
        and (feat is None or feat.is_cuda)
    )

    if use_cuda:
        return local_agg_gmm_cuda(
            x,
            m,
            s,
            R,
            feat,
            num_sigma=num_sigma,
            axes_order=axes_order,
            ret_idx=ret_idx,
            mahal_filter=mahal_filter,
            perf_mode=perf_mode,
            pair_sort_mode=pair_sort_mode,
            recompute_backward=recompute_backward,
            normalize_feat=normalize_feat,
        )

    return local_agg_gmm_torch(
        x,
        m,
        s,
        R,
        feat,
        num_sigma=num_sigma,
        axes_order=axes_order,
        ret_idx=ret_idx,
        mahal_filter=mahal_filter,
        normalize_feat=normalize_feat,
    )


def local_agg_gmm_cuda_train(
    x,
    m,
    s,
    R,
    feat,
    num_sigma=3,
    axes_order=[2,0,1],
    ret_idx=False,
    mahal_filter=False,
    normalize_feat=True,
):
    return local_agg_gmm_cuda(
        x,
        m,
        s,
        R,
        feat,
        num_sigma=num_sigma,
        axes_order=axes_order,
        ret_idx=ret_idx,
        mahal_filter=mahal_filter,
        perf_mode='train',
        normalize_feat=normalize_feat,
    )


def local_agg_gmm_cuda_infer(
    x,
    m,
    s,
    R,
    feat,
    num_sigma=3,
    axes_order=[2,0,1],
    ret_idx=False,
    mahal_filter=False,
    normalize_feat=True,
):
    return local_agg_gmm_cuda(
        x,
        m,
        s,
        R,
        feat,
        num_sigma=num_sigma,
        axes_order=axes_order,
        ret_idx=ret_idx,
        mahal_filter=mahal_filter,
        perf_mode='infer',
        normalize_feat=normalize_feat,
    )


# Backward compatibility alias.
local_agg_gmm_naive = local_agg_gmm_torch
