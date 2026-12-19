"""GOF occupancy and PDF-weighted semantics against a dense oracle."""

import pytest
import torch

import torch_gmm.gmm as gmm_mod
import torch_gmm.gof as gof_mod
from torch_gmm import _C, has_cuda_extension, local_agg_gof
from torch_gmm.gof import _global_agg_gof_ref


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _inputs(feat_enabled=True, opacity_enabled=True):
    torch.manual_seed(83)
    p, g, c = 48, 12, 5
    x = torch.randn(p, 3, device="cuda").requires_grad_()
    m = torch.randn(g, 3, device="cuda").requires_grad_()
    s = (torch.rand(g, 3, device="cuda") * 0.6 + 0.3).requires_grad_()
    R, _ = torch.linalg.qr(torch.randn(g, 3, 3, device="cuda"))
    R = R.detach().requires_grad_()
    feat = torch.randn(g, c, device="cuda").requires_grad_() if feat_enabled else None
    opacity = (torch.rand(g, device="cuda") * 0.9).requires_grad_() if opacity_enabled else None
    return x, m, s, R, feat, opacity


def _run(data, fn):
    x, m, s, R, feat, opacity = data
    outputs = fn(x, m, s, R, feat, opacity)
    occupancy, semantic, density = outputs[:3]
    loss = occupancy.mean() + 0.03 * density.mean()
    if semantic is not None:
        loss = loss + 0.1 * semantic.square().mean()
    loss.backward()
    assert x.grad is None
    grads = tuple(None if t is None or t.grad is None else t.grad.detach().clone()
                  for t in (m, s, R, feat, opacity))
    return tuple(None if t is None else t.detach().clone()
                 for t in (occupancy, semantic, density)), grads


def _check_against_dense(fn, feat_enabled=True, opacity_enabled=True, pdf_factor=None):
    ref = _run(
        _inputs(feat_enabled, opacity_enabled),
        lambda x, m, s, R, feat, opacity: tuple(
            t[0] if t is not None else None for t in _global_agg_gof_ref(
                x[None], m[None], s[None], R[None],
                None if feat is None else feat[None],
                None if opacity is None else opacity[None],
                pdf_factor=pdf_factor,
            )
        ),
    )
    actual = _run(_inputs(feat_enabled, opacity_enabled), fn)
    for observed, expected in zip(actual[0] + actual[1], ref[0] + ref[1]):
        if expected is None:
            assert observed is None
        else:
            assert observed is not None
            assert torch.allclose(observed, expected, atol=4e-4, rtol=4e-3)


@pytest.mark.skipif(not has_cuda_extension(), reason="CUDA extension required")
@pytest.mark.parametrize("perf_mode", ["train", "infer"])
@pytest.mark.parametrize("feat_enabled", [True, False])
@pytest.mark.parametrize("opacity_enabled", [True, False])
@pytest.mark.parametrize("pdf_factor", [None, 1.0])
def test_gof_cuda_matches_dense(perf_mode, feat_enabled, opacity_enabled, pdf_factor):
    _check_against_dense(
        lambda x, m, s, R, feat, opacity: local_agg_gof(
            x, m, s, R, feat, opacity, num_sigma=100.0,
            perf_mode=perf_mode, pdf_factor=pdf_factor, backend="cuda",
        ),
        feat_enabled, opacity_enabled, pdf_factor,
    )


@pytest.mark.parametrize("pdf_factor", [None, 1.0])
def test_gof_torch_manual_matches_dense(pdf_factor):
    _check_against_dense(
        lambda x, m, s, R, feat, opacity: local_agg_gof(
            x, m, s, R, feat, opacity, num_sigma=100.0,
            pdf_factor=pdf_factor, backend="torch",
        ),
        pdf_factor=pdf_factor,
    )


@pytest.mark.skipif(not has_cuda_extension(), reason="CUDA extension required")
def test_gof_explicit_backends_do_not_cross_paths(monkeypatch):
    class ForbiddenExtension:
        def __getattr__(self, name):
            raise AssertionError(f"torch backend called CUDA extension: {name}")

    extension = gof_mod._C
    monkeypatch.setattr(gof_mod, "_C", ForbiddenExtension())
    monkeypatch.setattr(gmm_mod, "_C", ForbiddenExtension())
    _run(
        _inputs(),
        lambda x, m, s, R, feat, opacity: local_agg_gof(
            x, m, s, R, feat, opacity, num_sigma=3.0, backend="torch",
        ),
    )
    monkeypatch.setattr(gof_mod, "_C", extension)
    monkeypatch.setattr(gmm_mod, "_C", extension)

    def no_torch_aggregation(*args, **kwargs):
        raise AssertionError("CUDA backend called torch_aggregate1D")

    monkeypatch.setattr(gof_mod, "torch_aggregate1D", no_torch_aggregation)
    monkeypatch.setattr(gmm_mod, "torch_aggregate1D", no_torch_aggregation)
    _run(
        _inputs(),
        lambda x, m, s, R, feat, opacity: local_agg_gof(
            x, m, s, R, feat, opacity, num_sigma=3.0, backend="cuda",
        ),
    )


@pytest.mark.skipif(not has_cuda_extension(), reason="CUDA extension required")
def test_gof_auto_matches_cuda():
    with torch.no_grad():
        auto = local_agg_gof(*_inputs(), num_sigma=3.0, backend="auto")
        cuda = local_agg_gof(*_inputs(), num_sigma=3.0, backend="cuda")
    for a, b in zip(auto, cuda):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)


def test_gof_cuda_backend_requires_extension(monkeypatch):
    monkeypatch.setattr(gof_mod, "_C", None)
    with pytest.raises(RuntimeError, match="backend='cuda'"):
        local_agg_gof(*_inputs(), backend="cuda")


@pytest.mark.skipif(not has_cuda_extension(), reason="CUDA extension required")
@pytest.mark.parametrize("perf_mode", ["train", "infer"])
@pytest.mark.parametrize("pdf_factor", [None, 1.0])
@pytest.mark.parametrize("backend", ["torch", "cuda"])
def test_gof_sparse_pairs_match_masked_dense(perf_mode, pdf_factor, backend):
    data = _inputs()
    with torch.no_grad():
        *_, idx_pts, idx_gs = local_agg_gof(
            *data, num_sigma=3.0, perf_mode=perf_mode, ret_idx=True,
            pdf_factor=pdf_factor, backend=backend,
        )
    p, g = data[0].shape[0], data[1].shape[0]
    assert 0 < idx_pts.numel() < p * g
    mask = data[0].new_zeros((p, g))
    mask[idx_pts.long(), idx_gs.long()] = 1.0

    def masked_dense(x, m, s, R, feat, opacity):
        I = gmm_mod.Information_from_SR(s, R)
        delta = x.detach()[:, None, :] - m[None, :, :]
        mahal = (delta.unsqueeze(-2) @ I[None] @ delta.unsqueeze(-1))[:, :, 0, 0]
        kernel = torch.exp(-0.5 * mahal) * mask
        occupancy = 1.0 - (1.0 - kernel).prod(dim=-1)
        density = kernel.sum(dim=-1)
        pdf = ((2.0 * torch.pi) ** -1.5 * torch.linalg.det(I).sqrt()
               if pdf_factor is None else pdf_factor)
        weight = kernel * (opacity * pdf)[None, :]
        weight_sum = weight.sum(dim=-1)
        semantic = (weight[..., None] * feat[None]).sum(dim=-2)
        semantic = torch.where(
            (weight_sum > 1e-9)[:, None],
            semantic / weight_sum.clamp_min(1e-9)[:, None],
            semantic.new_tensor([1.0 / (feat.shape[-1] - 1)] * (feat.shape[-1] - 1) + [0.0]),
        )
        return occupancy, semantic, density

    expected = _run(_inputs(), masked_dense)
    actual = _run(
        _inputs(),
        lambda x, m, s, R, feat, opacity: local_agg_gof(
            x, m, s, R, feat, opacity, num_sigma=3.0, perf_mode=perf_mode,
            pdf_factor=pdf_factor, backend=backend,
        ),
    )
    for got, want in zip(actual[0] + actual[1], expected[0] + expected[1]):
        assert torch.allclose(got, want, atol=4e-4, rtol=4e-3)


@pytest.mark.skipif(not has_cuda_extension(), reason="CUDA extension required")
@pytest.mark.parametrize("perf_mode", ["train", "infer"])
@pytest.mark.parametrize("pdf_factor", [None, 1.0])
def test_gof_semantic_only_gradients_with_zero_opacity(perf_mode, pdf_factor):
    def run(fn):
        x, m, s, R, feat, opacity = _inputs()
        with torch.no_grad():
            opacity[0] = 0.0
        _, semantic, _ = fn(x, m, s, R, feat, opacity)
        semantic.square().mean().backward()
        assert x.grad is None
        return semantic.detach(), tuple(
            t.grad.detach().clone() for t in (m, s, R, feat, opacity)
        )

    expected = run(
        lambda x, m, s, R, feat, opacity: tuple(
            t[0] for t in _global_agg_gof_ref(
                x[None], m[None], s[None], R[None], feat[None], opacity[None],
                pdf_factor=pdf_factor,
            )
        ),
    )
    observed = run(
        lambda x, m, s, R, feat, opacity: local_agg_gof(
            x, m, s, R, feat, opacity, num_sigma=100.0, perf_mode=perf_mode,
            pdf_factor=pdf_factor, backend="cuda",
        ),
    )
    assert torch.allclose(observed[0], expected[0], atol=3e-5, rtol=3e-4)
    for got, want in zip(observed[1], expected[1]):
        assert torch.allclose(got, want, atol=5e-5, rtol=3e-3)


@pytest.mark.skipif(not has_cuda_extension(), reason="CUDA extension required")
@pytest.mark.parametrize("pdf_factor", [None, 1.0])
def test_gof_ret_idx_and_empty_pair_fallback(pdf_factor):
    x = torch.zeros(3, 3, device="cuda", requires_grad=True)
    m = torch.full((2, 3), 100.0, device="cuda", requires_grad=True)
    s = torch.full((2, 3), 0.1, device="cuda", requires_grad=True)
    R = torch.eye(3, device="cuda").repeat(2, 1, 1).requires_grad_()
    feat = torch.randn(2, 4, device="cuda", requires_grad=True)
    opacity = torch.rand(2, device="cuda", requires_grad=True)
    occupancy, semantic, density, idx_pts, idx_gs = local_agg_gof(
        x, m, s, R, feat, opacity, num_sigma=1.0, ret_idx=True,
        pdf_factor=pdf_factor, backend="cuda",
    )
    assert idx_pts.dtype == idx_gs.dtype == torch.int32
    assert idx_pts.numel() == idx_gs.numel() == 0
    assert torch.count_nonzero(occupancy) == 0
    assert torch.count_nonzero(density) == 0
    assert torch.allclose(semantic, semantic.new_tensor([1 / 3, 1 / 3, 1 / 3, 0]).expand(3, -1))
    (occupancy.sum() + semantic.sum() + density.sum()).backward()
    assert x.grad is None
    for value in (m, s, R, feat, opacity):
        assert value.grad is not None
        assert torch.count_nonzero(value.grad) == 0


@pytest.mark.skipif(not has_cuda_extension(), reason="CUDA extension required")
@pytest.mark.parametrize("backend", ["torch", "cuda"])
def test_gof_tiny_weight_semantic_fallback(backend):
    x = torch.zeros(1, 3, device="cuda", requires_grad=True)
    m = torch.tensor([[10.0, 0.0, 0.0]], device="cuda", requires_grad=True)
    s = torch.ones(1, 3, device="cuda", requires_grad=True)
    R = torch.eye(3, device="cuda").unsqueeze(0).requires_grad_()
    feat = torch.randn(1, 4, device="cuda", requires_grad=True)
    opacity = torch.ones(1, device="cuda", requires_grad=True)
    occupancy, semantic, density = local_agg_gof(
        x, m, s, R, feat, opacity, num_sigma=20.0, backend=backend,
    )
    assert density.item() > 0.0
    assert occupancy.shape == (1,)
    assert torch.allclose(semantic, semantic.new_tensor([[1 / 3, 1 / 3, 1 / 3, 0]]))
    semantic.sum().backward()
    assert x.grad is None
    for tensor in (m, s, R, feat, opacity):
        assert tensor.grad is not None
        assert torch.count_nonzero(tensor.grad) == 0


@pytest.mark.skipif(not has_cuda_extension(), reason="CUDA extension required")
@pytest.mark.parametrize(
    "pair, expected",
    [([1.0, 0.3], [0.7, 0.0]), ([1.0, 1.0, 0.3], [0.0, 0.0, 0.0]),
     ([], []), ([0.2, 0.3], [0.7, 0.8]),
     ([0.99999994, 0.3], [0.7, 5.9604645e-8])],
)
def test_gof_occupancy_exact_zero_survival(pair, expected):
    kernel_pair = torch.tensor(pair, device="cuda", dtype=torch.float32)
    idx_pts = torch.zeros(len(pair), device="cuda", dtype=torch.int32)
    occupancy, log_nonzero, zero_count = _C.local_agg_gof_occupancy_forward(
        kernel_pair, idx_pts, 1, True,
    )
    expected_empty = 1.0
    for value in pair:
        expected_empty *= 1.0 - value
    assert torch.allclose(occupancy, occupancy.new_tensor([1.0 - expected_empty]), atol=1e-6)
    (grad_pair,) = _C.local_agg_gof_occupancy_backward(
        torch.ones_like(occupancy), kernel_pair, idx_pts, log_nonzero, zero_count,
    )
    assert torch.allclose(grad_pair, grad_pair.new_tensor(expected), atol=1e-6)


@pytest.mark.skipif(not has_cuda_extension(), reason="CUDA extension required")
@pytest.mark.parametrize("pdf_factor", [None, 1.0, 0.25])
def test_gof_weight_backward_cuda_matches_autograd(pdf_factor):
    torch.manual_seed(7)
    kernel_pair = torch.rand(8, device="cuda", requires_grad=True)
    matrix = torch.randn(3, 3, 3, device="cuda")
    I = (matrix @ matrix.transpose(-1, -2) + torch.eye(3, device="cuda")).detach().requires_grad_()
    opacity = torch.tensor([0.0, 0.4, 0.8], device="cuda", requires_grad=True)
    idx_gs = torch.tensor([0, 1, 2, 1, 0, 2, 1, 0], device="cuda", dtype=torch.int32)
    factor = ((2.0 * torch.pi) ** -1.5 * torch.linalg.det(I).sqrt()
              if pdf_factor is None else opacity.new_full(opacity.shape, pdf_factor))
    weight = kernel_pair * (opacity * factor)[idx_gs]
    grad_weight = torch.randn_like(weight)
    got_kernel, got_I, got_opacity = _C.local_agg_gof_weight_backward(
        grad_weight, kernel_pair.detach(), I.detach(), opacity.detach(),
        idx_gs, factor.detach(), weight.detach(), pdf_factor is None,
    )
    weight.backward(grad_weight)
    assert torch.allclose(got_kernel, kernel_pair.grad, atol=1e-6, rtol=1e-5)
    assert torch.allclose(got_opacity, opacity.grad, atol=1e-6, rtol=1e-5)
    if pdf_factor is None:
        assert torch.allclose(got_I, I.grad, atol=1e-6, rtol=1e-5)
    else:
        assert got_I.numel() == 0
        assert I.grad is None


@pytest.mark.parametrize("pdf_factor", [0.0, -1.0, float("inf"), float("nan")])
def test_gof_rejects_invalid_pdf_factor(pdf_factor):
    with pytest.raises(ValueError, match="pdf_factor"):
        local_agg_gof(*_inputs(), pdf_factor=pdf_factor)


@pytest.mark.skipif(not has_cuda_extension(), reason="CUDA extension required")
def test_gof_opacity_changes_semantics_not_occupancy():
    data = _inputs()
    x, m, s, R, feat, opacity = data
    with torch.no_grad():
        a, fa, da = local_agg_gof(x, m, s, R, feat, opacity, num_sigma=100)
        b, fb, db = local_agg_gof(x, m, s, R, feat, opacity.flip(0), num_sigma=100)
    assert torch.allclose(a, b)
    assert torch.allclose(da, db)
    assert not torch.allclose(fa, fb)
