"""Tests for GMM aggregation forward/backward error metrics."""

import os
import sys

import pytest
import torch

if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")

# Add src path for local package imports
_test_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_test_dir)
_src_dir = os.path.join(_project_root, "src")
sys.path.insert(0, _src_dir)

from torch_gmm import (
    global_agg_gmm,
    global_agg_gmm_mgrad,
    has_cuda_extension,
    local_agg_gmm,
    local_agg_gmm_cuda,
    local_agg_gmm_density,
    local_agg_gmm_feat,
    local_agg_gmm_torch,
)
from torch_gmm.gmm import torch_aggregate1D


@pytest.mark.parametrize("shape", [(), (4,), (3, 3)])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_torch_aggregate_sum(shape, dtype):
    index = torch.tensor([2, 0, 2], dtype=dtype)
    src = torch.randn(3, *shape)
    expected = torch.stack([src[1], torch.zeros_like(src[0]), src[0] + src[2]])
    torch.testing.assert_close(torch_aggregate1D(3, src, index, "sum"), expected)
    empty = torch_aggregate1D(3, src[:0], index[:0], "sum")
    torch.testing.assert_close(empty, torch.zeros_like(expected))


def _random_rotations(batch_size: int, num_gaussians: int, device, dtype):
    """Generate random proper rotation matrices with shape [B, G, 3, 3]."""
    a = torch.randn(batch_size, num_gaussians, 3, 3, device=device, dtype=dtype)
    q, _ = torch.linalg.qr(a)

    det = torch.det(q)
    sign = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
    fix = torch.ones(batch_size, num_gaussians, 3, device=device, dtype=dtype)
    fix[..., 2] = sign

    return q @ torch.diag_embed(fix)


def _agg_error(pred: torch.Tensor, ref: torch.Tensor, eps: float = 1e-12):
    diff = pred - ref
    return {
        "mae": diff.abs().mean().item(),
        "max_abs": diff.abs().max().item(),
        "rel_l2": (torch.linalg.norm(diff) / (torch.linalg.norm(ref) + eps)).item(),
    }


def _maybe_error(pred, ref):
    if pred is None or ref is None:
        return None
    return _agg_error(pred, ref)


def _safe_detach(grad):
    return None if grad is None else grad.detach()


def _print_error_report(tag: str, p: int, g: int, den_err, feat_err, grad_err):
    print(f"\n[{tag}] scale: P={p}, G={g}")
    print("  forward:")
    print(
        "    density -> "
        f"mae={den_err['mae']:.6e}, "
        f"max_abs={den_err['max_abs']:.6e}, "
        f"rel_l2={den_err['rel_l2']:.6e}"
    )
    print(
        "    feat    -> "
        f"mae={feat_err['mae']:.6e}, "
        f"max_abs={feat_err['max_abs']:.6e}, "
        f"rel_l2={feat_err['rel_l2']:.6e}"
    )
    print("  backward:")
    for name, err in grad_err.items():
        if err is None:
            print(f"    {name:5s} -> None")
        else:
            print(
                f"    {name:5s} -> "
                f"mae={err['mae']:.6e}, "
                f"max_abs={err['max_abs']:.6e}, "
                f"rel_l2={err['rel_l2']:.6e}"
            )


def _run_and_collect(fn, x, m, s, R, o, feat, x_requires_grad=False, **kwargs):
    """Run aggregation + shared scalar loss and return outputs/gradients."""
    x_i = x.clone().detach().requires_grad_(x_requires_grad)
    m_i = m.clone().detach().requires_grad_(True)
    s_i = s.clone().detach().requires_grad_(True)
    R_i = R.clone().detach().requires_grad_(True)
    o_i = None if o is None else o.clone().detach().requires_grad_(True)
    feat_i = feat.clone().detach().requires_grad_(True)

    density, feat_wsum = fn(x_i, m_i, s_i, R_i, o_i, feat_i, **kwargs)
    loss = density.mean()
    if feat_wsum is not None:
        loss = loss + 0.1 * feat_wsum.square().mean()
    loss.backward()

    return {
        "density": density.detach(),
        "feat": feat_wsum.detach(),
        "grads": {
            "x": _safe_detach(x_i.grad),
            "m": _safe_detach(m_i.grad),
            "s": _safe_detach(s_i.grad),
            "R": _safe_detach(R_i.grad),
            "o": _safe_detach(None if o_i is None else o_i.grad),
            "feat": _safe_detach(feat_i.grad),
        },
    }


def test_local_agg_gmm_feat_only_torch_matches_fused():
    torch.manual_seed(17)

    device = torch.device("cpu")
    dtype = torch.float32
    p, g, c = 64, 16, 3
    num_sigma = 100.0

    x = torch.randn(p, 3, device=device, dtype=dtype)
    m = torch.randn(g, 3, device=device, dtype=dtype)
    s = torch.rand(g, 3, device=device, dtype=dtype) * 0.7 + 0.2
    R = _random_rotations(1, g, device=device, dtype=dtype)[0]
    feat = torch.randn(g, c, device=device, dtype=dtype)

    def run_fused(normalize_feat):
        x_i = x.clone().detach().requires_grad_(True)
        m_i = m.clone().detach().requires_grad_(True)
        s_i = s.clone().detach().requires_grad_(True)
        R_i = R.clone().detach().requires_grad_(True)
        feat_i = feat.clone().detach().requires_grad_(True)

        density, feat_wsum = local_agg_gmm_torch(
            x_i,
            m_i,
            s_i,
            R_i,
            feat_i,
            num_sigma=num_sigma,
            axes_order=[2, 0, 1],
            mahal_filter=False,
            normalize_feat=normalize_feat,
        )
        (density.mean() + 0.1 * feat_wsum.square().mean()).backward()
        return {
            "density": density.detach(),
            "feat": feat_wsum.detach(),
            "grads": {
                "x": _safe_detach(x_i.grad),
                "m": m_i.grad.detach(),
                "s": s_i.grad.detach(),
                "R": R_i.grad.detach(),
                "feat": feat_i.grad.detach(),
            },
        }

    def run_split(normalize_feat):
        x_i = x.clone().detach().requires_grad_(True)
        m_i = m.clone().detach().requires_grad_(True)
        s_i = s.clone().detach().requires_grad_(True)
        R_i = R.clone().detach().requires_grad_(True)
        feat_i = feat.clone().detach().requires_grad_(True)

        density, density_pair, idx_pts, idx_gs = local_agg_gmm_density(
            x_i,
            m_i,
            s_i,
            R_i,
            num_sigma=num_sigma,
            axes_order=[2, 0, 1],
            mahal_filter=False,
        )
        feat_wsum = local_agg_gmm_feat(
            density_pair,
            density,
            feat_i,
            idx_pts,
            idx_gs,
            normalize_feat=normalize_feat,
        )
        (density.mean() + 0.1 * feat_wsum.square().mean()).backward()
        return {
            "density": density.detach(),
            "feat": feat_wsum.detach(),
            "idx_pts": idx_pts.detach(),
            "idx_gs": idx_gs.detach(),
            "grads": {
                "x": _safe_detach(x_i.grad),
                "m": m_i.grad.detach(),
                "s": s_i.grad.detach(),
                "R": R_i.grad.detach(),
                "feat": feat_i.grad.detach(),
            },
        }

    for normalize_feat in (True, False):
        fused = run_fused(normalize_feat)
        split = run_split(normalize_feat)

        assert split["idx_pts"].numel() == split["idx_gs"].numel()
        assert split["idx_pts"].numel() > 0
        assert fused["grads"]["x"] is None
        assert split["grads"]["x"] is None
        assert torch.allclose(split["density"], fused["density"], rtol=1e-5, atol=1e-5)
        assert torch.allclose(split["feat"], fused["feat"], rtol=1e-5, atol=1e-5)
        for name in ("m", "s", "R", "feat"):
            assert torch.allclose(split["grads"][name], fused["grads"][name], rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestGMMAggregationErrors:
    def _make_inputs(self, p=512, g=96, c=8):
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)

        device = torch.device("cuda")
        dtype = torch.float32
        b = 1

        x = torch.randn(b, p, 3, device=device, dtype=dtype)
        m = torch.randn(b, g, 3, device=device, dtype=dtype)
        s = torch.rand(b, g, 3, device=device, dtype=dtype) * 0.8 + 0.2
        R = _random_rotations(b, g, device=device, dtype=dtype)
        o = torch.rand(b, g, 1, device=device, dtype=dtype) * 0.9 + 0.1
        feat = torch.randn(b, g, c, device=device, dtype=dtype)

        return x, m, s, R, o, feat

    @pytest.mark.parametrize("p,g", [(512, 96), (2048, 384), (4096, 512)])
    def test_global_mgrad_forward_backward_error_against_global(self, p, g):
        x, m, s, R, o, feat = self._make_inputs(p=p, g=g)

        baseline = _run_and_collect(global_agg_gmm, x, m, s, R, None, feat)

        def mgrad_no_o(x_, m_, s_, R_, _o_unused, feat_):
            return global_agg_gmm_mgrad(x_, m_, s_, R_, feat_, chunk_size=128)

        mgrad = _run_and_collect(
            mgrad_no_o,
            x,
            m,
            s,
            R,
            None,
            feat,
        )

        den_err = _agg_error(mgrad["density"], baseline["density"])
        feat_err = _agg_error(mgrad["feat"], baseline["feat"])
        grad_err = {
            k: _maybe_error(mgrad["grads"][k], baseline["grads"][k])
            for k in ("m", "s", "R", "o", "feat")
        }

        _print_error_report(
            "global_agg_gmm_mgrad vs global_agg_gmm",
            p,
            g,
            den_err,
            feat_err,
            grad_err,
        )

        assert den_err["rel_l2"] < 5e-3
        assert feat_err["rel_l2"] < 5e-3
        for v in grad_err.values():
            if v is not None:
                assert v["rel_l2"] < 2e-2

    @pytest.mark.parametrize("p,g", [(512, 96), (2048, 384), (4096, 512)])
    def test_local_naive_forward_backward_error_against_global(self, p, g):
        x, m, s, R, o, feat = self._make_inputs(p=p, g=g)

        baseline = _run_and_collect(global_agg_gmm, x, m, s, R, None, feat)

        local_fn = local_agg_gmm_torch
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "disable"):
            local_fn = torch._dynamo.disable(local_agg_gmm_torch)

        def local_no_o(x_, m_, s_, R_, _o_unused, feat_, **kwargs):
            return local_fn(x_, m_, s_, R_, feat_, **kwargs)

        local = _run_and_collect(
            local_no_o,
            x[0],
            m[0],
            s[0],
            R[0],
            None,
            feat[0],
            num_sigma=6,
            axes_order=[2, 0, 1],
            ret_idx=False,
        )

        local_density = local["density"].unsqueeze(0)
        local_feat = local["feat"].unsqueeze(0)

        den_err = _agg_error(local_density, baseline["density"])
        feat_err = _agg_error(local_feat, baseline["feat"])
        local_grads_batched = {
            "m": None if local["grads"]["m"] is None else local["grads"]["m"].unsqueeze(0),
            "s": None if local["grads"]["s"] is None else local["grads"]["s"].unsqueeze(0),
            "R": None if local["grads"]["R"] is None else local["grads"]["R"].unsqueeze(0),
            "o": None if local["grads"]["o"] is None else local["grads"]["o"].unsqueeze(0),
            "feat": None if local["grads"]["feat"] is None else local["grads"]["feat"].unsqueeze(0),
        }
        grad_err = {
            k: _maybe_error(local_grads_batched[k], baseline["grads"][k])
            for k in ("m", "s", "R", "o", "feat")
        }

        _print_error_report(
            "local_agg_gmm_torch vs global_agg_gmm",
            p,
            g,
            den_err,
            feat_err,
            grad_err,
        )

        # local_agg_gmm_torch is sparse finite-support approximation;
        # this test focuses on producing stable finite outputs and gradients.
        assert torch.isfinite(local_density).all()
        assert torch.isfinite(local_feat).all()
        for grad in local["grads"].values():
            if grad is not None:
                assert torch.isfinite(grad).all()

    def test_normalize_feat_false_forward_backward_cuda(self):
        if not has_cuda_extension():
            pytest.skip("torch_gmm CUDA extension is not available")

        x, m, s, R, o, feat = self._make_inputs(p=128, g=32, c=4)

        density_norm, feat_norm = global_agg_gmm(x, m, s, R, None, feat)
        density_raw, feat_raw = global_agg_gmm(
            x,
            m,
            s,
            R,
            None,
            feat,
            normalize_feat=False,
        )

        assert torch.allclose(density_raw, density_norm, rtol=1e-5, atol=1e-6)
        assert not torch.allclose(feat_raw, feat_norm, rtol=1e-3, atol=1e-4)

        baseline = _run_and_collect(
            global_agg_gmm,
            x,
            m,
            s,
            R,
            None,
            feat,
            normalize_feat=False,
        )

        def mgrad_no_o(x_, m_, s_, R_, _o_unused, feat_):
            return global_agg_gmm_mgrad(
                x_,
                m_,
                s_,
                R_,
                feat_,
                chunk_size=64,
                normalize_feat=False,
            )

        mgrad = _run_and_collect(
            mgrad_no_o,
            x,
            m,
            s,
            R,
            None,
            feat,
            x_requires_grad=True,
        )

        local_fn = local_agg_gmm_cuda
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "disable"):
            local_fn = torch._dynamo.disable(local_agg_gmm_cuda)

        def local_no_o(x_, m_, s_, R_, _o_unused, feat_, **kwargs):
            return local_fn(x_, m_, s_, R_, feat_, **kwargs)

        local_train = _run_and_collect(
            local_no_o,
            x[0],
            m[0],
            s[0],
            R[0],
            None,
            feat[0],
            x_requires_grad=True,
            num_sigma=100,
            axes_order=[2, 0, 1],
            ret_idx=False,
            normalize_feat=False,
            perf_mode='train',
        )
        local_infer = _run_and_collect(
            local_no_o,
            x[0],
            m[0],
            s[0],
            R[0],
            None,
            feat[0],
            x_requires_grad=True,
            num_sigma=100,
            axes_order=[2, 0, 1],
            ret_idx=False,
            normalize_feat=False,
            perf_mode='infer',
        )

        mgrad_grad_err = {
            k: _maybe_error(mgrad["grads"][k], baseline["grads"][k])
            for k in ("m", "s", "R", "feat")
        }

        def _batched_local_grads(local):
            return {
                "m": None if local["grads"]["m"] is None else local["grads"]["m"].unsqueeze(0),
                "s": None if local["grads"]["s"] is None else local["grads"]["s"].unsqueeze(0),
                "R": None if local["grads"]["R"] is None else local["grads"]["R"].unsqueeze(0),
                "feat": None if local["grads"]["feat"] is None else local["grads"]["feat"].unsqueeze(0),
            }

        local_train_grad_err = {
            k: _maybe_error(_batched_local_grads(local_train)[k], baseline["grads"][k])
            for k in ("m", "s", "R", "feat")
        }
        local_infer_grad_err = {
            k: _maybe_error(_batched_local_grads(local_infer)[k], baseline["grads"][k])
            for k in ("m", "s", "R", "feat")
        }

        den_cuda_norm, feat_cuda_norm = local_fn(
            x[0],
            m[0],
            s[0],
            R[0],
            feat[0],
            num_sigma=100,
            axes_order=[2, 0, 1],
            ret_idx=False,
            normalize_feat=True,
            perf_mode='train',
        )
        assert torch.allclose(den_cuda_norm, local_train["density"], rtol=1e-5, atol=1e-5)
        assert not torch.allclose(feat_cuda_norm, local_train["feat"], rtol=1e-3, atol=1e-4)

        unified_fn = local_agg_gmm
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "disable"):
            unified_fn = torch._dynamo.disable(local_agg_gmm)

        den_unified, feat_unified = unified_fn(
            x[0],
            m[0],
            s[0],
            R[0],
            feat[0],
            num_sigma=100,
            axes_order=[2, 0, 1],
            ret_idx=False,
            normalize_feat=False,
            perf_mode='train',
        )
        assert torch.allclose(den_unified, local_train["density"], rtol=1e-5, atol=1e-5)
        assert torch.allclose(feat_unified, local_train["feat"], rtol=1e-5, atol=1e-5)

        _print_error_report(
            "global_agg_gmm_mgrad normalize_feat=False vs global_agg_gmm",
            x.shape[1],
            m.shape[1],
            _agg_error(mgrad["density"], baseline["density"]),
            _agg_error(mgrad["feat"], baseline["feat"]),
            mgrad_grad_err,
        )
        _print_error_report(
            "local_agg_gmm_cuda train normalize_feat=False vs global_agg_gmm",
            x.shape[1],
            m.shape[1],
            _agg_error(local_train["density"].unsqueeze(0), baseline["density"]),
            _agg_error(local_train["feat"].unsqueeze(0), baseline["feat"]),
            local_train_grad_err,
        )
        _print_error_report(
            "local_agg_gmm_cuda infer normalize_feat=False vs global_agg_gmm",
            x.shape[1],
            m.shape[1],
            _agg_error(local_infer["density"].unsqueeze(0), baseline["density"]),
            _agg_error(local_infer["feat"].unsqueeze(0), baseline["feat"]),
            local_infer_grad_err,
        )

        assert mgrad["grads"]["x"] is None
        assert local_train["grads"]["x"] is None
        assert local_infer["grads"]["x"] is None

        assert _agg_error(mgrad["density"], baseline["density"])["rel_l2"] < 5e-3
        assert _agg_error(mgrad["feat"], baseline["feat"])["rel_l2"] < 5e-3
        assert _agg_error(local_train["density"].unsqueeze(0), baseline["density"])["rel_l2"] < 5e-3
        assert _agg_error(local_train["feat"].unsqueeze(0), baseline["feat"])["rel_l2"] < 5e-3
        assert _agg_error(local_infer["density"].unsqueeze(0), baseline["density"])["rel_l2"] < 5e-3
        assert _agg_error(local_infer["feat"].unsqueeze(0), baseline["feat"])["rel_l2"] < 5e-3

        for err in (
            list(mgrad_grad_err.values())
            + list(local_train_grad_err.values())
            + list(local_infer_grad_err.values())
        ):
            assert err is not None
            assert err["rel_l2"] < 2e-2
