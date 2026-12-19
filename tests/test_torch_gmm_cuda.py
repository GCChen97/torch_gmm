"""CUDA local_agg_gmm accuracy test against global_agg_gmm baseline."""

import os
import sys

import pytest
import torch

if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")

_test_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_test_dir)
_src_dir = os.path.join(_project_root, "src")
sys.path.insert(0, _src_dir)

from torch_gmm import (
    global_agg_gmm,
    has_cuda_extension,
    local_agg_gmm,
    local_agg_gmm_cuda,
    local_agg_gmm_cuda_train,
    local_agg_gmm_cuda_infer,
    local_agg_gmm_density,
    local_agg_gmm_feat,
    local_agg_gmm_torch,
)
import torch_gmm.gmm as gmm_mod


def _random_rotations(batch_size: int, num_gaussians: int, device, dtype):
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


def _run_global_with_grads(x, m, s, R, feat, normalize_feat=True):
    x_i = x.clone().detach().requires_grad_(False)
    m_i = m.clone().detach().requires_grad_(True)
    s_i = s.clone().detach().requires_grad_(True)
    R_i = R.clone().detach().requires_grad_(True)
    feat_i = None if feat is None else feat.clone().detach().requires_grad_(True)

    out = global_agg_gmm(
        x_i,
        m_i,
        s_i,
        R_i,
        None,
        feat_i,
        normalize_feat=normalize_feat,
    )
    if feat_i is None:
        den = out
        feat_wsum = None
        loss = den.mean()
    else:
        den, feat_wsum = out
        loss = den.mean() + 0.1 * feat_wsum.square().mean()
    loss.backward()

    return {
        "density": den.detach(),
        "feat": None if feat_wsum is None else feat_wsum.detach(),
        "grads": {
            "m": m_i.grad.detach(),
            "s": s_i.grad.detach(),
            "R": R_i.grad.detach(),
            "feat": None if feat_i is None else feat_i.grad.detach(),
        },
    }


def _run_local_cuda_with_grads(local_fn, x, m, s, R, feat, num_sigma, **kwargs):
    x_i = x.clone().detach().requires_grad_(False)
    m_i = m.clone().detach().requires_grad_(True)
    s_i = s.clone().detach().requires_grad_(True)
    R_i = R.clone().detach().requires_grad_(True)
    feat_i = None if feat is None else feat.clone().detach().requires_grad_(True)

    den, feat_wsum, idx_pts, idx_gs = local_fn(
        x_i,
        m_i,
        s_i,
        R_i,
        feat_i,
        num_sigma=num_sigma,
        axes_order=[2, 0, 1],
        ret_idx=True,
        mahal_filter=False,
        **kwargs,
    )
    assert idx_pts.dtype == torch.int32
    assert idx_gs.dtype == torch.int32
    if feat_wsum is None:
        loss = den.mean()
    else:
        loss = den.mean() + 0.1 * feat_wsum.square().mean()
    loss.backward()

    return {
        "density": den.detach(),
        "feat": None if feat_wsum is None else feat_wsum.detach(),
        "idx_pts": idx_pts.detach(),
        "idx_gs": idx_gs.detach(),
        "grads": {
            "m": m_i.grad.detach(),
            "s": s_i.grad.detach(),
            "R": R_i.grad.detach(),
            "feat": None if feat_i is None else feat_i.grad.detach(),
        },
    }


def _run_split_local_gmm_with_grads(x, m, s, R, feat, num_sigma, **kwargs):
    x_i = x.clone().detach().requires_grad_(False)
    m_i = m.clone().detach().requires_grad_(True)
    s_i = s.clone().detach().requires_grad_(True)
    R_i = R.clone().detach().requires_grad_(True)
    feat_i = feat.clone().detach().requires_grad_(True)

    density_sum, density_pair, idx_pts, idx_gs = local_agg_gmm_density(
        x_i,
        m_i,
        s_i,
        R_i,
        num_sigma=num_sigma,
        axes_order=[2, 0, 1],
        mahal_filter=False,
        **{k: v for k, v in kwargs.items() if k in ("perf_mode", "pair_sort_mode", "recompute_backward")},
    )
    assert idx_pts.dtype == torch.int32
    assert idx_gs.dtype == torch.int32
    feat_wsum = local_agg_gmm_feat(
        density_pair,
        density_sum,
        feat_i,
        idx_pts,
        idx_gs,
        normalize_feat=kwargs.get("normalize_feat", True),
        sorted_by_point=kwargs.get("perf_mode", "train") == "train",
    )
    loss = density_sum.mean() + 0.1 * feat_wsum.square().mean()
    loss.backward()

    return {
        "density": density_sum.detach(),
        "feat": feat_wsum.detach(),
        "idx_pts": idx_pts.detach(),
        "idx_gs": idx_gs.detach(),
        "grads": {
            "m": m_i.grad.detach(),
            "s": s_i.grad.detach(),
            "R": R_i.grad.detach(),
            "feat": feat_i.grad.detach(),
        },
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("normalize_feat", [True, False])
def test_local_agg_gmm_torch_keeps_int32_pairs_on_cuda(monkeypatch, normalize_feat):
    torch.manual_seed(19)
    device = torch.device("cuda")
    p, g, c = 64, 16, 3
    x = torch.randn(p, 3, device=device)
    m = torch.randn(g, 3, device=device)
    s = torch.rand(g, 3, device=device) * 0.7 + 0.2
    R = _random_rotations(1, g, device=device, dtype=torch.float32)[0]
    feat = torch.randn(g, c, device=device)
    monkeypatch.setattr(gmm_mod, "_C", None)
    torch_local_fn = local_agg_gmm_torch
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "disable"):
        torch_local_fn = torch._dynamo.disable(torch_local_fn)

    def run(split):
        x_i = x.detach().clone().requires_grad_(True)
        m_i = m.detach().clone().requires_grad_(True)
        s_i = s.detach().clone().requires_grad_(True)
        R_i = R.detach().clone().requires_grad_(True)
        feat_i = feat.detach().clone().requires_grad_(True)
        if split:
            density, density_pair, idx_pts, idx_gs = local_agg_gmm_density(
                x_i, m_i, s_i, R_i, num_sigma=100.0,
            )
            feat_out = local_agg_gmm_feat(
                density_pair, density, feat_i, idx_pts, idx_gs,
                normalize_feat=normalize_feat,
            )
        else:
            density, feat_out, idx_pts, idx_gs = torch_local_fn(
                x_i, m_i, s_i, R_i, feat_i, num_sigma=100.0,
                ret_idx=True, normalize_feat=normalize_feat,
            )
        assert idx_pts.dtype == torch.int32
        assert idx_gs.dtype == torch.int32
        (density.mean() + 0.1 * feat_out.square().mean()).backward()
        assert x_i.grad is None
        return density.detach(), feat_out.detach(), tuple(
            value.grad.detach() for value in (m_i, s_i, R_i, feat_i)
        )

    fused_density, fused_feat, fused_grads = run(False)
    split_density, split_feat, split_grads = run(True)
    assert torch.allclose(split_density, fused_density, rtol=1e-5, atol=1e-5)
    assert torch.allclose(split_feat, fused_feat, rtol=1e-5, atol=1e-5)
    for split_grad, fused_grad in zip(split_grads, fused_grads):
        assert torch.allclose(split_grad, fused_grad, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not has_cuda_extension(), reason="torch_gmm CUDA extension is not available")
def test_local_agg_gmm_cuda_sort_and_recompute_consistency():
    torch.manual_seed(31)
    torch.cuda.manual_seed_all(31)

    device = torch.device("cuda")
    dtype = torch.float32
    p, g, c = 2048, 256, 8
    num_sigma = 6.0

    x = torch.randn(p, 3, device=device, dtype=dtype)
    m = torch.randn(g, 3, device=device, dtype=dtype)
    s = torch.rand(g, 3, device=device, dtype=dtype) * 0.7 + 0.2
    R = _random_rotations(1, g, device=device, dtype=dtype)[0]
    feat = torch.randn(g, c, device=device, dtype=dtype)

    local_fn = local_agg_gmm_cuda
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "disable"):
        local_fn = torch._dynamo.disable(local_agg_gmm_cuda)

    out_base = _run_local_cuda_with_grads(
        local_fn,
        x,
        m,
        s,
        R,
        feat,
        num_sigma=num_sigma,
        pair_sort_mode='none',
        recompute_backward=False,
    )
    out_opt = _run_local_cuda_with_grads(
        local_fn,
        x,
        m,
        s,
        R,
        feat,
        num_sigma=num_sigma,
        pair_sort_mode='point',
        recompute_backward=True,
    )

    assert out_base["idx_pts"].numel() == out_opt["idx_pts"].numel()
    key_base = out_base["idx_pts"].to(torch.int64) * g + out_base["idx_gs"].to(torch.int64)
    key_opt = out_opt["idx_pts"].to(torch.int64) * g + out_opt["idx_gs"].to(torch.int64)
    assert torch.equal(torch.sort(key_base).values, torch.sort(key_opt).values)

    den_err = _agg_error(out_opt["density"], out_base["density"])
    feat_err = _agg_error(out_opt["feat"], out_base["feat"])
    grad_err = {
        "m": _agg_error(out_opt["grads"]["m"], out_base["grads"]["m"]),
        "s": _agg_error(out_opt["grads"]["s"], out_base["grads"]["s"]),
        "R": _agg_error(out_opt["grads"]["R"], out_base["grads"]["R"]),
        "feat": _agg_error(out_opt["grads"]["feat"], out_base["grads"]["feat"]),
    }

    assert den_err["rel_l2"] < 1e-2
    assert feat_err["rel_l2"] < 1e-2
    assert grad_err["m"]["rel_l2"] < 1e-2
    assert grad_err["s"]["rel_l2"] < 1e-2
    assert grad_err["R"]["rel_l2"] < 1e-2
    assert grad_err["feat"]["rel_l2"] < 1e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not has_cuda_extension(), reason="torch_gmm CUDA extension is not available")
def test_local_agg_gmm_cuda_mode_and_dual_apis():
    torch.manual_seed(37)
    torch.cuda.manual_seed_all(37)

    device = torch.device("cuda")
    dtype = torch.float32
    p, g, c = 1024, 128, 8
    num_sigma = 6.0

    x = torch.randn(p, 3, device=device, dtype=dtype)
    m = torch.randn(g, 3, device=device, dtype=dtype)
    s = torch.rand(g, 3, device=device, dtype=dtype) * 0.7 + 0.2
    R = _random_rotations(1, g, device=device, dtype=dtype)[0]
    feat = torch.randn(g, c, device=device, dtype=dtype)

    den_train_mode, feat_train_mode = local_agg_gmm_cuda(
        x, m, s, R, feat,
        num_sigma=num_sigma,
        axes_order=[2, 0, 1],
        ret_idx=False,
        mahal_filter=False,
        perf_mode='train',
    )

    den_infer_mode, feat_infer_mode = local_agg_gmm_cuda(
        x, m, s, R, feat,
        num_sigma=num_sigma,
        axes_order=[2, 0, 1],
        ret_idx=False,
        mahal_filter=False,
        perf_mode='infer',
    )

    den_train_api, feat_train_api = local_agg_gmm_cuda_train(
        x, m, s, R, feat,
        num_sigma=num_sigma,
        axes_order=[2, 0, 1],
        ret_idx=False,
        mahal_filter=False,
    )
    den_infer_api, feat_infer_api = local_agg_gmm_cuda_infer(
        x, m, s, R, feat,
        num_sigma=num_sigma,
        axes_order=[2, 0, 1],
        ret_idx=False,
        mahal_filter=False,
    )

    assert torch.allclose(den_train_mode, den_train_api, rtol=1e-5, atol=1e-6)
    assert torch.allclose(feat_train_mode, feat_train_api, rtol=1e-5, atol=1e-6)
    assert torch.allclose(den_infer_mode, den_infer_api, rtol=1e-5, atol=1e-6)
    assert torch.allclose(feat_infer_mode, feat_infer_api, rtol=1e-5, atol=1e-6)

    with pytest.raises(ValueError):
        local_agg_gmm_cuda(
            x, m, s, R, feat,
            num_sigma=num_sigma,
            axes_order=[2, 0, 1],
            ret_idx=False,
            mahal_filter=False,
            perf_mode='invalid_mode',
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not has_cuda_extension(), reason="torch_gmm CUDA extension is not available")
def test_local_agg_gmm_cuda_normalize_feat_false_paths():
    torch.manual_seed(41)
    torch.cuda.manual_seed_all(41)

    device = torch.device("cuda")
    dtype = torch.float32
    b, p, g, c = 1, 256, 48, 4
    num_sigma = 100.0

    x = torch.randn(b, p, 3, device=device, dtype=dtype)
    m = torch.randn(b, g, 3, device=device, dtype=dtype)
    s = torch.rand(b, g, 3, device=device, dtype=dtype) * 0.7 + 0.2
    R = _random_rotations(b, g, device=device, dtype=dtype)
    feat = torch.randn(b, g, c, device=device, dtype=dtype)

    cuda_fn = local_agg_gmm_cuda
    auto_fn = local_agg_gmm
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "disable"):
        cuda_fn = torch._dynamo.disable(local_agg_gmm_cuda)
        auto_fn = torch._dynamo.disable(local_agg_gmm)

    ref = _run_global_with_grads(x, m, s, R, feat, normalize_feat=False)

    out_train = _run_local_cuda_with_grads(
        cuda_fn,
        x[0],
        m[0],
        s[0],
        R[0],
        feat[0],
        num_sigma=num_sigma,
        perf_mode='train',
        normalize_feat=False,
    )
    out_infer = _run_local_cuda_with_grads(
        cuda_fn,
        x[0],
        m[0],
        s[0],
        R[0],
        feat[0],
        num_sigma=num_sigma,
        perf_mode='infer',
        normalize_feat=False,
    )
    out_auto = _run_local_cuda_with_grads(
        auto_fn,
        x[0],
        m[0],
        s[0],
        R[0],
        feat[0],
        num_sigma=num_sigma,
        perf_mode='train',
        normalize_feat=False,
    )

    den_norm, feat_norm = cuda_fn(
        x[0],
        m[0],
        s[0],
        R[0],
        feat[0],
        num_sigma=num_sigma,
        axes_order=[2, 0, 1],
        ret_idx=False,
        mahal_filter=False,
        perf_mode='train',
        normalize_feat=True,
    )
    assert torch.allclose(den_norm, out_train["density"], rtol=1e-5, atol=1e-5)
    assert not torch.allclose(feat_norm, out_train["feat"], rtol=1e-3, atol=1e-4)

    x_i = x[0].clone().detach().requires_grad_(True)
    m_i = m[0].clone().detach().requires_grad_(True)
    s_i = s[0].clone().detach().requires_grad_(True)
    R_i = R[0].clone().detach().requires_grad_(True)
    feat_i = feat[0].clone().detach().requires_grad_(True)
    den_x, feat_x = cuda_fn(
        x_i,
        m_i,
        s_i,
        R_i,
        feat_i,
        num_sigma=num_sigma,
        axes_order=[2, 0, 1],
        ret_idx=False,
        mahal_filter=False,
        perf_mode='train',
        normalize_feat=False,
    )
    (den_x.mean() + 0.1 * feat_x.square().mean()).backward()
    assert x_i.grad is None

    for tag, out in (
        ("train", out_train),
        ("infer", out_infer),
        ("auto", out_auto),
    ):
        den_err = _agg_error(out["density"].unsqueeze(0), ref["density"])
        feat_err = _agg_error(out["feat"].unsqueeze(0), ref["feat"])
        grad_err = {
            "m": _agg_error(out["grads"]["m"].unsqueeze(0), ref["grads"]["m"]),
            "s": _agg_error(out["grads"]["s"].unsqueeze(0), ref["grads"]["s"]),
            "R": _agg_error(out["grads"]["R"].unsqueeze(0), ref["grads"]["R"]),
            "feat": _agg_error(out["grads"]["feat"].unsqueeze(0), ref["grads"]["feat"]),
        }

        print(
            f"\n[local_agg_gmm_cuda normalize_feat=False {tag}] "
            f"density_rel={den_err['rel_l2']:.6e}, feat_rel={feat_err['rel_l2']:.6e}"
        )
        for name, err in grad_err.items():
            print(f"  {name:4s} grad_rel={err['rel_l2']:.6e}")

        assert den_err["rel_l2"] < 5e-2
        assert feat_err["rel_l2"] < 5e-2
        assert grad_err["m"]["rel_l2"] < 5e-2
        assert grad_err["s"]["rel_l2"] < 5e-2
        assert grad_err["R"]["rel_l2"] < 5e-2
        assert grad_err["feat"]["rel_l2"] < 5e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not has_cuda_extension(), reason="torch_gmm CUDA extension is not available")
def test_local_agg_gmm_cuda_feat_none_density_only_paths():
    torch.manual_seed(43)
    torch.cuda.manual_seed_all(43)

    device = torch.device("cuda")
    dtype = torch.float32
    b, p, g = 1, 256, 48
    num_sigma = 100.0

    x = torch.randn(b, p, 3, device=device, dtype=dtype)
    m = torch.randn(b, g, 3, device=device, dtype=dtype)
    s = torch.rand(b, g, 3, device=device, dtype=dtype) * 0.7 + 0.2
    R = _random_rotations(b, g, device=device, dtype=dtype)

    cuda_fn = local_agg_gmm_cuda
    auto_fn = local_agg_gmm
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "disable"):
        cuda_fn = torch._dynamo.disable(local_agg_gmm_cuda)
        auto_fn = torch._dynamo.disable(local_agg_gmm)

    ref = _run_global_with_grads(x, m, s, R, feat=None)

    out_train = _run_local_cuda_with_grads(
        cuda_fn,
        x[0],
        m[0],
        s[0],
        R[0],
        feat=None,
        num_sigma=num_sigma,
        perf_mode='train',
    )
    out_infer = _run_local_cuda_with_grads(
        cuda_fn,
        x[0],
        m[0],
        s[0],
        R[0],
        feat=None,
        num_sigma=num_sigma,
        perf_mode='infer',
    )
    out_auto = _run_local_cuda_with_grads(
        auto_fn,
        x[0],
        m[0],
        s[0],
        R[0],
        feat=None,
        num_sigma=num_sigma,
        perf_mode='train',
    )

    x_i = x[0].clone().detach().requires_grad_(True)
    m_i = m[0].clone().detach().requires_grad_(True)
    s_i = s[0].clone().detach().requires_grad_(True)
    R_i = R[0].clone().detach().requires_grad_(True)
    den_x, feat_x = cuda_fn(
        x_i,
        m_i,
        s_i,
        R_i,
        None,
        num_sigma=num_sigma,
        axes_order=[2, 0, 1],
        ret_idx=False,
        mahal_filter=False,
        perf_mode='train',
    )
    assert feat_x is None
    den_x.mean().backward()
    assert x_i.grad is None

    for tag, out in (
        ("train", out_train),
        ("infer", out_infer),
        ("auto", out_auto),
    ):
        assert out["feat"] is None
        assert out["grads"]["feat"] is None
        assert out["idx_pts"].numel() == out["idx_gs"].numel()
        assert out["idx_pts"].numel() > 0

        den_err = _agg_error(out["density"].unsqueeze(0), ref["density"])
        grad_err = {
            "m": _agg_error(out["grads"]["m"].unsqueeze(0), ref["grads"]["m"]),
            "s": _agg_error(out["grads"]["s"].unsqueeze(0), ref["grads"]["s"]),
            "R": _agg_error(out["grads"]["R"].unsqueeze(0), ref["grads"]["R"]),
        }

        print(
            f"\n[local_agg_gmm_cuda feat=None {tag}] "
            f"density_rel={den_err['rel_l2']:.6e}"
        )
        for name, err in grad_err.items():
            print(f"  {name:4s} grad_rel={err['rel_l2']:.6e}")

        assert torch.isfinite(out["density"]).all()
        assert torch.isfinite(out["grads"]["m"]).all()
        assert torch.isfinite(out["grads"]["s"]).all()
        assert torch.isfinite(out["grads"]["R"]).all()

        assert den_err["rel_l2"] < 5e-2
        assert grad_err["m"]["rel_l2"] < 5e-2
        assert grad_err["s"]["rel_l2"] < 5e-2
        assert grad_err["R"]["rel_l2"] < 5e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not has_cuda_extension(), reason="torch_gmm CUDA extension is not available")
@pytest.mark.parametrize("normalize_feat", [True, False])
@pytest.mark.parametrize("perf_mode", ["train", "infer"])
def test_local_agg_gmm_feat_only_matches_fused_cuda(normalize_feat, perf_mode):
    torch.manual_seed(47)
    torch.cuda.manual_seed_all(47)

    device = torch.device("cuda")
    dtype = torch.float32
    p, g, c = 384, 64, 5
    num_sigma = 100.0

    x = torch.randn(p, 3, device=device, dtype=dtype)
    m = torch.randn(g, 3, device=device, dtype=dtype)
    s = torch.rand(g, 3, device=device, dtype=dtype) * 0.7 + 0.2
    R = _random_rotations(1, g, device=device, dtype=dtype)[0]
    feat = torch.randn(g, c, device=device, dtype=dtype)

    cuda_fn = local_agg_gmm_cuda
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "disable"):
        cuda_fn = torch._dynamo.disable(local_agg_gmm_cuda)

    fused = _run_local_cuda_with_grads(
        cuda_fn,
        x,
        m,
        s,
        R,
        feat,
        num_sigma=num_sigma,
        perf_mode=perf_mode,
        normalize_feat=normalize_feat,
    )
    split = _run_split_local_gmm_with_grads(
        x,
        m,
        s,
        R,
        feat,
        num_sigma=num_sigma,
        perf_mode=perf_mode,
        normalize_feat=normalize_feat,
    )

    x_i = x.clone().detach().requires_grad_(True)
    m_i = m.clone().detach().requires_grad_(True)
    s_i = s.clone().detach().requires_grad_(True)
    R_i = R.clone().detach().requires_grad_(True)
    feat_i = feat.clone().detach().requires_grad_(True)
    density_sum, density_pair, idx_pts, idx_gs = local_agg_gmm_density(
        x_i,
        m_i,
        s_i,
        R_i,
        num_sigma=num_sigma,
        axes_order=[2, 0, 1],
        mahal_filter=False,
        perf_mode=perf_mode,
    )
    feat_wsum = local_agg_gmm_feat(
        density_pair,
        density_sum,
        feat_i,
        idx_pts,
        idx_gs,
        normalize_feat=normalize_feat,
        sorted_by_point=perf_mode == "train",
    )
    if perf_mode == "train":
        feat_wsum_unsorted_path = local_agg_gmm_feat(
            density_pair.detach(),
            density_sum.detach(),
            feat_i.detach(),
            idx_pts,
            idx_gs,
            normalize_feat=normalize_feat,
            sorted_by_point=False,
        )
        assert torch.allclose(feat_wsum.detach(), feat_wsum_unsorted_path, rtol=1e-5, atol=1e-5)
    (density_sum.mean() + 0.1 * feat_wsum.square().mean()).backward()
    assert x_i.grad is None
    assert idx_pts.numel() == idx_gs.numel()
    assert idx_pts.numel() > 0

    den_err = _agg_error(split["density"], fused["density"])
    feat_err = _agg_error(split["feat"], fused["feat"])
    grad_err = {
        "m": _agg_error(split["grads"]["m"], fused["grads"]["m"]),
        "s": _agg_error(split["grads"]["s"], fused["grads"]["s"]),
        "R": _agg_error(split["grads"]["R"], fused["grads"]["R"]),
        "feat": _agg_error(split["grads"]["feat"], fused["grads"]["feat"]),
    }

    print(
        f"\n[local_agg_gmm feat-only {perf_mode} normalize_feat={normalize_feat}] "
        f"density_rel={den_err['rel_l2']:.6e}, feat_rel={feat_err['rel_l2']:.6e}"
    )
    for name, err in grad_err.items():
        print(f"  {name:4s} grad_rel={err['rel_l2']:.6e}")

    assert torch.allclose(split["density"], fused["density"], rtol=1e-5, atol=1e-5)
    assert torch.allclose(split["feat"], fused["feat"], rtol=1e-5, atol=1e-5)
    assert grad_err["m"]["rel_l2"] < 2e-2
    assert grad_err["s"]["rel_l2"] < 2e-2
    assert grad_err["R"]["rel_l2"] < 2e-2
    assert grad_err["feat"]["rel_l2"] < 2e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not has_cuda_extension(), reason="torch_gmm CUDA extension is not available")
def test_local_agg_gmm_cuda_infer_peak_memory_lower_than_train():
    torch.manual_seed(41)
    torch.cuda.manual_seed_all(41)

    device = torch.device("cuda")
    dtype = torch.float32
    p, g, c = 20000, 1024, 8
    num_sigma = 6.0

    x = torch.randn(p, 3, device=device, dtype=dtype)
    m = torch.randn(g, 3, device=device, dtype=dtype)
    s = torch.rand(g, 3, device=device, dtype=dtype) * 0.7 + 0.2
    R = _random_rotations(1, g, device=device, dtype=dtype)[0]
    feat = torch.randn(g, c, device=device, dtype=dtype)

    fn = local_agg_gmm_cuda
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "disable"):
        fn = torch._dynamo.disable(local_agg_gmm_cuda)

    def run_mode(mode: str):
        m_i = m.clone().detach().requires_grad_(True)
        s_i = s.clone().detach().requires_grad_(True)
        R_i = R.clone().detach().requires_grad_(True)
        feat_i = feat.clone().detach().requires_grad_(True)

        den, feat_wsum = fn(
            x,
            m_i,
            s_i,
            R_i,
            feat_i,
            num_sigma=num_sigma,
            axes_order=[2, 0, 1],
            ret_idx=False,
            mahal_filter=False,
            perf_mode=mode,
        )
        loss = den.mean() + 0.1 * feat_wsum.square().mean()
        loss.backward()

    torch.cuda.reset_peak_memory_stats()
    run_mode('train')
    mem_train = torch.cuda.max_memory_allocated()

    torch.cuda.reset_peak_memory_stats()
    run_mode('infer')
    mem_infer = torch.cuda.max_memory_allocated()

    print(f"\n[peak memory] train={mem_train/1024**2:.2f} MB, infer={mem_infer/1024**2:.2f} MB")
    assert mem_infer < mem_train


def _benchmark_cuda_call(fn, warmup=3, repeats=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(repeats):
        fn()
    end.record()
    torch.cuda.synchronize()

    return start.elapsed_time(end) / repeats


def _benchmark_cuda_call_safe(fn, warmup=3, repeats=10):
    try:
        return _benchmark_cuda_call(fn, warmup=warmup, repeats=repeats), None
    except RuntimeError as exc:
        msg = str(exc).lower()
        if "out of memory" in msg or "cuda error: out of memory" in msg:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return None, "OOM"
        raise


def _fmt_time(value, status=None):
    if status is not None:
        return status
    return f"{value:.2f}"


def _fmt_speed(value):
    if value is None:
        return "-"
    return f"{value:.2f}x"


def _fmt_mem(value, status=None):
    if status is not None:
        return "-"
    return f"{value:.2f}"


def _local_agg_gmm_torch_forced_torch_pairs(
    local_fn,
    x,
    m,
    s,
    R,
    feat,
    num_sigma,
    axes_order,
    ret_idx=False,
):
    original_find_pairs_3d = gmm_mod.find_pairs_3D

    def forced_find_pairs_3d(data, means, Covs, axes_order=(2, 0, 1), num_sigma=3, mahal_filter=False, backend='auto', iCovs=None):
        return original_find_pairs_3d(
            data,
            means,
            Covs,
            axes_order=axes_order,
            num_sigma=num_sigma,
            mahal_filter=mahal_filter,
            backend='torch',
            iCovs=iCovs,
        )

    gmm_mod.find_pairs_3D = forced_find_pairs_3d
    try:
        return local_fn(
            x,
            m,
            s,
            R,
            feat,
            num_sigma=num_sigma,
            axes_order=axes_order,
            ret_idx=ret_idx,
        )
    finally:
        gmm_mod.find_pairs_3D = original_find_pairs_3d


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not has_cuda_extension(), reason="torch_gmm CUDA extension is not available")
@pytest.mark.parametrize("p,g,c", [(1024, 128, 8), (4096, 512, 8)])
def test_local_agg_gmm_cuda_error_against_global(p, g, c):
    torch.manual_seed(7)
    torch.cuda.manual_seed_all(7)

    device = torch.device("cuda")
    dtype = torch.float32
    b = 1
    num_sigma = 6.0

    x = torch.randn(b, p, 3, device=device, dtype=dtype)
    m = torch.randn(b, g, 3, device=device, dtype=dtype)
    s = torch.rand(b, g, 3, device=device, dtype=dtype) * 0.7 + 0.2
    R = _random_rotations(b, g, device=device, dtype=dtype)
    feat = torch.randn(b, g, c, device=device, dtype=dtype)

    local_fn = local_agg_gmm_cuda
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "disable"):
        local_fn = torch._dynamo.disable(local_agg_gmm_cuda)

    ref = _run_global_with_grads(x, m, s, R, feat)
    out = _run_local_cuda_with_grads(local_fn, x[0], m[0], s[0], R[0], feat[0], num_sigma=num_sigma)

    den_cuda = out["density"].unsqueeze(0)
    feat_cuda = out["feat"].unsqueeze(0)

    den_err = _agg_error(den_cuda, ref["density"])
    feat_err = _agg_error(feat_cuda, ref["feat"])
    grad_err = {
        "m": _agg_error(out["grads"]["m"].unsqueeze(0), ref["grads"]["m"]),
        "s": _agg_error(out["grads"]["s"].unsqueeze(0), ref["grads"]["s"]),
        "R": _agg_error(out["grads"]["R"].unsqueeze(0), ref["grads"]["R"]),
        "feat": _agg_error(out["grads"]["feat"].unsqueeze(0), ref["grads"]["feat"]),
    }

    print(
        f"\n[local_agg_gmm_cuda(csrc) vs global_agg_gmm] P={p}, G={g}, C={c}, "
        f"pairs={out['idx_pts'].numel()}, num_sigma={num_sigma}"
    )
    print(
        "  density -> "
        f"mae={den_err['mae']:.6e}, max_abs={den_err['max_abs']:.6e}, rel_l2={den_err['rel_l2']:.6e}"
    )
    print(
        "  feat    -> "
        f"mae={feat_err['mae']:.6e}, max_abs={feat_err['max_abs']:.6e}, rel_l2={feat_err['rel_l2']:.6e}"
    )
    print("  backward:")
    for name, err in grad_err.items():
        print(
            f"    {name:4s} -> "
            f"mae={err['mae']:.6e}, max_abs={err['max_abs']:.6e}, rel_l2={err['rel_l2']:.6e}"
        )

    assert out["idx_pts"].numel() == out["idx_gs"].numel()
    assert torch.isfinite(den_cuda).all()
    assert torch.isfinite(feat_cuda).all()
    for gval in out["grads"].values():
        assert torch.isfinite(gval).all()

    assert den_err["rel_l2"] < 0.25
    assert feat_err["rel_l2"] < 0.25
    assert grad_err["m"]["rel_l2"] < 0.25
    assert grad_err["s"]["rel_l2"] < 0.25
    assert grad_err["R"]["rel_l2"] < 0.25
    assert grad_err["feat"]["rel_l2"] < 0.25


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not has_cuda_extension(), reason="torch_gmm CUDA extension is not available")
def test_local_agg_gmm_cuda_vs_pytorch_benchmark():
    torch.manual_seed(17)
    torch.cuda.manual_seed_all(17)

    device = torch.device("cuda")
    dtype = torch.float32
    b = 1
    c = 8
    num_sigma = 6.0

    test_cases = [
        ("P=1K, G=128", 1024, 128),
        ("P=4K, G=512", 4096, 512),
        ("P=8K, G=1024", 8192, 1024),
        ("P=100K, G=1024", 100000, 1024),
        ("P=100K, G=5K", 100000, 5000),
    ]

    row_fmt = "{:<13} {:>10} {:>10} {:>10} {:>8} {:>8} {:>10} {:>10} {:>10}"
    header = row_fmt.format(
        "Scale",
        "TorchFwd",
        "TrainFwd",
        "InferFwd",
        "TrainUp",
        "InferUp",
        "TorchMem",
        "TrainMem",
        "InferMem",
    )
    line_len = len(header)

    print("\n" + "=" * line_len)
    print("local_agg_gmm Forward Benchmark")
    print("=" * line_len)
    print(header)
    print("-" * line_len)

    cuda_fn = local_agg_gmm_cuda
    torch_fn = local_agg_gmm_torch
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "disable"):
        cuda_fn = torch._dynamo.disable(local_agg_gmm_cuda)
        torch_fn = torch._dynamo.disable(local_agg_gmm_torch)

    warmup = 3
    repeats = 10

    for name, p, g in test_cases:
        x = torch.randn(b, p, 3, device=device, dtype=dtype)
        m = torch.randn(b, g, 3, device=device, dtype=dtype)
        s = torch.rand(b, g, 3, device=device, dtype=dtype) * 0.7 + 0.2
        R = _random_rotations(b, g, device=device, dtype=dtype)
        feat = torch.randn(b, g, c, device=device, dtype=dtype)

        def run_cuda():
            return cuda_fn(
                x[0],
                m[0],
                s[0],
                R[0],
                feat[0],
                num_sigma=num_sigma,
                axes_order=[2, 0, 1],
                ret_idx=False,
                mahal_filter=False,
                perf_mode='train',
            )

        def run_cuda_infer():
            return cuda_fn(
                x[0],
                m[0],
                s[0],
                R[0],
                feat[0],
                num_sigma=num_sigma,
                axes_order=[2, 0, 1],
                ret_idx=False,
                mahal_filter=False,
                perf_mode='infer',
            )

        def run_torch():
            return torch_fn(
                x[0],
                m[0],
                s[0],
                R[0],
                feat[0],
                num_sigma=num_sigma,
                axes_order=[2, 0, 1],
                ret_idx=False,
            )

        torch.cuda.reset_peak_memory_stats()
        t_torch_ms, torch_status = _benchmark_cuda_call_safe(run_torch, warmup=warmup, repeats=repeats)
        mem_torch_mb = torch.cuda.max_memory_allocated() / 1024**2

        torch.cuda.reset_peak_memory_stats()
        t_cuda_ms, train_status = _benchmark_cuda_call_safe(run_cuda, warmup=warmup, repeats=repeats)
        mem_cuda_mb = torch.cuda.max_memory_allocated() / 1024**2

        torch.cuda.reset_peak_memory_stats()
        t_infer_ms, infer_status = _benchmark_cuda_call_safe(run_cuda_infer, warmup=warmup, repeats=repeats)
        mem_infer_mb = torch.cuda.max_memory_allocated() / 1024**2

        speedup_train = None
        speedup_infer = None
        if not (torch_status or train_status or infer_status):
            speedup_train = t_torch_ms / t_cuda_ms if t_cuda_ms > 0 else float("inf")
            speedup_infer = t_torch_ms / t_infer_ms if t_infer_ms > 0 else float("inf")

        print(
            row_fmt.format(
                name,
                _fmt_time(t_torch_ms, torch_status),
                _fmt_time(t_cuda_ms, train_status),
                _fmt_time(t_infer_ms, infer_status),
                _fmt_speed(speedup_train),
                _fmt_speed(speedup_infer),
                _fmt_mem(mem_torch_mb, torch_status),
                _fmt_mem(mem_cuda_mb, train_status),
                _fmt_mem(mem_infer_mb, infer_status),
            )
        )

        if torch_status or train_status or infer_status:
            continue

        assert t_torch_ms > 0
        assert t_cuda_ms > 0
        assert t_infer_ms > 0
        assert mem_torch_mb > 0
        assert mem_cuda_mb > 0
        assert mem_infer_mb > 0

    print("=" * line_len)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not has_cuda_extension(), reason="torch_gmm CUDA extension is not available")
def test_local_agg_gmm_cuda_vs_pytorch_backward_benchmark():
    torch.manual_seed(23)
    torch.cuda.manual_seed_all(23)

    device = torch.device("cuda")
    dtype = torch.float32
    b = 1
    c = 8
    num_sigma = 6.0

    test_cases = [
        ("P=1K, G=128", 1024, 128),
        ("P=4K, G=512", 4096, 512),
        ("P=8K, G=1024", 8192, 1024),
        ("P=100K, G=1024", 100000, 1024),
        ("P=100K, G=5K", 100000, 5000),
    ]

    row_fmt = "{:<13} {:>10} {:>10} {:>10} {:>8} {:>8} {:>10} {:>10} {:>10}"
    header = row_fmt.format(
        "Scale",
        "TorchFB",
        "TrainFB",
        "InferFB",
        "TrainUp",
        "InferUp",
        "TorchMem",
        "TrainMem",
        "InferMem",
    )
    line_len = len(header)

    print("\n" + "=" * line_len)
    print("local_agg_gmm Forward+Backward Benchmark")
    print("=" * line_len)
    print(header)
    print("-" * line_len)

    cuda_fn = local_agg_gmm_cuda
    torch_fn = local_agg_gmm_torch
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "disable"):
        cuda_fn = torch._dynamo.disable(local_agg_gmm_cuda)
        torch_fn = torch._dynamo.disable(local_agg_gmm_torch)

    warmup = 2
    repeats = 5

    for name, p, g in test_cases:
        x0 = torch.randn(b, p, 3, device=device, dtype=dtype)
        m0 = torch.randn(b, g, 3, device=device, dtype=dtype)
        s0 = torch.rand(b, g, 3, device=device, dtype=dtype) * 0.7 + 0.2
        R0 = _random_rotations(b, g, device=device, dtype=dtype)
        feat0 = torch.randn(b, g, c, device=device, dtype=dtype)

        def run_cuda_fb():
            x = x0[0].clone().detach().requires_grad_(False)
            m = m0[0].clone().detach().requires_grad_(True)
            s = s0[0].clone().detach().requires_grad_(True)
            R = R0[0].clone().detach().requires_grad_(True)
            feat = feat0[0].clone().detach().requires_grad_(True)

            den, feat_wsum = cuda_fn(
                x,
                m,
                s,
                R,
                feat,
                num_sigma=num_sigma,
                axes_order=[2, 0, 1],
                ret_idx=False,
                mahal_filter=False,
                perf_mode='train',
            )
            loss = den.mean() + 0.1 * feat_wsum.square().mean()
            loss.backward()

        def run_cuda_infer_fb():
            x = x0[0].clone().detach().requires_grad_(False)
            m = m0[0].clone().detach().requires_grad_(True)
            s = s0[0].clone().detach().requires_grad_(True)
            R = R0[0].clone().detach().requires_grad_(True)
            feat = feat0[0].clone().detach().requires_grad_(True)

            den, feat_wsum = cuda_fn(
                x,
                m,
                s,
                R,
                feat,
                num_sigma=num_sigma,
                axes_order=[2, 0, 1],
                ret_idx=False,
                mahal_filter=False,
                perf_mode='infer',
            )
            loss = den.mean() + 0.1 * feat_wsum.square().mean()
            loss.backward()

        def run_torch_fb():
            x = x0[0].clone().detach().requires_grad_(False)
            m = m0[0].clone().detach().requires_grad_(True)
            s = s0[0].clone().detach().requires_grad_(True)
            R = R0[0].clone().detach().requires_grad_(True)
            feat = feat0[0].clone().detach().requires_grad_(True)

            den, feat_wsum = torch_fn(
                x,
                m,
                s,
                R,
                feat,
                num_sigma=num_sigma,
                axes_order=[2, 0, 1],
                ret_idx=False,
            )
            loss = den.mean() + 0.1 * feat_wsum.square().mean()
            loss.backward()

        torch.cuda.reset_peak_memory_stats()
        t_torch_ms, torch_status = _benchmark_cuda_call_safe(run_torch_fb, warmup=warmup, repeats=repeats)
        mem_torch_mb = torch.cuda.max_memory_allocated() / 1024**2

        torch.cuda.reset_peak_memory_stats()
        t_cuda_ms, train_status = _benchmark_cuda_call_safe(run_cuda_fb, warmup=warmup, repeats=repeats)
        mem_cuda_mb = torch.cuda.max_memory_allocated() / 1024**2

        torch.cuda.reset_peak_memory_stats()
        t_infer_ms, infer_status = _benchmark_cuda_call_safe(run_cuda_infer_fb, warmup=warmup, repeats=repeats)
        mem_infer_mb = torch.cuda.max_memory_allocated() / 1024**2

        speedup_train = None
        speedup_infer = None
        if not (torch_status or train_status or infer_status):
            speedup_train = t_torch_ms / t_cuda_ms if t_cuda_ms > 0 else float("inf")
            speedup_infer = t_torch_ms / t_infer_ms if t_infer_ms > 0 else float("inf")

        print(
            row_fmt.format(
                name,
                _fmt_time(t_torch_ms, torch_status),
                _fmt_time(t_cuda_ms, train_status),
                _fmt_time(t_infer_ms, infer_status),
                _fmt_speed(speedup_train),
                _fmt_speed(speedup_infer),
                _fmt_mem(mem_torch_mb, torch_status),
                _fmt_mem(mem_cuda_mb, train_status),
                _fmt_mem(mem_infer_mb, infer_status),
            )
        )

        if torch_status or train_status or infer_status:
            continue

        assert t_torch_ms > 0
        assert t_cuda_ms > 0
        assert t_infer_ms > 0
        assert mem_torch_mb > 0
        assert mem_cuda_mb > 0
        assert mem_infer_mb > 0

    print("=" * line_len)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not has_cuda_extension(), reason="torch_gmm CUDA extension is not available")
def test_local_agg_gmm_pytorch_forced_torch_pairs_benchmark():
    torch.manual_seed(29)
    torch.cuda.manual_seed_all(29)

    device = torch.device("cuda")
    dtype = torch.float32
    b = 1
    c = 8
    num_sigma = 6.0

    test_cases = [
        ("P=1K, G=128", 1024, 128),
        ("P=4K, G=512", 4096, 512),
        ("P=8K, G=1024", 8192, 1024),
        ("P=100K, G=1024", 100000, 1024),
        ("P=100K, G=5K", 100000, 5000),
    ]

    row_fmt = "{:<13} {:>10} {:>10} {:>8} {:>12} {:>11} {:>8}"
    header = row_fmt.format(
        "Scale", "TorchPair", "TrainPair", "TrainUp", "TorchPairMem", "TrainPairMem", "MemR"
    )
    line_len = len(header)

    print("\n" + "=" * line_len)
    print("local_agg_gmm Benchmark (find_pairs_3D forced torch)")
    print("=" * line_len)
    print(header)
    print("-" * line_len)

    cuda_fn = local_agg_gmm_cuda
    torch_fn = local_agg_gmm_torch
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "disable"):
        cuda_fn = torch._dynamo.disable(local_agg_gmm_cuda)
        torch_fn = torch._dynamo.disable(local_agg_gmm_torch)

    warmup = 3
    repeats = 10

    for name, p, g in test_cases:
        x = torch.randn(b, p, 3, device=device, dtype=dtype)
        m = torch.randn(b, g, 3, device=device, dtype=dtype)
        s = torch.rand(b, g, 3, device=device, dtype=dtype) * 0.7 + 0.2
        R = _random_rotations(b, g, device=device, dtype=dtype)
        feat = torch.randn(b, g, c, device=device, dtype=dtype)

        def run_torch_forced_pairs():
            return _local_agg_gmm_torch_forced_torch_pairs(
                torch_fn,
                x[0],
                m[0],
                s[0],
                R[0],
                feat[0],
                num_sigma=num_sigma,
                axes_order=[2, 0, 1],
                ret_idx=False,
            )

        def run_cuda():
            return cuda_fn(
                x[0],
                m[0],
                s[0],
                R[0],
                feat[0],
                num_sigma=num_sigma,
                axes_order=[2, 0, 1],
                ret_idx=False,
                mahal_filter=False,
            )

        torch.cuda.reset_peak_memory_stats()
        t_torch_ms, torch_status = _benchmark_cuda_call_safe(run_torch_forced_pairs, warmup=warmup, repeats=repeats)
        mem_torch_mb = torch.cuda.max_memory_allocated() / 1024**2

        torch.cuda.reset_peak_memory_stats()
        t_cuda_ms, fast_status = _benchmark_cuda_call_safe(run_cuda, warmup=warmup, repeats=repeats)
        mem_cuda_mb = torch.cuda.max_memory_allocated() / 1024**2

        speedup = None
        mem_ratio = None
        if not (torch_status or fast_status):
            speedup = t_torch_ms / t_cuda_ms if t_cuda_ms > 0 else float("inf")
            mem_ratio = mem_torch_mb / mem_cuda_mb if mem_cuda_mb > 0 else float("inf")

        print(
            row_fmt.format(
                name,
                _fmt_time(t_torch_ms, torch_status),
                _fmt_time(t_cuda_ms, fast_status),
                _fmt_speed(speedup),
                _fmt_mem(mem_torch_mb, torch_status),
                _fmt_mem(mem_cuda_mb, fast_status),
                _fmt_speed(mem_ratio),
            )
        )

        if torch_status or fast_status:
            continue

        assert t_torch_ms > 0
        assert t_cuda_ms > 0
        assert mem_torch_mb > 0
        assert mem_cuda_mb > 0

    print("=" * line_len)
