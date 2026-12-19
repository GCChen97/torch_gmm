"""Local SQMM forward/backward error report against global SQMM baseline."""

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

from torch_gmm import global_agg_sqmm, has_cuda_extension, local_agg_sqmm
import torch_gmm.sqmm as sqmm_mod


def _random_rotations(num_gaussians: int, device, dtype):
    a = torch.randn(num_gaussians, 3, 3, device=device, dtype=dtype)
    q, _ = torch.linalg.qr(a)

    det = torch.det(q)
    sign = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
    q[:, :, 2] = q[:, :, 2] * sign[:, None]
    return q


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


def _rel_l2(pred: torch.Tensor, ref: torch.Tensor, eps: float = 1e-12):
    return (torch.linalg.norm(pred - ref) / (torch.linalg.norm(ref) + eps)).item()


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


def _run_global_with_grads(x, m, s, R, e1e2, feat):
    x_i = x.clone().detach().requires_grad_(False)
    m_i = m.clone().detach().requires_grad_(True)
    s_i = s.clone().detach().requires_grad_(True)
    R_i = R.clone().detach().requires_grad_(True)
    e1e2_i = e1e2.clone().detach().requires_grad_(True)
    feat_i = feat.clone().detach().requires_grad_(True)

    den, feat_wsum = global_agg_sqmm(
        x_i.unsqueeze(0),
        m_i.unsqueeze(0),
        s_i.unsqueeze(0),
        R_i.unsqueeze(0),
        e1e2_i.unsqueeze(0),
        feat_i.unsqueeze(0),
    )
    den = den[0]
    feat_wsum = feat_wsum[0]

    loss = den.mean()
    if feat_wsum is not None:
        loss = loss + 0.1 * feat_wsum.square().mean()
    loss.backward()

    return {
        "density": den.detach(),
        "feat": feat_wsum.detach(),
        "grads": {
            "m": _safe_detach(m_i.grad),
            "s": _safe_detach(s_i.grad),
            "R": _safe_detach(R_i.grad),
            "e1e2": _safe_detach(e1e2_i.grad),
            "feat": _safe_detach(feat_i.grad),
        },
    }


def _run_local_with_grads(x, m, s, R, e1e2, feat, num_sigma):
    x_i = x.clone().detach().requires_grad_(False)
    m_i = m.clone().detach().requires_grad_(True)
    s_i = s.clone().detach().requires_grad_(True)
    R_i = R.clone().detach().requires_grad_(True)
    e1e2_i = e1e2.clone().detach().requires_grad_(True)
    feat_i = feat.clone().detach().requires_grad_(True)

    den, feat_wsum = local_agg_sqmm(
        x_i,
        m_i,
        s_i,
        R_i,
        e1e2_i,
        feat_i,
        num_sigma=num_sigma,
        axes_order=[2, 0, 1],
        ret_idx=False,
    )

    loss = den.mean()
    if feat_wsum is not None:
        loss = loss + 0.1 * feat_wsum.square().mean()
    loss.backward()

    return {
        "density": den.detach(),
        "feat": feat_wsum.detach(),
        "grads": {
            "m": _safe_detach(m_i.grad),
            "s": _safe_detach(s_i.grad),
            "R": _safe_detach(R_i.grad),
            "e1e2": _safe_detach(e1e2_i.grad),
            "feat": _safe_detach(feat_i.grad),
        },
    }


def _run_local_cuda_mode_with_grads(x, m, s, R, e1e2, feat, num_sigma, perf_mode):
    x_i = x.clone().detach().requires_grad_(False)
    m_i = m.clone().detach().requires_grad_(True)
    s_i = s.clone().detach().requires_grad_(True)
    R_i = R.clone().detach().requires_grad_(True)
    e1e2_i = e1e2.clone().detach().requires_grad_(True)
    feat_i = feat.clone().detach().requires_grad_(True)

    den, feat_wsum = local_agg_sqmm(
        x_i,
        m_i,
        s_i,
        R_i,
        e1e2_i,
        feat_i,
        num_sigma=num_sigma,
        axes_order=[2, 0, 1],
        ret_idx=False,
        perf_mode=perf_mode,
    )

    loss = den.mean()
    if feat_wsum is not None:
        loss = loss + 0.1 * feat_wsum.square().mean()
    loss.backward()

    return {
        "density": den.detach(),
        "feat": feat_wsum.detach(),
        "grads": {
            "m": _safe_detach(m_i.grad),
            "s": _safe_detach(s_i.grad),
            "R": _safe_detach(R_i.grad),
            "e1e2": _safe_detach(e1e2_i.grad),
            "feat": _safe_detach(feat_i.grad),
        },
    }


def _run_local_cuda_fixed_pairs_with_grads(x, m, s, R, e1e2, feat, perf_mode):
    x_i = x.clone().detach().requires_grad_(False)
    m_i = m.clone().detach().requires_grad_(True)
    s_i = s.clone().detach().requires_grad_(True)
    R_i = R.clone().detach().requires_grad_(True)
    e1e2_i = e1e2.clone().detach().requires_grad_(True)
    feat_i = feat.clone().detach().requires_grad_(True)

    idx_pts = torch.zeros(1, device=x.device, dtype=torch.int32)
    idx_gs = torch.zeros(1, device=x.device, dtype=torch.int32)

    if perf_mode == "infer":
        den, feat_wsum = sqmm_mod.LocalSQMMInferCudaFunction.apply(
            x_i,
            m_i,
            s_i,
            R_i,
            e1e2_i,
            feat_i,
            idx_pts,
            idx_gs,
            False,
        )
    else:
        den, feat_wsum = sqmm_mod.LocalSQMMTrainCudaFunction.apply(
            x_i,
            m_i,
            s_i,
            R_i,
            e1e2_i,
            feat_i,
            idx_pts,
            idx_gs,
            False,
            False,
        )

    loss = den.mean() + 0.1 * feat_wsum.square().mean()
    loss.backward()

    return {
        "density": den.detach(),
        "feat": feat_wsum.detach(),
        "grads": {
            "m": _safe_detach(m_i.grad),
            "s": _safe_detach(s_i.grad),
            "R": _safe_detach(R_i.grad),
            "e1e2": _safe_detach(e1e2_i.grad),
            "feat": _safe_detach(feat_i.grad),
        },
    }


@pytest.mark.parametrize("p,g,c,num_sigma", [(512, 128, 8, 6.0), (2048, 384, 8, 6.0)])
def test_local_agg_sqmm_forward_backward_error_against_global(p, g, c, num_sigma):
    torch.manual_seed(2026)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2026)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32

    x = torch.randn(p, 3, device=device, dtype=dtype)
    m = torch.randn(g, 3, device=device, dtype=dtype)
    s = torch.rand(g, 3, device=device, dtype=dtype) * 0.8 + 0.2
    R = _random_rotations(g, device=device, dtype=dtype)
    e1e2 = torch.rand(g, 2, device=device, dtype=dtype) * 1.2 + 0.3
    feat = torch.randn(g, c, device=device, dtype=dtype)

    global_out = _run_global_with_grads(x, m, s, R, e1e2, feat)
    local_out = _run_local_with_grads(x, m, s, R, e1e2, feat, num_sigma)

    den_err = _agg_error(local_out["density"], global_out["density"])
    feat_err = _agg_error(local_out["feat"], global_out["feat"])
    grad_err = {
        k: _maybe_error(local_out["grads"][k], global_out["grads"][k])
        for k in global_out["grads"].keys()
    }

    _print_error_report(
        "local_agg_sqmm vs global_agg_sqmm",
        p,
        g,
        den_err,
        feat_err,
        grad_err,
    )

    assert torch.isfinite(local_out["density"]).all()
    assert torch.isfinite(local_out["feat"]).all()
    assert torch.isfinite(global_out["density"]).all()
    assert torch.isfinite(global_out["feat"]).all()
    for grad in local_out["grads"].values():
        if grad is not None:
            assert torch.isfinite(grad).all()
    for grad in global_out["grads"].values():
        if grad is not None:
            assert torch.isfinite(grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not has_cuda_extension(), reason="torch_gmm CUDA extension is not available")
@pytest.mark.parametrize("num_sigma", [3.0, 4.0, 5.0, 6.0, 7.0])
def test_local_agg_sqmm_cuda_modes_error_sweep_against_global(num_sigma):
    torch.manual_seed(2027)
    torch.cuda.manual_seed_all(2027)

    device = torch.device("cuda")
    dtype = torch.float32
    p, g, c = 1024, 256, 8

    x = torch.randn(p, 3, device=device, dtype=dtype)
    m = torch.randn(g, 3, device=device, dtype=dtype)
    s = torch.rand(g, 3, device=device, dtype=dtype) * 0.8 + 0.2
    R = _random_rotations(g, device=device, dtype=dtype)
    e1e2 = torch.rand(g, 2, device=device, dtype=dtype) * 1.2 + 0.3
    feat = torch.randn(g, c, device=device, dtype=dtype)

    global_out = _run_global_with_grads(x, m, s, R, e1e2, feat)

    for perf_mode in ("train", "infer"):
        local_out = _run_local_cuda_mode_with_grads(
            x,
            m,
            s,
            R,
            e1e2,
            feat,
            num_sigma=num_sigma,
            perf_mode=perf_mode,
        )

        den_err = _agg_error(local_out["density"], global_out["density"])
        feat_err = _agg_error(local_out["feat"], global_out["feat"])
        grad_err = {
            k: _maybe_error(local_out["grads"][k], global_out["grads"][k])
            for k in global_out["grads"].keys()
        }

        _print_error_report(
            f"local_agg_sqmm_cuda({perf_mode}, num_sigma={num_sigma:.1f}) vs global_agg_sqmm",
            p,
            g,
            den_err,
            feat_err,
            grad_err,
        )

        assert torch.isfinite(local_out["density"]).all()
        assert torch.isfinite(local_out["feat"]).all()
        for grad in local_out["grads"].values():
            if grad is not None:
                assert torch.isfinite(grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not has_cuda_extension(), reason="torch_gmm CUDA extension is not available")
@pytest.mark.parametrize("num_sigma", [3.0, 4.0, 5.0, 6.0, 7.0])
def test_local_agg_sqmm_cuda_train_infer_direct_consistency(num_sigma):
    torch.manual_seed(2028)
    torch.cuda.manual_seed_all(2028)

    device = torch.device("cuda")
    dtype = torch.float32
    p, g, c = 1024, 256, 8

    x = torch.randn(p, 3, device=device, dtype=dtype)
    m = torch.randn(g, 3, device=device, dtype=dtype)
    s = torch.rand(g, 3, device=device, dtype=dtype) * 0.8 + 0.2
    R = _random_rotations(g, device=device, dtype=dtype)
    e1e2 = torch.rand(g, 2, device=device, dtype=dtype) * 1.2 + 0.3
    feat = torch.randn(g, c, device=device, dtype=dtype)

    out_train = _run_local_cuda_mode_with_grads(
        x,
        m,
        s,
        R,
        e1e2,
        feat,
        num_sigma=num_sigma,
        perf_mode="train",
    )
    out_infer = _run_local_cuda_mode_with_grads(
        x,
        m,
        s,
        R,
        e1e2,
        feat,
        num_sigma=num_sigma,
        perf_mode="infer",
    )

    den_rel = _rel_l2(out_infer["density"], out_train["density"])
    feat_rel = _rel_l2(out_infer["feat"], out_train["feat"])
    grad_rel = {
        k: _rel_l2(out_infer["grads"][k], out_train["grads"][k])
        for k in out_train["grads"].keys()
    }

    print(
        f"\n[train_vs_infer num_sigma={num_sigma:.1f}] "
        f"den_rel={den_rel:.6e}, feat_rel={feat_rel:.6e}, "
        f"m={grad_rel['m']:.6e}, s={grad_rel['s']:.6e}, "
        f"R={grad_rel['R']:.6e}, e1e2={grad_rel['e1e2']:.6e}, feat_g={grad_rel['feat']:.6e}"
    )

    assert den_rel < 5e-6
    assert feat_rel < 5e-6
    assert grad_rel["m"] < 5e-6
    assert grad_rel["s"] < 5e-6
    assert grad_rel["R"] < 5e-6
    assert grad_rel["e1e2"] < 5e-6
    assert grad_rel["feat"] < 5e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not has_cuda_extension(), reason="torch_gmm CUDA extension is not available")
@pytest.mark.parametrize("num_sigma", [3.0, 4.0, 5.0, 6.0, 7.0])
def test_local_agg_sqmm_cuda_extreme_inputs_against_global(num_sigma):
    torch.manual_seed(2029)
    torch.cuda.manual_seed_all(2029)

    device = torch.device("cuda")
    dtype = torch.float32
    p, g, c = 1536, 192, 8

    # Build a hard case: points very close to means + tiny scales + wide e1/e2 range.
    m = torch.randn(g, 3, device=device, dtype=dtype)
    x = m[torch.randint(0, g, (p,), device=device)] + 1e-4 * torch.randn(p, 3, device=device, dtype=dtype)

    s = torch.rand(g, 3, device=device, dtype=dtype) * 0.049 + 0.001
    R = _random_rotations(g, device=device, dtype=dtype)
    e1 = torch.rand(g, 1, device=device, dtype=dtype) * 1.6 + 0.2
    e2 = torch.rand(g, 1, device=device, dtype=dtype) * 1.8 + 0.1
    e1e2 = torch.cat([e1, e2], dim=-1)
    feat = torch.randn(g, c, device=device, dtype=dtype)

    global_out = _run_global_with_grads(x, m, s, R, e1e2, feat)
    train_out = _run_local_cuda_mode_with_grads(
        x,
        m,
        s,
        R,
        e1e2,
        feat,
        num_sigma=num_sigma,
        perf_mode="train",
    )
    infer_out = _run_local_cuda_mode_with_grads(
        x,
        m,
        s,
        R,
        e1e2,
        feat,
        num_sigma=num_sigma,
        perf_mode="infer",
    )

    train_den_rel = _rel_l2(train_out["density"], global_out["density"])
    infer_den_rel = _rel_l2(infer_out["density"], global_out["density"])
    train_infer_den_rel = _rel_l2(infer_out["density"], train_out["density"])

    train_grad_e_rel = _rel_l2(train_out["grads"]["e1e2"], global_out["grads"]["e1e2"])
    infer_grad_e_rel = _rel_l2(infer_out["grads"]["e1e2"], global_out["grads"]["e1e2"])
    train_infer_grad_e_rel = _rel_l2(infer_out["grads"]["e1e2"], train_out["grads"]["e1e2"])

    print(
        f"\n[extreme num_sigma={num_sigma:.1f}] "
        f"train_den_rel={train_den_rel:.6e}, infer_den_rel={infer_den_rel:.6e}, "
        f"train_infer_den_rel={train_infer_den_rel:.6e}, "
        f"train_grad_e_rel={train_grad_e_rel:.6e}, infer_grad_e_rel={infer_grad_e_rel:.6e}, "
        f"train_infer_grad_e_rel={train_infer_grad_e_rel:.6e}"
    )

    for out in (global_out, train_out, infer_out):
        assert torch.isfinite(out["density"]).all()
        assert torch.isfinite(out["feat"]).all()
        for grad in out["grads"].values():
            if grad is not None:
                assert torch.isfinite(grad).all()

    # In hard settings, local-vs-global can be larger for small sigma, but train/infer should stay very close.
    assert train_infer_den_rel < 1e-5
    assert train_infer_grad_e_rel < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not has_cuda_extension(), reason="torch_gmm CUDA extension is not available")
def test_local_agg_sqmm_cuda_fixed_pair_subsqrt_epsilon_matches_global_clamp_semantics():
    torch.manual_seed(2030)
    torch.cuda.manual_seed_all(2030)

    device = torch.device("cuda")
    dtype = torch.float32

    # Choose |r| < sqrt(E) so global_agg_sqmm clamps in the squared domain,
    # while the current CUDA implementation historically used |r|-domain logic.
    x = torch.tensor([[8.5e-6, 0.0, 0.0]], device=device, dtype=dtype)
    m = torch.zeros(1, 3, device=device, dtype=dtype)
    s = torch.tensor([[0.17, 0.23, 0.31]], device=device, dtype=dtype)
    R = torch.eye(3, device=device, dtype=dtype).unsqueeze(0)
    e1e2 = torch.tensor([[2.0, 2.0]], device=device, dtype=dtype)
    feat = torch.randn(1, 8, device=device, dtype=dtype)

    global_out = _run_global_with_grads(x, m, s, R, e1e2, feat)
    train_out = _run_local_cuda_fixed_pairs_with_grads(x, m, s, R, e1e2, feat, perf_mode="train")
    infer_out = _run_local_cuda_fixed_pairs_with_grads(x, m, s, R, e1e2, feat, perf_mode="infer")

    train_den_rel = _rel_l2(train_out["density"], global_out["density"])
    infer_den_rel = _rel_l2(infer_out["density"], global_out["density"])
    train_m_abs = (train_out["grads"]["m"] - global_out["grads"]["m"]).abs().max().item()
    infer_m_abs = (infer_out["grads"]["m"] - global_out["grads"]["m"]).abs().max().item()
    train_s_abs = (train_out["grads"]["s"] - global_out["grads"]["s"]).abs().max().item()
    infer_s_abs = (infer_out["grads"]["s"] - global_out["grads"]["s"]).abs().max().item()

    print(
        f"\n[fixed_pair_subsqrt_epsilon] train_den_rel={train_den_rel:.6e}, infer_den_rel={infer_den_rel:.6e}, "
        f"train_m_abs={train_m_abs:.6e}, infer_m_abs={infer_m_abs:.6e}, "
        f"train_s_abs={train_s_abs:.6e}, infer_s_abs={infer_s_abs:.6e}, "
        f"global_m={global_out['grads']['m'].flatten().tolist()}, "
        f"train_m={train_out['grads']['m'].flatten().tolist()}, "
        f"infer_m={infer_out['grads']['m'].flatten().tolist()}"
    )

    assert train_den_rel < 1e-5
    assert infer_den_rel < 1e-5
    assert train_m_abs < 1e-6
    assert infer_m_abs < 1e-6
    assert train_s_abs < 1e-6
    assert infer_s_abs < 1e-6
