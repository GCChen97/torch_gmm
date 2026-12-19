"""Benchmark local_agg_gmm paths with exported NPZ samples."""

import os
import sys
from statistics import mean

import numpy as np
import pytest
import torch

if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")

_test_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_test_dir)
_src_dir = os.path.join(_project_root, "src")
sys.path.insert(0, _src_dir)

from torch_gmm import (
    has_cuda_extension,
    local_agg_gmm,
    local_agg_gmm_cuda_infer,
    local_agg_gmm_cuda_train,
    local_agg_gmm_torch,
)


_DEFAULT_NPZ_PATH = (
    "/media/gccrcv/Data/Workspace/flm_occ/exp/io_samples/SQ128-input_output_pairs.npz"
)
_AXES_ORDER = [2, 0, 1]


def _disable_dynamo_if_available(fn):
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "disable"):
        return torch._dynamo.disable(fn)
    return fn


_LOCAL_AGG_TORCH = _disable_dynamo_if_available(local_agg_gmm_torch)
_LOCAL_AGG_AUTO = _disable_dynamo_if_available(local_agg_gmm)
_LOCAL_AGG_CUDA_TRAIN = _disable_dynamo_if_available(local_agg_gmm_cuda_train)
_LOCAL_AGG_CUDA_INFER = _disable_dynamo_if_available(local_agg_gmm_cuda_infer)

_PATH_SPECS = [
    ("torch", "local_agg_gmm_torch"),
    ("auto_train", "local_agg_gmm(perf_mode=train)"),
    ("auto_infer", "local_agg_gmm(perf_mode=infer)"),
    ("cuda_train", "local_agg_gmm_cuda_train"),
    ("cuda_infer", "local_agg_gmm_cuda_infer"),
]


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    return float(raw)


def _benchmark_cuda_call(fn, warmup=1, repeats=3):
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


def _benchmark_cuda_call_safe(fn, warmup=1, repeats=3):
    try:
        return _benchmark_cuda_call(fn, warmup=warmup, repeats=repeats), None
    except RuntimeError as exc:
        msg = str(exc).lower()
        if "out of memory" in msg or "cuda error: out of memory" in msg:
            torch.cuda.empty_cache()
            return None, "OOM"
        raise


def _load_npz(npz_path: str):
    try:
        data = np.load(npz_path, allow_pickle=True)
        _ = data["xyz_query"][0]
    except ModuleNotFoundError as exc:
        pytest.skip(
            f"Failed to unpickle object arrays from NPZ: {exc}. "
            "Please run under the torch_gmm conda environment."
        )

    required = ["xyz_query", "kernel_means", "kernel_scales", "kernel_rotations"]
    missing = [k for k in required if k not in data.files]
    if missing:
        pytest.skip(f"NPZ missing required keys: {missing}")

    return data


def _resolve_sample_indices(data):
    num_samples = int(data["kernel_means"].shape[0])
    offset = _env_int("TORCH_GMM_NPZ_SAMPLE_OFFSET", 0)
    max_samples = _env_int("TORCH_GMM_NPZ_MAX_SAMPLES", num_samples)

    if offset >= num_samples:
        pytest.skip(
            f"TORCH_GMM_NPZ_SAMPLE_OFFSET={offset} is out of range for {num_samples} samples"
        )

    end = num_samples if max_samples <= 0 else min(num_samples, offset + max_samples)
    return list(range(offset, end))


def _pick_feat_np(data, sample_idx: int, num_gaussians: int):
    if "kernel_semantics" in data.files:
        return np.asarray(data["kernel_semantics"][sample_idx], dtype=np.float32)
    if "kernel_e1e2" in data.files:
        return np.asarray(data["kernel_e1e2"][sample_idx], dtype=np.float32)
    return np.ones((num_gaussians, 1), dtype=np.float32)


def _load_sample_tensors(data, sample_idx: int, device, dtype):
    x_np = np.asarray(data["xyz_query"][sample_idx], dtype=np.float32)
    m_np = np.asarray(data["kernel_means"][sample_idx], dtype=np.float32)
    s_np = np.asarray(data["kernel_scales"][sample_idx], dtype=np.float32)
    r_np = np.asarray(data["kernel_rotations"][sample_idx], dtype=np.float32)
    feat_np = _pick_feat_np(data, sample_idx, m_np.shape[0])

    x = torch.from_numpy(np.ascontiguousarray(x_np)).to(device=device, dtype=dtype)
    m = torch.from_numpy(np.ascontiguousarray(m_np)).to(device=device, dtype=dtype)
    s = torch.from_numpy(np.ascontiguousarray(s_np)).to(device=device, dtype=dtype)
    r = torch.from_numpy(np.ascontiguousarray(r_np)).to(device=device, dtype=dtype)
    feat = torch.from_numpy(np.ascontiguousarray(feat_np)).to(device=device, dtype=dtype)

    sample_name = (
        str(data["sample_names"][sample_idx])
        if "sample_names" in data.files
        else f"sample_{sample_idx}"
    )
    sample_id = (
        int(data["sample_idxs"][sample_idx]) if "sample_idxs" in data.files else sample_idx
    )

    return sample_name, sample_id, x, m, s, r, feat


def _call_path(path_key, x, m, s, r, feat, num_sigma: float):
    kwargs = dict(
        num_sigma=num_sigma,
        axes_order=_AXES_ORDER,
        ret_idx=False,
        mahal_filter=False,
    )

    if path_key == "torch":
        return _LOCAL_AGG_TORCH(x, m, s, r, feat, **kwargs)
    if path_key == "auto_train":
        return _LOCAL_AGG_AUTO(x, m, s, r, feat, perf_mode="train", **kwargs)
    if path_key == "auto_infer":
        return _LOCAL_AGG_AUTO(x, m, s, r, feat, perf_mode="infer", **kwargs)
    if path_key == "cuda_train":
        return _LOCAL_AGG_CUDA_TRAIN(x, m, s, r, feat, **kwargs)
    if path_key == "cuda_infer":
        return _LOCAL_AGG_CUDA_INFER(x, m, s, r, feat, **kwargs)
    raise ValueError(f"Unknown path: {path_key}")


def _make_forward_runner(path_key, x, m, s, r, feat, num_sigma: float):
    def run():
        return _call_path(path_key, x, m, s, r, feat, num_sigma)

    return run


def _make_forward_backward_runner(path_key, x, m, s, r, feat, num_sigma: float):
    def run():
        m_i = m.clone().detach().requires_grad_(True)
        s_i = s.clone().detach().requires_grad_(True)
        r_i = r.clone().detach().requires_grad_(True)
        feat_i = feat.clone().detach().requires_grad_(True)

        den, feat_wsum = _call_path(path_key, x, m_i, s_i, r_i, feat_i, num_sigma)
        loss = den.mean()
        if feat_wsum is not None:
            loss = loss + 0.1 * feat_wsum.square().mean()
        loss.backward()
        return den, feat_wsum

    return run


def _run_benchmark(label: str, run_backward: bool):
    npz_path = os.getenv("TORCH_GMM_NPZ_PATH", _DEFAULT_NPZ_PATH)
    if not os.path.exists(npz_path):
        pytest.skip(f"NPZ file not found: {npz_path}")

    data = _load_npz(npz_path)
    sample_indices = _resolve_sample_indices(data)
    if not sample_indices:
        pytest.skip("No NPZ samples selected for benchmark")

    num_sigma = _env_float("TORCH_GMM_NPZ_NUM_SIGMA", 6.0)
    if run_backward:
        warmup = _env_int("TORCH_GMM_NPZ_BWD_WARMUP", 1)
        repeats = _env_int("TORCH_GMM_NPZ_BWD_REPEATS", 2)
    else:
        warmup = _env_int("TORCH_GMM_NPZ_FWD_WARMUP", 1)
        repeats = _env_int("TORCH_GMM_NPZ_FWD_REPEATS", 3)

    row_fmt = "{:<32} {:>12} {:>12} {:>8}"
    header = row_fmt.format("Path", "Time(ms)", "PeakMem(MB)", "Status")
    line_len = len(header)

    print("\n" + "=" * line_len)
    print(f"{label}  |  samples={len(sample_indices)}  |  num_sigma={num_sigma}")
    print(f"npz={npz_path}")
    print(f"warmup={warmup}, repeats={repeats}")
    print("=" * line_len)

    aggregate = {path_key: {"time_ms": [], "mem_mb": []} for path_key, _ in _PATH_SPECS}
    total_success = 0
    p_sizes = []
    g_sizes = []
    c_sizes = []

    device = torch.device("cuda")
    dtype = torch.float32

    for sample_idx in sample_indices:
        _, _, x, m, s, r, feat = _load_sample_tensors(
            data, sample_idx, device, dtype
        )
        p_sizes.append(int(x.shape[0]))
        g_sizes.append(int(m.shape[0]))
        c_sizes.append(int(feat.shape[1]))

        for path_key, _ in _PATH_SPECS:
            if run_backward:
                runner = _make_forward_backward_runner(path_key, x, m, s, r, feat, num_sigma)
            else:
                runner = _make_forward_runner(path_key, x, m, s, r, feat, num_sigma)

            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            time_ms, status = _benchmark_cuda_call_safe(
                runner,
                warmup=warmup,
                repeats=repeats,
            )

            mem_mb = None
            if status is None:
                mem_mb = torch.cuda.max_memory_allocated() / 1024**2
                aggregate[path_key]["time_ms"].append(time_ms)
                aggregate[path_key]["mem_mb"].append(mem_mb)
                total_success += 1

        del x, m, s, r, feat
        torch.cuda.empty_cache()

    print("\n" + "=" * line_len)
    print(f"{label} Summary")
    print("=" * line_len)
    print(
        "dataset stats: "
        f"P(mean/min/max)={mean(p_sizes):.1f}/{min(p_sizes)}/{max(p_sizes)}, "
        f"G(mean/min/max)={mean(g_sizes):.1f}/{min(g_sizes)}/{max(g_sizes)}, "
        f"C(mean/min/max)={mean(c_sizes):.1f}/{min(c_sizes)}/{max(c_sizes)}"
    )
    print(header)
    print("-" * line_len)

    for path_key, path_label in _PATH_SPECS:
        times = aggregate[path_key]["time_ms"]
        mems = aggregate[path_key]["mem_mb"]
        if times:
            print(
                row_fmt.format(
                    path_label,
                    f"{mean(times):.2f}",
                    f"{mean(mems):.2f}",
                    f"{len(times)}/{len(sample_indices)}",
                )
            )
        else:
            print(row_fmt.format(path_label, "-", "-", "0"))

    print("=" * line_len)
    assert total_success > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not has_cuda_extension(), reason="torch_gmm CUDA extension is not available")
def test_local_agg_gmm_npz_paths_forward_benchmark():
    _run_benchmark("local_agg_gmm NPZ Forward Benchmark", run_backward=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(not has_cuda_extension(), reason="torch_gmm CUDA extension is not available")
def test_local_agg_gmm_npz_paths_forward_backward_benchmark():
    _run_benchmark("local_agg_gmm NPZ Forward+Backward Benchmark", run_backward=True)
