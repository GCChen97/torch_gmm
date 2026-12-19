"""Tests for torch_gmm extension.

This test suite validates correctness and benchmarks performance of
the CUDA-accelerated pair finding functions.
"""

import sys
import os
import time
import pytest
import torch

if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")

# Add src path for local package imports
test_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(test_dir)
src_dir = os.path.join(project_root, "src")
sys.path.insert(0, src_dir)

# Import CUDA extension
from torch_gmm import find_pairs_1D as find_pairs_1D_cuda
from torch_gmm import find_pairs_3D as find_pairs_3D_cuda

# Import Python reference implementation
from torch_gmm.torch_pairing import find_pairs_1D_torch as find_pairs_1D_ref
from torch_gmm.torch_pairing import find_pairs_3D_torch as find_pairs_3D_ref


def _compare_pairs(pairs_a, pairs_b):
    """Compare two sets of pairs in order-independent manner.
    
    Args:
        pairs_a: Tuple of (idx_pts, idx_k) tensors
        pairs_b: Tuple of (idx_pts, idx_k) tensors
    
    Returns:
        bool: True if pairs match
    """
    idx_pts_a, idx_k_a = pairs_a
    idx_pts_b, idx_k_b = pairs_b
    
    if len(idx_pts_a) != len(idx_pts_b):
        return False
    
    if len(idx_pts_a) == 0:
        return True
    
    # Pack pairs as unique IDs and sort
    pairs_a_packed = idx_pts_a.long() * 10000000 + idx_k_a.long()
    pairs_b_packed = idx_pts_b.long() * 10000000 + idx_k_b.long()
    
    pairs_a_sorted = torch.sort(pairs_a_packed)[0]
    pairs_b_sorted = torch.sort(pairs_b_packed)[0]
    
    return torch.equal(pairs_a_sorted, pairs_b_sorted)


def _random_spd_matrix(M, device):
    """Generate random symmetric positive definite matrices.
    
    Args:
        M (int): Number of matrices
        device: Torch device
    
    Returns:
        Tensor: SPD matrices of shape [M, 3, 3]
    """
    # Generate random matrices via QR decomposition
    A = torch.randn(M, 3, 3, device=device)
    Q, R = torch.linalg.qr(A)
    
    # Make diagonal positive
    D = torch.abs(torch.diagonal(R, dim1=1, dim2=2)) + 0.1
    
    # Construct SPD: A^T A = (QR)^T (QR) = R^T Q^T Q R = R^T R
    # Use Q D Q^T instead for better conditioning
    Covs = torch.zeros(M, 3, 3, device=device)
    for i in range(M):
        D_mat = torch.diag(D[i])
        Covs[i] = Q[i] @ D_mat @ D_mat @ Q[i].T
    
    return Covs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestFindPairs1DCorrectness:
    """Correctness tests for find_pairs_1D."""
    
    def test_random(self):
        """Test with random data of various sizes."""
        device = torch.device('cuda')
        test_cases = [
            (100, 50),
            (1000, 500),
            (5000, 2000),
        ]
        
        for P, M in test_cases:
            points = torch.randn(P, device=device)
            means = torch.randn(M, device=device)
            stds = torch.rand(M, device=device) * 2 + 0.1
            
            # Get reference result
            ref_result = find_pairs_1D_ref(points, means, stds)
            
            # Get CUDA result
            cuda_result = find_pairs_1D_cuda(points, means, stds)
            
            # Compare
            assert _compare_pairs(cuda_result, ref_result), \
                f"Mismatch for P={P}, M={M}: CUDA found {len(cuda_result[0])} pairs, ref found {len(ref_result[0])}"
    
    def test_empty(self):
        """Test case where points are far from means."""
        device = torch.device('cuda')
        
        points = torch.randn(100, device=device)
        means = torch.randn(50, device=device) + 100  # Far away
        stds = torch.ones(50, device=device) * 0.1
        
        ref_result = find_pairs_1D_ref(points, means, stds)
        cuda_result = find_pairs_1D_cuda(points, means, stds)
        
        assert len(ref_result[0]) == 0, "Reference should return 0 pairs"
        assert len(cuda_result[0]) == 0, "CUDA should return 0 pairs"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestFindPairs3DCorrectness:
    """Correctness tests for find_pairs_3D."""
    
    def test_no_mahal(self):
        """Test 3D pair finding without Mahalanobis filter."""
        device = torch.device('cuda')
        test_cases = [
            (200, 100, 3.0),
            (1000, 500, 6.0),
            (5000, 2000, 3.0),
        ]
        
        for P, M, num_sigma in test_cases:
            data = torch.randn(P, 3, device=device)
            means = torch.randn(M, 3, device=device)
            Covs = _random_spd_matrix(M, device)
            
            # Get reference result
            ref_result = find_pairs_3D_ref(data, means, Covs, axes_order=[2, 0, 1], num_sigma=num_sigma)
            
            # Get CUDA result (no Mahalanobis filter)
            cuda_result = find_pairs_3D_cuda(data, means, Covs, axes_order=(2, 0, 1), num_sigma=num_sigma, mahal_filter=False)
            
            # Compare
            assert _compare_pairs(cuda_result, ref_result), \
                f"Mismatch for P={P}, M={M}, num_sigma={num_sigma}: CUDA found {len(cuda_result[0])} pairs, ref found {len(ref_result[0])}"
    
    def test_mahal_is_subset(self):
        """Test that Mahalanobis filtering produces subset of AABB results."""
        device = torch.device('cuda')
        
        P, M = 1000, 500
        data = torch.randn(P, 3, device=device)
        means = torch.randn(M, 3, device=device)
        Covs = _random_spd_matrix(M, device)
        
        # Get AABB-only result
        aabb_result = find_pairs_3D_cuda(data, means, Covs, axes_order=(2, 0, 1), num_sigma=3.0, mahal_filter=False)
        
        # Get Mahalanobis-filtered result
        mahal_result = find_pairs_3D_cuda(data, means, Covs, axes_order=(2, 0, 1), num_sigma=3.0, mahal_filter=True)
        
        # Mahalanobis result should be subset
        assert len(mahal_result[0]) <= len(aabb_result[0]), \
            "Mahalanobis result should be subset of AABB result"
        
        # Convert to sets and check subset relationship
        aabb_set = set(zip(aabb_result[0].cpu().numpy(), aabb_result[1].cpu().numpy()))
        mahal_set = set(zip(mahal_result[0].cpu().numpy(), mahal_result[1].cpu().numpy()))
        
        assert mahal_set.issubset(aabb_set), "Mahalanobis pairs should be subset of AABB pairs"
    
    def test_mahal_correctness(self):
        """Test Mahalanobis filter against explicit Python computation."""
        device = torch.device('cuda')
        
        P, M = 500, 200
        num_sigma = 3.0
        
        data = torch.randn(P, 3, device=device)
        means = torch.randn(M, 3, device=device)
        Covs = _random_spd_matrix(M, device)
        
        # Get AABB-filtered pairs
        aabb_result = find_pairs_3D_cuda(data, means, Covs, axes_order=(2, 0, 1), num_sigma=num_sigma, mahal_filter=False)
        idx_pts_aabb, idx_k_aabb = aabb_result
        
        # Manually compute Mahalanobis distances for AABB pairs
        if len(idx_pts_aabb) > 0:
            diffs = data[idx_pts_aabb] - means[idx_k_aabb]  # [K, 3]
            Covs_inv = torch.linalg.inv(Covs[idx_k_aabb])  # [K, 3, 3]
            
            # Compute d^T Σ^-1 d for each pair
            mahal_sq = torch.einsum('ki,kij,kj->k', diffs, Covs_inv, diffs)
            
            # Filter by threshold
            mask = mahal_sq <= num_sigma ** 2
            idx_pts_expected = idx_pts_aabb[mask]
            idx_k_expected = idx_k_aabb[mask]
        else:
            idx_pts_expected = idx_pts_aabb
            idx_k_expected = idx_k_aabb
        
        # Get CUDA Mahalanobis result
        mahal_result = find_pairs_3D_cuda(data, means, Covs, axes_order=(2, 0, 1), num_sigma=num_sigma, mahal_filter=True)
        
        # Compare
        assert _compare_pairs(mahal_result, (idx_pts_expected, idx_k_expected)), \
            "Mahalanobis filter results don't match explicit computation"
    
    def test_axes_order(self):
        """Test different axes_order configurations."""
        device = torch.device('cuda')
        
        P, M = 500, 200
        data = torch.randn(P, 3, device=device)
        means = torch.randn(M, 3, device=device)
        Covs = _random_spd_matrix(M, device)
        
        axes_orders = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
        
        for axes_order in axes_orders:
            ref_result = find_pairs_3D_ref(data, means, Covs, axes_order=list(axes_order), num_sigma=3.0)
            cuda_result = find_pairs_3D_cuda(data, means, Covs, axes_order=axes_order, num_sigma=3.0, mahal_filter=False)
            
            assert _compare_pairs(cuda_result, ref_result), \
                f"Mismatch for axes_order={axes_order}"
    
    def test_empty(self):
        """Test case where points are far from means."""
        device = torch.device('cuda')
        
        data = torch.randn(100, 3, device=device)
        means = torch.randn(50, 3, device=device) + 100  # Far away
        Covs = _random_spd_matrix(50, device)
        
        ref_result = find_pairs_3D_ref(data, means, Covs, axes_order=[2, 0, 1], num_sigma=3.0)
        cuda_result = find_pairs_3D_cuda(data, means, Covs, axes_order=(2, 0, 1), num_sigma=3.0, mahal_filter=False)
        
        assert len(ref_result[0]) == 0, "Reference should return 0 pairs"
        assert len(cuda_result[0]) == 0, "CUDA should return 0 pairs"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestBenchmark:
    """Benchmark tests for performance measurement."""

    def _maybe_compile_function(self, fn):
        if not hasattr(torch, "compile"):
            return fn, False
        try:
            compiled_fn = torch.compile(fn)
            return compiled_fn, True
        except Exception:
            return fn, False
    
    def _benchmark_function(self, fn, warmup=3, repeats=10, warmup_fn=None):
        """Benchmark a function using CUDA events.
        
        Args:
            fn: Function to benchmark (no arguments)
            warmup: Number of warmup runs
            repeats: Number of measurement runs
        
        Returns:
            float: Average time in milliseconds
        """
        # Warmup
        if warmup_fn is None:
            warmup_fn = fn
        for _ in range(warmup):
            warmup_fn()
        
        torch.cuda.synchronize()
        
        # Measure
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        
        start.record()
        for _ in range(repeats):
            fn()
        end.record()
        
        torch.cuda.synchronize()
        
        return start.elapsed_time(end) / repeats

    def _benchmark_function_indexed(self, fn_by_idx, warmup=3, repeats=10, warmup_fn_by_idx=None):
        """Benchmark with different input per repeat using index callbacks."""
        if warmup_fn_by_idx is None:
            warmup_fn_by_idx = fn_by_idx

        for i in range(warmup):
            warmup_fn_by_idx(i)

        torch.cuda.synchronize()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()
        for i in range(repeats):
            fn_by_idx(i)
        end.record()

        torch.cuda.synchronize()

        return start.elapsed_time(end) / repeats
    
    def test_find_pairs_1D_bench(self):
        """Benchmark find_pairs_1D."""
        device = torch.device('cuda')
        warmup_runs = 3
        repeats = 10

        row_fmt = "{:<13} {:>8} {:>8} {:>8} {:>7} {:>7} {:>8} {:>8} {:>8} {:>7} {:>7}"
        header = row_fmt.format(
            "Scale", "Ref(ms)", "Cmp", "CUDA", "SpdUp",
            "CmpUp", "Ref(MB)", "Cmp", "CUDA", "Ref/C", "Cmp/C"
        )
        line_len = len(header)
        
        print("\n" + "="*line_len)
        print("find_pairs_1D Benchmark")
        print("="*line_len)
        print(header)
        print("-"*line_len)
        
        test_cases = [
            ("P=1K, M=500", 1000, 500),
            ("P=10K, M=500", 10000, 500),
            ("P=100K, M=500", 100000, 500),
            ("P=10K, M=5K", 10000, 5000),
            ("P=100K, M=5K", 100000, 5000),
        ]

        ref_compiled_base, _ = self._maybe_compile_function(find_pairs_1D_ref)

        warmup_points = torch.randn(1000, device=device)
        warmup_means = torch.randn(500, device=device)
        warmup_stds = torch.rand(500, device=device) * 2 + 0.1

        find_pairs_1D_ref(warmup_points, warmup_means, warmup_stds)
        ref_compiled_base(warmup_points, warmup_means, warmup_stds)
        find_pairs_1D_cuda(warmup_points, warmup_means, warmup_stds)
        torch.cuda.synchronize()
        
        for name, P, M in test_cases:
            points_list = [torch.randn(P, device=device) for _ in range(repeats)]
            means_list = [torch.randn(M, device=device) for _ in range(repeats)]
            stds_list = [torch.rand(M, device=device) * 2 + 0.1 for _ in range(repeats)]

            warmup_points_list = [torch.randn(P, device=device) for _ in range(warmup_runs)]
            warmup_means_list = [torch.randn(M, device=device) for _ in range(warmup_runs)]
            warmup_stds_list = [torch.rand(M, device=device) * 2 + 0.1 for _ in range(warmup_runs)]

            ref_fn_idx = lambda i: find_pairs_1D_ref(points_list[i], means_list[i], stds_list[i])
            ref_compiled_fn_idx = lambda i: ref_compiled_base(points_list[i], means_list[i], stds_list[i])
            cuda_fn_idx = lambda i: find_pairs_1D_cuda(points_list[i], means_list[i], stds_list[i])

            ref_warmup_fn_idx = lambda i: find_pairs_1D_ref(
                warmup_points_list[i % warmup_runs],
                warmup_means_list[i % warmup_runs],
                warmup_stds_list[i % warmup_runs],
            )
            ref_compiled_warmup_fn_idx = lambda i: ref_compiled_base(
                warmup_points_list[i % warmup_runs],
                warmup_means_list[i % warmup_runs],
                warmup_stds_list[i % warmup_runs],
            )
            cuda_warmup_fn_idx = lambda i: find_pairs_1D_cuda(
                warmup_points_list[i % warmup_runs],
                warmup_means_list[i % warmup_runs],
                warmup_stds_list[i % warmup_runs],
            )
            
            # Benchmark reference
            torch.cuda.reset_peak_memory_stats()
            ref_time = self._benchmark_function_indexed(
                ref_fn_idx,
                warmup=warmup_runs,
                repeats=repeats,
                warmup_fn_by_idx=ref_warmup_fn_idx,
            )
            ref_mem = torch.cuda.max_memory_allocated() / 1024**2

            # Benchmark compiled reference (warmup is handled in _benchmark_function)
            torch.cuda.reset_peak_memory_stats()
            ref_compiled_time = self._benchmark_function_indexed(
                ref_compiled_fn_idx,
                warmup=warmup_runs,
                repeats=repeats,
                warmup_fn_by_idx=ref_compiled_warmup_fn_idx,
            )
            ref_compiled_mem = torch.cuda.max_memory_allocated() / 1024**2
            
            # Benchmark CUDA
            torch.cuda.reset_peak_memory_stats()
            cuda_time = self._benchmark_function_indexed(
                cuda_fn_idx,
                warmup=warmup_runs,
                repeats=repeats,
                warmup_fn_by_idx=cuda_warmup_fn_idx,
            )
            cuda_mem = torch.cuda.max_memory_allocated() / 1024**2
            
            cmp_speedup = ref_compiled_time / cuda_time if cuda_time > 0 else 0
            speedup = ref_time / cuda_time if cuda_time > 0 else 0
            mem_reduction_ref = ref_mem / cuda_mem if cuda_mem > 0 else 0
            mem_reduction_ref_compiled = ref_compiled_mem / cuda_mem if cuda_mem > 0 else 0
            
            print(row_fmt.format(
                name,
                f"{ref_time:.2f}",
                f"{ref_compiled_time:.2f}",
                f"{cuda_time:.2f}",
                f"{speedup:.2f}x",
                f"{cmp_speedup:.2f}x",
                f"{ref_mem:.2f}",
                f"{ref_compiled_mem:.2f}",
                f"{cuda_mem:.2f}",
                f"{mem_reduction_ref:.2f}x",
                f"{mem_reduction_ref_compiled:.2f}x",
            ))
        
        print("="*line_len)
    
    def test_find_pairs_3D_bench(self):
        """Benchmark find_pairs_3D without Mahalanobis filter."""
        device = torch.device('cuda')
        warmup_runs = 3
        repeats = 10

        row_fmt = "{:<13} {:>8} {:>8} {:>8} {:>7} {:>7} {:>8} {:>8} {:>8} {:>7} {:>7}"
        header = row_fmt.format(
            "Scale", "Ref(ms)", "Cmp", "CUDA", "SpdUp",
            "CmpUp", "Ref(MB)", "Cmp", "CUDA", "Ref/C", "Cmp/C"
        )
        line_len = len(header)
        
        print("\n" + "="*line_len)
        print("find_pairs_3D Benchmark (AABB only)")
        print("="*line_len)
        print(header)
        print("-"*line_len)
        
        test_cases = [
            ("P=1K, M=500", 1000, 500),
            ("P=10K, M=500", 10000, 500),
            ("P=100K, M=500", 100000, 500),
            ("P=10K, M=5K", 10000, 5000),
            ("P=100K, M=5K", 100000, 5000),
        ]

        def ref3d_call(data_in, means_in, covs_in):
            return find_pairs_3D_ref(data_in, means_in, covs_in, axes_order=[2, 0, 1], num_sigma=3.0)

        ref_compiled_base, _ = self._maybe_compile_function(ref3d_call)

        warmup_data = torch.randn(1000, 3, device=device)
        warmup_means = torch.randn(500, 3, device=device)
        warmup_covs = _random_spd_matrix(500, device)

        ref3d_call(warmup_data, warmup_means, warmup_covs)
        ref_compiled_base(warmup_data, warmup_means, warmup_covs)
        find_pairs_3D_cuda(warmup_data, warmup_means, warmup_covs, axes_order=(2, 0, 1), num_sigma=3.0, mahal_filter=False)
        torch.cuda.synchronize()
        
        for name, P, M in test_cases:
            data_list = [torch.randn(P, 3, device=device) for _ in range(repeats)]
            means_list = [torch.randn(M, 3, device=device) for _ in range(repeats)]
            covs_list = [_random_spd_matrix(M, device) for _ in range(repeats)]

            warmup_data_list = [torch.randn(P, 3, device=device) for _ in range(warmup_runs)]
            warmup_means_list = [torch.randn(M, 3, device=device) for _ in range(warmup_runs)]
            warmup_covs_list = [_random_spd_matrix(M, device) for _ in range(warmup_runs)]

            ref_fn_idx = lambda i: ref3d_call(data_list[i], means_list[i], covs_list[i])
            ref_compiled_fn_idx = lambda i: ref_compiled_base(data_list[i], means_list[i], covs_list[i])
            cuda_fn_idx = lambda i: find_pairs_3D_cuda(
                data_list[i], means_list[i], covs_list[i], axes_order=(2, 0, 1), num_sigma=3.0, mahal_filter=False
            )

            ref_warmup_fn_idx = lambda i: ref3d_call(
                warmup_data_list[i % warmup_runs],
                warmup_means_list[i % warmup_runs],
                warmup_covs_list[i % warmup_runs],
            )
            ref_compiled_warmup_fn_idx = lambda i: ref_compiled_base(
                warmup_data_list[i % warmup_runs],
                warmup_means_list[i % warmup_runs],
                warmup_covs_list[i % warmup_runs],
            )
            cuda_warmup_fn_idx = lambda i: find_pairs_3D_cuda(
                warmup_data_list[i % warmup_runs],
                warmup_means_list[i % warmup_runs],
                warmup_covs_list[i % warmup_runs],
                axes_order=(2, 0, 1),
                num_sigma=3.0,
                mahal_filter=False,
            )
            
            # Benchmark reference
            torch.cuda.reset_peak_memory_stats()
            ref_time = self._benchmark_function_indexed(
                ref_fn_idx,
                warmup=warmup_runs,
                repeats=repeats,
                warmup_fn_by_idx=ref_warmup_fn_idx,
            )
            ref_mem = torch.cuda.max_memory_allocated() / 1024**2

            # Benchmark compiled reference (warmup is handled in _benchmark_function)
            torch.cuda.reset_peak_memory_stats()
            ref_compiled_time = self._benchmark_function_indexed(
                ref_compiled_fn_idx,
                warmup=warmup_runs,
                repeats=repeats,
                warmup_fn_by_idx=ref_compiled_warmup_fn_idx,
            )
            ref_compiled_mem = torch.cuda.max_memory_allocated() / 1024**2
            
            # Benchmark CUDA
            torch.cuda.reset_peak_memory_stats()
            cuda_time = self._benchmark_function_indexed(
                cuda_fn_idx,
                warmup=warmup_runs,
                repeats=repeats,
                warmup_fn_by_idx=cuda_warmup_fn_idx,
            )
            cuda_mem = torch.cuda.max_memory_allocated() / 1024**2
            
            cmp_speedup = ref_compiled_time / cuda_time if cuda_time > 0 else 0
            speedup = ref_time / cuda_time if cuda_time > 0 else 0
            mem_reduction_ref = ref_mem / cuda_mem if cuda_mem > 0 else 0
            mem_reduction_ref_compiled = ref_compiled_mem / cuda_mem if cuda_mem > 0 else 0
            
            print(row_fmt.format(
                name,
                f"{ref_time:.2f}",
                f"{ref_compiled_time:.2f}",
                f"{cuda_time:.2f}",
                f"{speedup:.2f}x",
                f"{cmp_speedup:.2f}x",
                f"{ref_mem:.2f}",
                f"{ref_compiled_mem:.2f}",
                f"{cuda_mem:.2f}",
                f"{mem_reduction_ref:.2f}x",
                f"{mem_reduction_ref_compiled:.2f}x",
            ))
        
        print("="*line_len)
    
    def test_find_pairs_3D_mahal_bench(self):
        """Benchmark Mahalanobis filter overhead."""
        device = torch.device('cuda')

        header = f"{'Scale':<15} {'AABB (ms)':<12} {'Mahal (ms)':<12} {'Overhead':<12} {'AABB Pairs':<12} {'Mahal Pairs':<12} {'Ratio':<10}"
        line_len = len(header)
        
        print("\n" + "="*line_len)
        print("find_pairs_3D Mahalanobis Filter Benchmark")
        print("="*line_len)
        print(header)
        print("-"*line_len)
        
        test_cases = [
            ("P=1K, M=500", 1000, 500),
            ("P=10K, M=500", 10000, 500),
            ("P=100K, M=500", 100000, 500),
            ("P=10K, M=5K", 10000, 5000),
            ("P=100K, M=5K", 100000, 5000),
        ]
        
        for name, P, M in test_cases:
            data = torch.randn(P, 3, device=device)
            means = torch.randn(M, 3, device=device)
            Covs = _random_spd_matrix(M, device)

            data_w = torch.randn(P, 3, device=device)
            means_w = torch.randn(M, 3, device=device)
            Covs_w = _random_spd_matrix(M, device)

            aabb_fn = lambda: find_pairs_3D_cuda(data, means, Covs, axes_order=(2, 0, 1), num_sigma=3.0, mahal_filter=False)
            aabb_warmup_fn = lambda: find_pairs_3D_cuda(data_w, means_w, Covs_w, axes_order=(2, 0, 1), num_sigma=3.0, mahal_filter=False)
            mahal_fn = lambda: find_pairs_3D_cuda(data, means, Covs, axes_order=(2, 0, 1), num_sigma=3.0, mahal_filter=True)
            mahal_warmup_fn = lambda: find_pairs_3D_cuda(data_w, means_w, Covs_w, axes_order=(2, 0, 1), num_sigma=3.0, mahal_filter=True)
            
            # Benchmark AABB only
            aabb_time = self._benchmark_function(aabb_fn, warmup_fn=aabb_warmup_fn)
            
            # Benchmark with Mahalanobis
            mahal_time = self._benchmark_function(mahal_fn, warmup_fn=mahal_warmup_fn)
            
            # Get pair counts
            aabb_result = find_pairs_3D_cuda(data, means, Covs, axes_order=(2, 0, 1), num_sigma=3.0, mahal_filter=False)
            mahal_result = find_pairs_3D_cuda(data, means, Covs, axes_order=(2, 0, 1), num_sigma=3.0, mahal_filter=True)
            
            aabb_pairs = len(aabb_result[0])
            mahal_pairs = len(mahal_result[0])
            overhead = mahal_time / aabb_time if aabb_time > 0 else 0
            pair_ratio = mahal_pairs / aabb_pairs if aabb_pairs > 0 else 0
            
            print(f"{name:<15} {aabb_time:>10.2f}  {mahal_time:>10.2f}  {overhead:>10.2f}x  {aabb_pairs:>10}  {mahal_pairs:>10}  {pair_ratio:>8.2f}")
        
        print("="*line_len)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
