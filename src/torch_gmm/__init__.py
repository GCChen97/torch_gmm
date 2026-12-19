"""torch_gmm CUDA Extension

GPU-accelerated implementations of find_pairs_1D and find_pairs_3D.
"""

import torch

from .gmm import (
    global_agg_gmm,
    global_agg_gmm_mgrad,
    local_agg_gmm,
    local_agg_gmm_cuda,
    local_agg_gmm_cuda_train,
    local_agg_gmm_cuda_infer,
    local_agg_gmm_density,
    local_agg_gmm_feat,
    local_agg_gmm_chunk,
    local_agg_gmm_torch,
    torch_aggregate1D,
)
from .sqmm import (
    global_agg_sqmm,
    local_agg_sqmm,
    local_agg_sqmm_cuda,
    local_agg_sqmm_cuda_train,
    local_agg_sqmm_cuda_infer,
    local_agg_sqmm_naive,
)
from .gof import local_agg_gof

try:
    from . import _C
except ImportError as e:
    print('No CUDA extension of torch-gmm found.')
    print(f"Failed to import torch_gmm._C: {e}")
    _C = None


def has_cuda_extension():
    return _C is not None

def find_pairs_1D(points, means, stds, backend='auto'):
    """Find pairs between points and Gaussian components in 1D.
    
    This is a GPU-accelerated version of torch_gmm.torch_pairing.find_pairs_1D.
    
    Args:
        points (Tensor): Points to match, shape [P]
        means (Tensor): Gaussian means, shape [M]
        stds (Tensor): Gaussian standard deviations, shape [M]
    
    Returns:
        tuple: (idx_pts, idx_k) where:
            - idx_pts: Point indices, shape [K]
            - idx_k: Gaussian indices, shape [K]
    
    Notes:
        - All inputs must be CUDA tensors with dtype float32
        - Pairs are found where |point - mean| <= std
    """
    if backend not in ('auto', 'cuda', 'torch'):
        raise ValueError("backend must be one of: 'auto', 'cuda', 'torch'")

    use_cuda = backend == 'cuda' or (backend == 'auto' and points.is_cuda and means.is_cuda and stds.is_cuda)

    if use_cuda and _C is not None:
        points = points.contiguous()
        means = means.contiguous()
        stds = stds.contiguous()

        if points.dtype != torch.float32:
            points = points.float()
        if means.dtype != torch.float32:
            means = means.float()
        if stds.dtype != torch.float32:
            stds = stds.float()

        return _C.find_pairs_1D(points, means, stds)

    if backend == 'cuda' and _C is None:
        raise RuntimeError(
            "backend='cuda' requested but torch_gmm._C is not available. Build extension first with: pip install -e ."
        )

    from .torch_pairing import find_pairs_1D_torch

    return find_pairs_1D_torch(points, means, stds)

def find_pairs_3D(data, means, Covs, axes_order=(2, 0, 1), num_sigma=3.0, mahal_filter=False, backend='auto', iCovs=None):
    """Find pairs between points and Gaussian components in 3D.
    
    This is a GPU-accelerated version of torch_gmm.torch_pairing.find_pairs_3D with
    an optional Mahalanobis distance filter.
    
    Args:
        data (Tensor): Points to match, shape [P, 3]
        means (Tensor): Gaussian means, shape [M, 3]
        Covs (Tensor): Covariance matrices, shape [M, 3, 3]
        axes_order (tuple): Order of axes for staged filtering, default (2, 0, 1)
        num_sigma (float): Number of standard deviations for AABB filter, default 3.0
        mahal_filter (bool): If True, apply Mahalanobis distance filter as 4th stage, default False
    
    Returns:
        tuple: (idx_pts, idx_k) where:
            - idx_pts: Point indices, shape [K]
            - idx_k: Gaussian indices, shape [K]
    
    Notes:
        - All inputs must be CUDA tensors with dtype float32
        - When mahal_filter=True, pairs are additionally filtered by
          squared Mahalanobis distance <= num_sigma^2
        - The Mahalanobis filter uses analytical 3x3 matrix inversion
    """
    from .torch_pairing import find_pairs_3D as find_pairs_3D_dispatch

    return find_pairs_3D_dispatch(
        data,
        means,
        Covs,
        axes_order=axes_order,
        num_sigma=num_sigma,
        mahal_filter=mahal_filter,
        backend=backend,
        iCovs=iCovs,
    )

__all__ = [
    'find_pairs_1D',
    'find_pairs_3D',
    'has_cuda_extension',
    'global_agg_gmm',
    'global_agg_gmm_mgrad',
    'local_agg_gmm',
    'local_agg_gmm_cuda',
    'local_agg_gmm_cuda_train',
    'local_agg_gmm_cuda_infer',
    'local_agg_gmm_density',
    'local_agg_gmm_feat',
    'local_agg_gmm_torch',
    'local_agg_gmm_chunk',
    'global_agg_sqmm',
    'local_agg_sqmm',
    'local_agg_sqmm_cuda',
    'local_agg_sqmm_cuda_train',
    'local_agg_sqmm_cuda_infer',
    'local_agg_sqmm_naive',
    'local_agg_gof',
    'torch_aggregate1D',
]
