import torch
import torch.nn.functional as F

try:
    from . import _C
except ImportError:
    _C = None



def rotation_from_quaternion(quaternions):
    """
    Args:
        quaternions: 形状为 [..., 4] 的单位四元数张量 (w, x, y, z)
        
    Returns:
        torch.Tensor: 形状为 [..., 3, 3] 的旋转矩阵
    """
    quaternions = F.normalize(quaternions, dim=-1)
    w, x, y, z = quaternions.unbind(-1)

    r00 = 1 - 2 * (y * y + z * z)
    r01 = 2 * (x * y - w * z)
    r02 = 2 * (x * z + w * y)
 
    r10 = 2 * (x * y + w * z)
    r11 = 1 - 2 * (x * x + z * z)
    r12 = 2 * (y * z - w * x)

    r20 = 2 * (x * z - w * y)
    r21 = 2 * (y * z + w * x)
    r22 = 1 - 2 * (x * x + y * y)

    rotation_matrices = torch.stack([
        torch.stack([r00, r01, r02], dim=-1),
        torch.stack([r10, r11, r12], dim=-1),
        torch.stack([r20, r21, r22], dim=-1)
    ], dim=-2)
    
    return rotation_matrices


def project_cov_1D(data, means, covs, rand_rot=False):
    """

    Notes:
        L: number of projections
        M: number of mixture components
        P: number of data points
    Args:
        data  (Tensor): [..., P, 3]
        means (Tensor): [..., M, 3]
        covs  (Tensor): [..., M, 3, 3]
    Returns:
        data1D  (Tensor): [..., L, P]
        means1D (Tensor): [..., L, M]
        stds1D  (Tensor): [..., L, M]
    """
    batch_shape = data.shape[:-2] # [batch_shape, P, 3]
    
    projs = torch.eye(3).to(data).T    # [3, L]
    projs = projs.expand(*batch_shape, *[-1]*2)         # [..., 3, L]
    if isinstance(rand_rot, bool):
        if rand_rot:
            tmp = torch.rand(*batch_shape, 4).to(data)
            quaternions = F.normalize(tmp, dim=-1)             # [..., 4]
            rotations = rotation_from_quaternion(quaternions)  # [..., 3, 3]
            projs = rotations @ projs                          # [..., 3, L]
    elif isinstance(rand_rot, torch.Tensor):
        projs = rand_rot.expand(*batch_shape, *[-1]*2) @ projs # [..., 3, L]
    
    data1D = data @ projs # [..., P, L]
    means1D = means @ projs # [..., M, L]
    
    covs = covs.unsqueeze(-3)                               # [..., M, 1, 3, 3]
    projs_T = projs.transpose(-2, -1)[..., None, :,:, None] # [..., 1, L, 3, 1]
    projs = projs_T.transpose(-2, -1)                       # [..., 1, L, 1, 3]
    stds1D = (projs @ covs @ projs_T)[..., 0,0]**0.5        # [..., M, L]
    
    return data1D, means1D, stds1D


def find_pairs_1D_torch(points, means, stds):
    """
    For Q and T, float is ok and unsorted is ok.
    length of q_idx is prop. to number of queries or targets.
    Args:
        points (Tensor): points, [P, 3]
        means (Tensor) : means,  [N, 3]
        stds (Tensor)  : stds,   [N, 3]

    Returns:
        q_idx (Tensor): indices of query,  [K, ]. Map query  to pair.
        t_idx (Tensor): indices of target, [K, ]. Map target to pair.
    """
    device = means.device
    
    target_sorted, indices = torch.sort(points)
    indices = indices.to(torch.int32)
    
    left = means - stds
    right = means + stds

    start_idx = torch.searchsorted(target_sorted, left, side='left', out_int32=True)
    end_idx = torch.searchsorted(target_sorted, right, side='right', out_int32=True)
    counts = end_idx - start_idx
    
    if counts.sum() == 0:
        return torch.empty([0,], dtype=torch.int, device=device), torch.empty([0,], dtype=torch.int, device=device)
    
    idx_k = torch.repeat_interleave(torch.arange(means.shape[0], device=device, dtype=torch.int32), counts)

    _t_idx = torch.repeat_interleave(start_idx, counts)
    offset_outer = torch.empty_like(counts)
    offset_outer[0] = 0
    offset_outer[1:] = counts[:-1].cumsum(dim=0)
    offset_inner = torch.arange(_t_idx.shape[0], device=device) - offset_outer[idx_k]
    t_idx_sorted = _t_idx + offset_inner
    
    idx_pts = indices[t_idx_sorted]

    return idx_pts, idx_k


def find_pairs_1D_cuda(points, means, stds):
    if _C is None:
        raise RuntimeError(
            "torch_gmm._C is not available. Build extension first with: pip install -e ."
        )
    if not points.is_cuda:
        raise ValueError("points must be a CUDA tensor")
    if not means.is_cuda:
        raise ValueError("means must be a CUDA tensor")
    if not stds.is_cuda:
        raise ValueError("stds must be a CUDA tensor")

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


def find_pairs_1D(points, means, stds, backend='auto'):
    if backend not in ('auto', 'cuda', 'torch'):
        raise ValueError("backend must be one of: 'auto', 'cuda', 'torch'")

    prefer_cuda = backend == 'cuda' or (
        backend == 'auto' and points.is_cuda and means.is_cuda and stds.is_cuda
    )

    if prefer_cuda:
        if _C is not None:
            try:
                return find_pairs_1D_cuda(points, means, stds)
            except RuntimeError:
                if backend == 'cuda':
                    raise
        elif backend == 'cuda':
            raise RuntimeError(
                "backend='cuda' requested but torch_gmm._C is not available. Build extension first with: pip install -e ."
            )

    return find_pairs_1D_torch(points, means, stds)


def find_pairs_3D_torch(data, means, Covs, axes_order=(2, 0, 1), num_sigma=3, mahal_filter=False, iCovs=None):
    """
    Args:
        data (Tensor): points, [P, 3]
        means (Tensor): means, [M, 3]
        Covs (Tensor): covariances, [M, 3, 3]
        axes_order (list): order of axes to process, default [0,1,2]
    
    Returns:
        q_idx (Tensor): indices of query,  [K, ]. Map  query to pair.
        t_idx (Tensor): indices of target, [K, ]. Map target to pair.
        
    Notes:
        data1D  (Tensor): [P, 3]
        means1D (Tensor): [M, 3]
        stds1D  (Tensor): [M, 3]
    
    """
    data1D, means1D, stds1D = project_cov_1D(data, means, Covs)
    
    # Stage 1
    axes_order = axes_order
    mdim = axes_order[0]
    idx_pts, idx_k = find_pairs_1D_torch(data1D[:, mdim], means1D[:, mdim], stds1D[:, mdim]*num_sigma)
    mask = torch.ones_like(idx_k, dtype=torch.bool)
    # print(mask.shape)

    # Stage 2 and 3
    mdim = axes_order[1]
    diff = torch.abs(means1D[idx_k, mdim] - data1D[idx_pts, mdim])
    mask &= (diff <= stds1D[idx_k, mdim]*num_sigma)
    # print(mask.sum())

    mdim = axes_order[2]
    diff = torch.abs(means1D[idx_k, mdim][mask] - data1D[idx_pts, mdim][mask])
    mask[mask.clone()] &= (diff <= stds1D[idx_k, mdim][mask]*num_sigma)

    idx_k = idx_k[mask]
    idx_pts = idx_pts[mask]
    # print(q_idx, means[q_idx])
    # print(t_idx, data[t_idx])
    # print(q_idx.shape)

    if mahal_filter and idx_pts.numel() > 0:
        diffs = data[idx_pts] - means[idx_k]
        if iCovs is None:
            covs_inv = torch.linalg.inv(Covs[idx_k])
        else:
            covs_inv = iCovs[idx_k]
        mahal_sq = torch.einsum('ki,kij,kj->k', diffs, covs_inv, diffs)
        mask_mahal = mahal_sq <= float(num_sigma) ** 2
        idx_pts = idx_pts[mask_mahal]
        idx_k = idx_k[mask_mahal]

    return idx_pts, idx_k


def find_pairs_3D_cuda(data, means, Covs, axes_order=(2, 0, 1), num_sigma=3.0, mahal_filter=False, iCovs=None):
    if _C is None:
        raise RuntimeError(
            "torch_gmm._C is not available. Build extension first with: pip install -e ."
        )
    if not data.is_cuda:
        raise ValueError("data must be a CUDA tensor")
    if not means.is_cuda:
        raise ValueError("means must be a CUDA tensor")
    if mahal_filter and (not Covs.is_cuda):
        raise ValueError("Covs must be a CUDA tensor when mahal_filter=True")
    if mahal_filter and iCovs is not None and (not iCovs.is_cuda):
        raise ValueError("iCovs must be a CUDA tensor when mahal_filter=True")

    data = data.contiguous()
    means = means.contiguous()
    if mahal_filter:
        Covs = Covs.contiguous()
        if iCovs is not None:
            iCovs = iCovs.contiguous()

    if data.dtype != torch.float32:
        data = data.float()
    if means.dtype != torch.float32:
        means = means.float()
    if mahal_filter and Covs.dtype != torch.float32:
        Covs = Covs.float()
    if mahal_filter and iCovs is not None and iCovs.dtype != torch.float32:
        iCovs = iCovs.float()

    stds1D = torch.sqrt(torch.diagonal(Covs, dim1=1, dim2=2))
    dim0, dim1, dim2 = (int(axes_order[0]), int(axes_order[1]), int(axes_order[2]))

    data1D = data[:, dim0]
    stds1D_flat = stds1D.reshape(-1)
    means1D_flat = means.reshape(-1)

    icovs_arg = torch.empty(0, device=data.device, dtype=data.dtype)
    if mahal_filter:
        if iCovs is None:
            iCovs = torch.linalg.inv(Covs)
        icovs_arg = iCovs

    return _C.find_pairs_3D(
        data1D,
        means1D_flat,
        stds1D_flat,
        data,
        means,
        icovs_arg,
        dim0,
        dim1,
        dim2,
        float(num_sigma),
        bool(mahal_filter),
    )


def find_pairs_3D(data, means, Covs, axes_order=(2, 0, 1), num_sigma=3, mahal_filter=False, backend='auto', iCovs=None):
    if backend not in ('auto', 'cuda', 'torch'):
        raise ValueError("backend must be one of: 'auto', 'cuda', 'torch'")

    prefer_cuda = backend == 'cuda' or (
        backend == 'auto' and data.is_cuda and means.is_cuda and Covs.is_cuda
    )

    if prefer_cuda:
        if _C is not None:
            try:
                return find_pairs_3D_cuda(
                    data,
                    means,
                    Covs,
                    axes_order=axes_order,
                    num_sigma=num_sigma,
                    mahal_filter=mahal_filter,
                    iCovs=iCovs,
                )
            except RuntimeError:
                if backend == 'cuda':
                    raise
        elif backend == 'cuda':
            raise RuntimeError(
                "backend='cuda' requested but torch_gmm._C is not available. Build extension first with: pip install -e ."
            )

    return find_pairs_3D_torch(
        data,
        means,
        Covs,
        axes_order=axes_order,
        num_sigma=num_sigma,
        mahal_filter=mahal_filter,
        iCovs=iCovs,
    )
