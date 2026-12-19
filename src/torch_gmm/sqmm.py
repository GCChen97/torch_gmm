import torch
from torch import Tensor
import torch.nn.functional as F


from .torch_pairing import find_pairs_3D, _C
from .gmm import (
    Cov_from_SR,
    Information_from_SR,
    torch_aggregate1D,
    E,
    _disable_dynamo_if_available,
    _reorder_local_pairs,
    _resolve_local_agg_cuda_strategy,
)



def safe_pow(base, exponent):
    """
    # float32
    exp [-inf, 88]
    log [1e-45, 1e38] -> [-103.2789, 87.4982]
    """
    input = torch.log(base.clamp(E)) * exponent
    result = torch.exp(input.clamp(max=84))
    return result


@torch.compile
def global_agg_sqmm(x, m, s, R, e1e2, sem):
    """
    x: [..., P, 3]
    m: [..., G, 3]
    s: [..., G, 3]
    R: [..., G, 3, 3], local to camera frame
    e1e2: [..., G, 2]
    """
    d = (x.unsqueeze(-2) - m.unsqueeze(-3))                   # [B, P, G, 3]
    x_sq = torch.einsum('bgij, bpgi->bpgj', R, d)             # [B, P, G, 3], turn d to kernel frame
    s = s.unsqueeze(-3)                                       # [B, 1, G, 3]
    e1e2 = e1e2.unsqueeze(-3)                                 # [B, 1, G, 2]
    
    tmp = (x_sq / s)**2                                       # [B, P, G, 3] 
    # tmp_xy = tmp[..., :2].clamp(E)**(1 / e1e2[..., 1:2])    # [B, P, G, 2]
    # tmp_xy = tmp_xy.sum(-1)                                 # [B, P, G]
    # tmp_z = tmp[..., 2].clamp(E)**(1 / e1e2[..., 0])               # [B, P, G]
    # tmp_sum = tmp_xy.clamp(E)**(e1e2[..., 1]/e1e2[..., 0]) + tmp_z # [B, P, G]
    tmp_xy = safe_pow(tmp[..., :2], 1 / e1e2[..., 1:2])       # [B, P, G, 2]
    tmp_xy = tmp_xy.sum(-1)                                   # [B, P, G]
    tmp_z = safe_pow(tmp[..., 2], 1 / e1e2[..., 0])
    tmp_sum = safe_pow(tmp_xy, e1e2[..., 1]/e1e2[..., 0]) + tmp_z
    density = torch.exp(-0.5 * tmp_sum)                       # [B, P, G]
    density_sum = density.sum(-1)                             # [B, P]
    
    if sem is not None:
        sem = sem.unsqueeze(-3)                               # [B, 1, G, C]
        sem_w = density[..., None] * sem                      # [B, P, G, C]
        sem_wsum = sem_w.sum(-2) / (density_sum[..., None]+E) # [B, P, C]
        
        return density_sum, sem_wsum
    else:
        return density_sum, None
    

def _local_agg_sqmm_geo(x, m, s, R, e1e2, idx_pts=None, idx_gs=None, ret_d=False):
    """_summary_

    Args:
        x    : [P, 3]
        m    : [G, 3]
        s    : [G, 3]
        R    : [G, 3, 3]
        e1e2 : [G, 2]
        idx_pts: [N,]
        idx_gs : [N,]
    """
    if idx_pts is not None:
        x = x[idx_pts]
    if idx_gs is not None:
        m = m[idx_gs]
        s = s[idx_gs]
        R = R[idx_gs]
        e1e2 = e1e2[idx_gs]
        
    d = x - m # [N, 3]
    x_sq = (d[..., None, :] @ R).squeeze(-2) # [N, 3]
    
    tmp = (x_sq / s)**2                                   # [N, 3]
    tmp_xy = tmp[..., :2]**(1 / e1e2[..., 1:2])           # [N, 2]
    tmp_xy = tmp_xy.sum(-1)                               # [N]
    tmp_z = tmp[..., 2]**(1 / e1e2[..., 0])               # [N]
    tmp_sum = tmp_xy**(e1e2[..., 1]/e1e2[..., 0]) + tmp_z # [N]
    density = torch.exp(-0.5 * tmp_sum)                   # [N]
    
    if ret_d:
        return density, d
    else:
        return density


def _local_agg_sqmm_feat(density, density_agg, feat, idx_pts, idx_gs):
    numel_out = density_agg.shape[0]

    if feat is None:
        return None

    density = density[..., None] # [N, 1]
    feat = feat[idx_gs]          # [N, C]
    feat_w = density * feat      # [N, C]

    feat_wsum = torch_aggregate1D(numel_out, feat_w, idx_pts, reduce='sum') / (density_agg[..., None]+E) # [numel_out, C]

    return feat_wsum
    

def _local_agg_sqmm_point_fwd(x, m, s, R, e1e2, feat, idx_pts, idx_gs):
    density = _local_agg_sqmm_geo(x, m, s, R, e1e2, idx_pts, idx_gs)
    density_sum = torch_aggregate1D(x.shape[0], density, idx_pts, reduce='sum') # [numel_out,]
    
    feat_wsum = _local_agg_sqmm_feat(density, density_sum, feat, idx_pts, idx_gs)
    
    return density_sum, feat_wsum


class LocalSQMMDensityFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x:Tensor, idx_pts:Tensor, m:Tensor, s:Tensor, R:Tensor, e1e2:Tensor, idx_gs:Tensor):
        density = _local_agg_sqmm_geo(x, m, s, R, e1e2, idx_pts, idx_gs)
        density_sum = torch_aggregate1D(x.shape[0], density, idx_pts, reduce='sum')

        ctx.save_for_backward(x, m, s, R, e1e2, idx_pts, idx_gs, density)

        return density_sum, density

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_den, grad_density):
        x, m, s, R, e1e2, idx_pts, idx_gs, density = ctx.saved_tensors

        num_gs = m.shape[0]

        grad_w = grad_den[idx_pts]
        if grad_density is not None:
            grad_w = grad_w + grad_density

        # -----------------------------------------------------------
        # Phase 1: 重计算前向几何与密度 (Recompute Geometry & Density)
        # -----------------------------------------------------------

        # 提取高斯参数 (避免后续重复索引)
        m_g = m[idx_gs]
        R_g = R[idx_gs]

        # 计算相对坐标 d [N, 3]
        # 注意: d 在最后计算 grad_R 时还需要用到，所以需保留到最后
        d = x[idx_pts] - m_g
        # m_g 不再需要 (x 和 m 在 ctx 中仍有引用，此处只删除局部引用)
        del m_g

        # 变换到局部坐标系 u [N, 3]
        # u = d @ R
        u = (d.unsqueeze(1) @ R_g).squeeze(1)

        # 归一化坐标 rx, ry, rz
        s_g = s[idx_gs]
        sx, sy, sz = s_g[..., 0], s_g[..., 1], s_g[..., 2]

        rx = u[..., 0] / sx
        ry = u[..., 1] / sy
        rz = u[..., 2] / sz

        # 绝对值与数值稳定性处理
        rx_abs = rx.abs().clamp(min=1e-6)
        ry_abs = ry.abs().clamp(min=1e-6)
        rz_abs = rz.abs().clamp(min=1e-6)

        # 提取形状参数
        e1e2_g = e1e2[idx_gs]
        e1, e2 = e1e2_g[..., 0], e1e2_g[..., 1]

        # 预计算幂次 (用于 f 计算和后续梯度)
        # 显存优化: 这些 term 在求导时会被复用
        pow_xy = 2.0 / e2
        pow_z = 2.0 / e1

        term_x = rx_abs.pow(pow_xy) # x^(2/e2)
        term_y = ry_abs.pow(pow_xy) # y^(2/e2)
        A = term_x + term_y
        A_safe = A.clamp(min=1e-6)

        ratio_e = e2 / e1
        term_A_pow = A_safe.pow(ratio_e) # A^(e2/e1)
        term_z_pow = rz_abs.pow(pow_z)   # z^(2/e1)

        # 计算对形状函数 f 的梯度 (标量链式法则)
        # dL/df = dL/dden * dden/df = grad_den_total * density * (-0.5)
        # In-place: grad_f 直接复用 grad_w 的显存
        grad_f = grad_w
        grad_f.mul_(density).mul_(-0.5)

        # -----------------------------------------------------------
        # Phase 2: 几何参数梯度 (Gradients for Geometry)
        # -----------------------------------------------------------

        # --- A. 对形状 e1, e2 的梯度 ---
        log_A = torch.log(A_safe)
        T_A_logA = term_A_pow * log_A # 复用 A^(e2/e1)

        # df/de1 = -1/e1^2 * (e2 * A^(...)*lnA + 2 * z^(...)*lnz)
        grad_e1 = T_A_logA * e2 + term_z_pow * torch.log(rz_abs) * 2.0
        grad_e1.mul_(-1.0 / (e1 * e1))

        # df/de2 = 1/e1 * A^(...)*lnA - 2/(e1*e2) * A^(...-1) * (x*lnx + y*lny)
        term_inner = term_x * torch.log(rx_abs) + term_y * torch.log(ry_abs)
        # term_A_pow / A_safe = A^(e2/e1 - 1)
        term_A_minus_1 = term_A_pow / A_safe 

        grad_e2 = T_A_logA.mul_(1.0 / e1) - \
                  term_inner.mul_(term_A_minus_1).mul_(2.0 / (e1 * e2))

        # 链式法则: * grad_f
        grad_e1.mul_(grad_f)
        grad_e2.mul_(grad_f)

        grad_e1e2_per = torch.stack([grad_e1, grad_e2], dim=-1)
        grad_e1e2 = torch_aggregate1D(num_gs, grad_e1e2_per, idx_gs, reduce='sum')

        # 立即释放形状相关中间变量
        del grad_e1, grad_e2, grad_e1e2_per, term_inner, T_A_logA, log_A

        # --- B. 对局部坐标 u 的梯度 (及 Scale s) ---
        # 复用 term_A_minus_1 计算公共系数
        # coeff = (2/e1) * A^(e2/e1 - 1)
        coeff_common = term_A_minus_1.mul_(2.0 / e1)

        # 显存优化: 直接计算 grad_u 的分量，利用 term_x/rx 等同于 x^(p-1)
        # grad_u_x = coeff * (term_x / rx_abs) * sgn(x) / sx
        # grad_u_y = coeff * (term_y / ry_abs) * sgn(y) / sy
        # grad_u_z = (2/e1) * (term_z / rz_abs) * sgn(z) / sz

        gx = (term_x / rx_abs).mul_(rx.sign()).mul_(coeff_common).div_(sx)
        gy = (term_y / ry_abs).mul_(ry.sign()).mul_(coeff_common).div_(sy)
        gz = (term_z_pow / rz_abs).mul_(rz.sign()).mul_(2.0 / e1).div_(sz)

        # 乘以外层梯度 grad_f
        gx.mul_(grad_f)
        gy.mul_(grad_f)
        gz.mul_(grad_f)

        # 此时 grad_f 完成使命
        del grad_f, coeff_common, term_x, term_y, term_z_pow, rx_abs, ry_abs, rz_abs

        # 组合 grad_u [N, 3]
        grad_u = torch.stack([gx, gy, gz], dim=-1)
        del gx, gy, gz

        # --- 计算 Scale 梯度 ---
        # dL/ds = - grad_u * (u / s)
        # In-place 节省显存
        grad_s_per = u.div(s_g).mul_(grad_u).neg_()
        grad_s = torch_aggregate1D(num_gs, grad_s_per, idx_gs, reduce='sum')
        del grad_s_per, s_g

        # --- C. 对旋转 R 的梯度 ---
        # grad_R = d^T @ grad_u
        # [N, 3, 1] @ [N, 1, 3] -> [N, 3, 3]
        # 这是显存消耗大户，用完即弃
        grad_R_per = d.unsqueeze(-1).bmm(grad_u.unsqueeze(-2))

        grad_R_flat = torch_aggregate1D(num_gs, grad_R_per.view(-1, 9), idx_gs, reduce='sum')
        grad_R = grad_R_flat.view(num_gs, 3, 3)
        del grad_R_per

        # --- D. 对位置 m 的梯度 ---
        grad_d = grad_u.unsqueeze(1).bmm(R_g.transpose(1, 2)).squeeze(1)
        del grad_u, R_g # u 和 R_g 不再需要

        grad_m = torch_aggregate1D(num_gs, grad_d.neg_(), idx_gs, reduce='sum')

        del grad_d, d

        # As requested, do not propagate gradient to x.
        return None, None, grad_m, grad_s, grad_R, grad_e1e2, None


class LocalSQMMFeatFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, density, density_sum, feat, idx_pts, idx_gs):
        feat_wsum = _local_agg_sqmm_feat(density, density_sum, feat, idx_pts, idx_gs)
        ctx.save_for_backward(density, density_sum, feat, idx_pts, idx_gs, feat_wsum)
        return feat_wsum

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_feat):
        density, density_sum, feat, idx_pts, idx_gs, feat_wsum = ctx.saved_tensors

        num_gs = feat.shape[0]
        D = density_sum[idx_pts, None]
        inv_D = 1.0 / (D + E)

        grad_feat_pt = grad_feat[idx_pts]
        feat_diff = feat[idx_gs] - feat_wsum[idx_pts]

        grad_density = (grad_feat_pt * feat_diff).sum(dim=-1, keepdim=True) * inv_D
        grad_density = grad_density[:, 0]

        weight = density[:, None] * inv_D
        grad_feat_out = torch_aggregate1D(num_gs, grad_feat_pt * weight, idx_gs, reduce='sum')

        return grad_density, None, grad_feat_out, None, None


class LocalSQMMTrainCudaFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        m,
        s,
        R,
        e1e2,
        feat,
        idx_pts,
        idx_gs,
        recompute_backward=False,
        sorted_by_point=False,
    ):
        if _C is None:
            raise RuntimeError(
                "torch_gmm._C is not available. Build extension first with: pip install -e ."
            )

        x_f = x.contiguous().float()
        m_f = m.contiguous().float()
        s_f = s.contiguous().float()
        R_f = R.contiguous().float()
        e1e2_f = e1e2.contiguous().float()
        feat_f = feat.contiguous().float()
        idx_pts_i = idx_pts.contiguous().to(torch.int32)
        idx_gs_i = idx_gs.contiguous().to(torch.int32)

        density_sum, feat_wsum, density_pair = _C.local_agg_sqmm_forward(
            x_f,
            m_f,
            s_f,
            R_f,
            e1e2_f,
            feat_f,
            idx_pts_i,
            idx_gs_i,
            float(E),
            bool(sorted_by_point),
        )

        ctx.recompute_backward = bool(recompute_backward)
        ctx.sorted_by_point = bool(sorted_by_point)
        if ctx.recompute_backward:
            ctx.save_for_backward(
                x_f,
                m_f,
                s_f,
                R_f,
                e1e2_f,
                feat_f,
                idx_pts_i,
                idx_gs_i,
                density_sum,
            )
        else:
            ctx.save_for_backward(
                x_f,
                m_f,
                s_f,
                R_f,
                e1e2_f,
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
                s,
                R,
                e1e2,
                feat,
                idx_pts,
                idx_gs,
                density_sum,
            ) = ctx.saved_tensors
            _, feat_wsum, density_pair = _C.local_agg_sqmm_forward(
                x,
                m,
                s,
                R,
                e1e2,
                feat,
                idx_pts,
                idx_gs,
                float(E),
                bool(ctx.sorted_by_point),
            )
        else:
            (
                x,
                m,
                s,
                R,
                e1e2,
                feat,
                idx_pts,
                idx_gs,
                density_pair,
                density_sum,
                feat_wsum,
            ) = ctx.saved_tensors

        grad_density_f = grad_density.contiguous().float()
        grad_feat_f = grad_feat.contiguous().float()

        grad_m, grad_s, grad_R, grad_e1e2, grad_feat_out = _C.local_agg_sqmm_backward(
            grad_density_f,
            grad_feat_f,
            x,
            m,
            s,
            R,
            e1e2,
            feat,
            idx_pts,
            idx_gs,
            density_pair,
            density_sum,
            feat_wsum,
            float(E),
        )

        return None, grad_m, grad_s, grad_R, grad_e1e2, grad_feat_out, None, None, None, None


class LocalSQMMInferCudaFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, m, s, R, e1e2, feat, idx_pts, idx_gs, sorted_by_point=False):
        if _C is None:
            raise RuntimeError(
                "torch_gmm._C is not available. Build extension first with: pip install -e ."
            )

        x_f = x.contiguous().float()
        m_f = m.contiguous().float()
        s_f = s.contiguous().float()
        R_f = R.contiguous().float()
        e1e2_f = e1e2.contiguous().float()
        feat_f = feat.contiguous().float()
        idx_pts_i = idx_pts.contiguous().to(torch.int32)
        idx_gs_i = idx_gs.contiguous().to(torch.int32)

        density_sum, feat_wsum = _C.local_agg_sqmm_forward_infer(
            x_f,
            m_f,
            s_f,
            R_f,
            e1e2_f,
            feat_f,
            idx_pts_i,
            idx_gs_i,
            float(E),
            bool(sorted_by_point),
        )

        ctx.save_for_backward(
            x_f,
            m_f,
            s_f,
            R_f,
            e1e2_f,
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
            s,
            R,
            e1e2,
            feat,
            idx_pts,
            idx_gs,
            density_sum,
            feat_wsum,
        ) = ctx.saved_tensors

        grad_density_f = grad_density.contiguous().float()
        grad_feat_f = grad_feat.contiguous().float()

        grad_m, grad_s, grad_R, grad_e1e2, grad_feat_out = _C.local_agg_sqmm_backward_infer(
            grad_density_f,
            grad_feat_f,
            x,
            m,
            s,
            R,
            e1e2,
            feat,
            idx_pts,
            idx_gs,
            density_sum,
            feat_wsum,
            float(E),
        )

        return None, grad_m, grad_s, grad_R, grad_e1e2, grad_feat_out, None, None, None


def local_agg_sqmm_naive(x, m, s, R, e1e2, feat, num_sigma=3, axes_order=[2,0,1], ret_idx=False):
    """
    Local Super-Quadric Mixture Model (SQMM) aggregation aligned with GMM naive implementation.
    """
    # x    [P, 3]
    # m    [G, 3]
    # s    [G, 3]
    # R    [G, 3, 3]
    # e1e2 [G, 2]
    # feat [G, C]
    
    Covs = Cov_from_SR(s, R)
    I = Information_from_SR(s, R)
    
    # chunk_size = 4096*(1**1)
    # if x.shape[0] > int(chunk_size*1.5):
    if False:
        list_idx_pts, list_idx_gs = [], []
        # 假设 chunk_size 已定义，或者你需要在这里定义
        chunk_size = 4096 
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
        # find_pairs_3D 通常基于马氏距离或 AABB，这里沿用 GMM 的逻辑
        idx_pts, idx_gs = find_pairs_3D(
            x,
            m,
            Covs,
            num_sigma=num_sigma,
            axes_order=axes_order,
            backend='torch',
            iCovs=I,
        )
        
    # 2. 调用拆分后的 SQMM 自定义算子
    densities, density = LocalSQMMDensityFunction.apply(x, idx_pts, m, s, R, e1e2, idx_gs)

    feats = None
    if feat is not None:
        feats = LocalSQMMFeatFunction.apply(density, densities, feat, idx_pts, idx_gs)
    del density
    
    if ret_idx:
        return densities, feats, idx_pts, idx_gs
    else:
        return densities, feats


def local_agg_sqmm_cuda(
    x,
    m,
    s,
    R,
    e1e2,
    feat,
    num_sigma=3,
    axes_order=[2,0,1],
    ret_idx=False,
    perf_mode='train',
    pair_sort_mode=None,
    recompute_backward=None,
):
    if _C is None:
        raise RuntimeError(
            "torch_gmm._C is not available. Build extension first with: pip install -e ."
        )

    if not (x.is_cuda and m.is_cuda and s.is_cuda and R.is_cuda and e1e2.is_cuda):
        raise ValueError("local_agg_sqmm_cuda expects CUDA tensors for x, m, s, R, e1e2")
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
        backend='cuda',
        iCovs=I,
    )

    idx_pts, idx_gs = _reorder_local_pairs(idx_pts, idx_gs, m.shape[0], pair_sort_mode)
    sorted_by_point = pair_sort_mode in ('point', 'point_gaussian')

    if feat is None:
        densities, _density = LocalSQMMDensityFunction.apply(x, idx_pts, m, s, R, e1e2, idx_gs)
        del _density
        if ret_idx:
            return densities, None, idx_pts.long(), idx_gs.long()
        return densities, None

    if perf_mode == 'infer' and recompute_backward:
        density, feats = LocalSQMMInferCudaFunction.apply(
            x,
            m,
            s,
            R,
            e1e2,
            feat,
            idx_pts,
            idx_gs,
            sorted_by_point,
        )
    else:
        density, feats = LocalSQMMTrainCudaFunction.apply(
            x,
            m,
            s,
            R,
            e1e2,
            feat,
            idx_pts,
            idx_gs,
            recompute_backward,
            sorted_by_point,
        )

    if ret_idx:
        return density, feats, idx_pts.long(), idx_gs.long()
    else:
        return density, feats


local_agg_sqmm_cuda = _disable_dynamo_if_available(local_agg_sqmm_cuda)


def local_agg_sqmm(
    x,
    m,
    s,
    R,
    e1e2,
    feat,
    num_sigma=3,
    axes_order=[2,0,1],
    ret_idx=False,
    perf_mode='train',
    pair_sort_mode=None,
    recompute_backward=None,
):
    use_cuda = (
        _C is not None
        and x.is_cuda
        and m.is_cuda
        and s.is_cuda
        and R.is_cuda
        and e1e2.is_cuda
        and (feat is None or feat.is_cuda)
    )

    if use_cuda:
        return local_agg_sqmm_cuda(
            x,
            m,
            s,
            R,
            e1e2,
            feat,
            num_sigma=num_sigma,
            axes_order=axes_order,
            ret_idx=ret_idx,
            perf_mode=perf_mode,
            pair_sort_mode=pair_sort_mode,
            recompute_backward=recompute_backward,
        )

    return local_agg_sqmm_naive(
        x=x,
        m=m,
        s=s,
        R=R,
        e1e2=e1e2,
        feat=feat,
        num_sigma=num_sigma,
        axes_order=axes_order,
        ret_idx=ret_idx,
    )


def local_agg_sqmm_cuda_train(
    x,
    m,
    s,
    R,
    e1e2,
    feat,
    num_sigma=3,
    axes_order=[2,0,1],
    ret_idx=False,
):
    return local_agg_sqmm_cuda(
        x,
        m,
        s,
        R,
        e1e2,
        feat,
        num_sigma=num_sigma,
        axes_order=axes_order,
        ret_idx=ret_idx,
        perf_mode='train',
    )


def local_agg_sqmm_cuda_infer(
    x,
    m,
    s,
    R,
    e1e2,
    feat,
    num_sigma=3,
    axes_order=[2,0,1],
    ret_idx=False,
):
    return local_agg_sqmm_cuda(
        x,
        m,
        s,
        R,
        e1e2,
        feat,
        num_sigma=num_sigma,
        axes_order=axes_order,
        ret_idx=ret_idx,
        perf_mode='infer',
    )
