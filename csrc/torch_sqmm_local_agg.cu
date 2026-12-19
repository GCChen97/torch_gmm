#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>

namespace {

__device__ __forceinline__ float warp_masked_sum(float value, unsigned int mask, int lane) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(mask, value, offset);
        if ((lane + offset) < 32 && ((mask >> (lane + offset)) & 1U)) {
            value += other;
        }
    }
    return value;
}

__device__ __forceinline__ float sqmm_density_from_pair(
    const float* __restrict__ x,
    const float* __restrict__ m,
    const float* __restrict__ s,
    const float* __restrict__ R,
    const float* __restrict__ e1e2,
    int p,
    int g,
    float eps
) {
    const float dx = x[p * 3 + 0] - m[g * 3 + 0];
    const float dy = x[p * 3 + 1] - m[g * 3 + 1];
    const float dz = x[p * 3 + 2] - m[g * 3 + 2];

    const float* Rg = R + g * 9;
    const float ux = dx * Rg[0] + dy * Rg[3] + dz * Rg[6];
    const float uy = dx * Rg[1] + dy * Rg[4] + dz * Rg[7];
    const float uz = dx * Rg[2] + dy * Rg[5] + dz * Rg[8];

    const float* sg = s + g * 3;
    const float rx = ux / sg[0];
    const float ry = uy / sg[1];
    const float rz = uz / sg[2];

    const float rx2 = rx * rx;
    const float ry2 = ry * ry;
    const float rz2 = rz * rz;

    const float rx2_safe = fmaxf(rx2, eps);
    const float ry2_safe = fmaxf(ry2, eps);
    const float rz2_safe = fmaxf(rz2, eps);

    const float* eg = e1e2 + g * 2;
    const float e1 = eg[0];
    const float e2 = eg[1];
    const float pow_xy = 1.0f / e2;
    const float pow_z = 1.0f / e1;

    const float term_x = powf(rx2_safe, pow_xy);
    const float term_y = powf(ry2_safe, pow_xy);
    const float A = term_x + term_y;
    const float A_safe = fmaxf(A, eps);

    const float ratio = e2 / e1;
    const float term_A = powf(A_safe, ratio);
    const float term_z = powf(rz2_safe, pow_z);
    const float f = term_A + term_z;
    return expf(-0.5f * f);
}

__device__ __forceinline__ float sqmm_clamp_grad_mask(float value, float eps) {
    return value > eps ? 1.0f : 0.0f;
}

__global__ void local_agg_sqmm_forward_kernel(
    const float* __restrict__ x,
    const float* __restrict__ m,
    const float* __restrict__ s,
    const float* __restrict__ R,
    const float* __restrict__ e1e2,
    const float* __restrict__ feat,
    const int32_t* __restrict__ idx_pts,
    const int32_t* __restrict__ idx_gs,
    float* __restrict__ density_pair,
    float* __restrict__ density_sum,
    float* __restrict__ feat_wsum,
    int64_t K,
    int C,
    bool sorted_by_point,
    float eps
) {
    int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= K) return;

    const int p = idx_pts[k];
    const int g = idx_gs[k];

    const float den = sqmm_density_from_pair(x, m, s, R, e1e2, p, g, eps);
    density_pair[k] = den;

    if (sorted_by_point) {
        unsigned int active_mask = __activemask();
        unsigned int same_p_mask = __match_any_sync(active_mask, p);
        int lane = threadIdx.x & 31;
        int leader = __ffs(static_cast<int>(same_p_mask)) - 1;

        float den_sum = warp_masked_sum(den, same_p_mask, lane);
        if (lane == leader) {
            atomicAdd(density_sum + p, den_sum);
        }

        for (int c = 0; c < C; ++c) {
            float contrib = den * feat[g * C + c];
            float contrib_sum = warp_masked_sum(contrib, same_p_mask, lane);
            if (lane == leader) {
                atomicAdd(feat_wsum + p * C + c, contrib_sum);
            }
        }
    } else {
        atomicAdd(density_sum + p, den);
        for (int c = 0; c < C; ++c) {
            atomicAdd(feat_wsum + p * C + c, den * feat[g * C + c]);
        }
    }
}

__global__ void local_agg_sqmm_forward_infer_kernel(
    const float* __restrict__ x,
    const float* __restrict__ m,
    const float* __restrict__ s,
    const float* __restrict__ R,
    const float* __restrict__ e1e2,
    const float* __restrict__ feat,
    const int32_t* __restrict__ idx_pts,
    const int32_t* __restrict__ idx_gs,
    float* __restrict__ density_sum,
    float* __restrict__ feat_wsum,
    int64_t K,
    int C,
    bool sorted_by_point,
    float eps
) {
    int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= K) return;

    const int p = idx_pts[k];
    const int g = idx_gs[k];

    const float den = sqmm_density_from_pair(x, m, s, R, e1e2, p, g, eps);

    if (sorted_by_point) {
        unsigned int active_mask = __activemask();
        unsigned int same_p_mask = __match_any_sync(active_mask, p);
        int lane = threadIdx.x & 31;
        int leader = __ffs(static_cast<int>(same_p_mask)) - 1;

        float den_sum = warp_masked_sum(den, same_p_mask, lane);
        if (lane == leader) {
            atomicAdd(density_sum + p, den_sum);
        }

        for (int c = 0; c < C; ++c) {
            float contrib = den * feat[g * C + c];
            float contrib_sum = warp_masked_sum(contrib, same_p_mask, lane);
            if (lane == leader) {
                atomicAdd(feat_wsum + p * C + c, contrib_sum);
            }
        }
    } else {
        atomicAdd(density_sum + p, den);
        for (int c = 0; c < C; ++c) {
            atomicAdd(feat_wsum + p * C + c, den * feat[g * C + c]);
        }
    }
}

__global__ void local_agg_sqmm_normalize_feat_kernel(
    const float* __restrict__ density_sum,
    float* __restrict__ feat_wsum,
    int P,
    int C,
    float eps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = P * C;
    if (idx >= total) return;

    int p = idx / C;
    float inv_D = 1.0f / (density_sum[p] + eps);
    feat_wsum[idx] *= inv_D;
}

__global__ void local_agg_sqmm_backward_kernel(
    const float* __restrict__ grad_density,
    const float* __restrict__ grad_feat,
    const float* __restrict__ x,
    const float* __restrict__ m,
    const float* __restrict__ s,
    const float* __restrict__ R,
    const float* __restrict__ e1e2,
    const float* __restrict__ feat,
    const int32_t* __restrict__ idx_pts,
    const int32_t* __restrict__ idx_gs,
    const float* __restrict__ density_pair,
    const float* __restrict__ density_sum,
    const float* __restrict__ feat_wsum,
    float* __restrict__ grad_feat_out,
    float* __restrict__ grad_m,
    float* __restrict__ grad_s,
    float* __restrict__ grad_R,
    float* __restrict__ grad_e1e2,
    int64_t K,
    int C,
    float eps
) {
    int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= K) return;

    const int p = idx_pts[k];
    const int g = idx_gs[k];

    const float den = density_pair[k];
    const float inv_D = 1.0f / (density_sum[p] + eps);
    const float den_over_D = den * inv_D;

    const float* grad_feat_p = grad_feat + p * C;
    const float* feat_g = feat + g * C;
    const float* feat_wsum_p = feat_wsum + p * C;
    float* grad_feat_out_g = grad_feat_out + g * C;

    float dot_term = 0.0f;
    for (int c = 0; c < C; ++c) {
        const float gp = grad_feat_p[c];
        const float diff = feat_g[c] - feat_wsum_p[c];
        dot_term += gp * diff;
        atomicAdd(grad_feat_out_g + c, gp * den_over_D);
    }

    const float grad_w = grad_density[p] + dot_term * inv_D;
    const float grad_f = grad_w * den * -0.5f;

    const float dx = x[p * 3 + 0] - m[g * 3 + 0];
    const float dy = x[p * 3 + 1] - m[g * 3 + 1];
    const float dz = x[p * 3 + 2] - m[g * 3 + 2];

    const float* Rg = R + g * 9;
    const float ux = dx * Rg[0] + dy * Rg[3] + dz * Rg[6];
    const float uy = dx * Rg[1] + dy * Rg[4] + dz * Rg[7];
    const float uz = dx * Rg[2] + dy * Rg[5] + dz * Rg[8];

    const float* sg = s + g * 3;
    const float sx = sg[0];
    const float sy = sg[1];
    const float sz = sg[2];

    const float rx = ux / sx;
    const float ry = uy / sy;
    const float rz = uz / sz;

    const float rx2 = rx * rx;
    const float ry2 = ry * ry;
    const float rz2 = rz * rz;

    const float rx2_safe = fmaxf(rx2, eps);
    const float ry2_safe = fmaxf(ry2, eps);
    const float rz2_safe = fmaxf(rz2, eps);
    const float rx_mask = sqmm_clamp_grad_mask(rx2, eps);
    const float ry_mask = sqmm_clamp_grad_mask(ry2, eps);
    const float rz_mask = sqmm_clamp_grad_mask(rz2, eps);

    const float* eg = e1e2 + g * 2;
    const float e1 = eg[0];
    const float e2 = eg[1];

    const float pow_xy = 1.0f / e2;
    const float pow_z = 1.0f / e1;
    const float term_x = powf(rx2_safe, pow_xy);
    const float term_y = powf(ry2_safe, pow_xy);
    const float A = term_x + term_y;
    const float A_safe = fmaxf(A, eps);
    const float A_mask = sqmm_clamp_grad_mask(A, eps);
    const float ratio_e = e2 / e1;
    const float term_A_pow = powf(A_safe, ratio_e);
    const float term_z_pow = powf(rz2_safe, pow_z);

    const float logA = logf(A_safe);
    const float T_A_logA = term_A_pow * logA;
    const float log_rz = logf(rz2_safe);
    const float grad_e1_local =
        -((T_A_logA * e2) + (term_z_pow * log_rz)) / (e1 * e1);

    const float log_rx = logf(rx2_safe);
    const float log_ry = logf(ry2_safe);
    const float term_inner = term_x * log_rx + term_y * log_ry;
    const float term_A_minus_1 = term_A_pow / A_safe;
    const float grad_e2_local =
        (T_A_logA * (1.0f / e1)) -
        (A_mask * term_inner * term_A_minus_1 * (1.0f / (e1 * e2)));

    atomicAdd(grad_e1e2 + g * 2 + 0, grad_e1_local * grad_f);
    atomicAdd(grad_e1e2 + g * 2 + 1, grad_e2_local * grad_f);

    const float coeff_common = A_mask * term_A_minus_1 * (2.0f / e1);

    const float gx = (rx_mask * (term_x / rx2_safe) * rx * coeff_common / sx) * grad_f;
    const float gy = (ry_mask * (term_y / ry2_safe) * ry * coeff_common / sy) * grad_f;
    const float gz = (rz_mask * (term_z_pow / rz2_safe) * rz * (2.0f / e1) / sz) * grad_f;

    atomicAdd(grad_s + g * 3 + 0, -(ux / sx) * gx);
    atomicAdd(grad_s + g * 3 + 1, -(uy / sy) * gy);
    atomicAdd(grad_s + g * 3 + 2, -(uz / sz) * gz);

    atomicAdd(grad_R + g * 9 + 0, dx * gx);
    atomicAdd(grad_R + g * 9 + 1, dx * gy);
    atomicAdd(grad_R + g * 9 + 2, dx * gz);
    atomicAdd(grad_R + g * 9 + 3, dy * gx);
    atomicAdd(grad_R + g * 9 + 4, dy * gy);
    atomicAdd(grad_R + g * 9 + 5, dy * gz);
    atomicAdd(grad_R + g * 9 + 6, dz * gx);
    atomicAdd(grad_R + g * 9 + 7, dz * gy);
    atomicAdd(grad_R + g * 9 + 8, dz * gz);

    const float grad_dx = gx * Rg[0] + gy * Rg[1] + gz * Rg[2];
    const float grad_dy = gx * Rg[3] + gy * Rg[4] + gz * Rg[5];
    const float grad_dz = gx * Rg[6] + gy * Rg[7] + gz * Rg[8];

    atomicAdd(grad_m + g * 3 + 0, -grad_dx);
    atomicAdd(grad_m + g * 3 + 1, -grad_dy);
    atomicAdd(grad_m + g * 3 + 2, -grad_dz);
}

__global__ void local_agg_sqmm_backward_infer_kernel(
    const float* __restrict__ grad_density,
    const float* __restrict__ grad_feat,
    const float* __restrict__ x,
    const float* __restrict__ m,
    const float* __restrict__ s,
    const float* __restrict__ R,
    const float* __restrict__ e1e2,
    const float* __restrict__ feat,
    const int32_t* __restrict__ idx_pts,
    const int32_t* __restrict__ idx_gs,
    const float* __restrict__ density_sum,
    const float* __restrict__ feat_wsum,
    float* __restrict__ grad_feat_out,
    float* __restrict__ grad_m,
    float* __restrict__ grad_s,
    float* __restrict__ grad_R,
    float* __restrict__ grad_e1e2,
    int64_t K,
    int C,
    float eps
) {
    int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= K) return;

    const int p = idx_pts[k];
    const int g = idx_gs[k];

    const float den = sqmm_density_from_pair(x, m, s, R, e1e2, p, g, eps);
    const float inv_D = 1.0f / (density_sum[p] + eps);
    const float den_over_D = den * inv_D;

    const float* grad_feat_p = grad_feat + p * C;
    const float* feat_g = feat + g * C;
    const float* feat_wsum_p = feat_wsum + p * C;
    float* grad_feat_out_g = grad_feat_out + g * C;

    float dot_term = 0.0f;
    for (int c = 0; c < C; ++c) {
        const float gp = grad_feat_p[c];
        const float diff = feat_g[c] - feat_wsum_p[c];
        dot_term += gp * diff;
        atomicAdd(grad_feat_out_g + c, gp * den_over_D);
    }

    const float grad_w = grad_density[p] + dot_term * inv_D;
    const float grad_f = grad_w * den * -0.5f;

    const float dx = x[p * 3 + 0] - m[g * 3 + 0];
    const float dy = x[p * 3 + 1] - m[g * 3 + 1];
    const float dz = x[p * 3 + 2] - m[g * 3 + 2];

    const float* Rg = R + g * 9;
    const float ux = dx * Rg[0] + dy * Rg[3] + dz * Rg[6];
    const float uy = dx * Rg[1] + dy * Rg[4] + dz * Rg[7];
    const float uz = dx * Rg[2] + dy * Rg[5] + dz * Rg[8];

    const float* sg = s + g * 3;
    const float sx = sg[0];
    const float sy = sg[1];
    const float sz = sg[2];

    const float rx = ux / sx;
    const float ry = uy / sy;
    const float rz = uz / sz;

    const float rx2 = rx * rx;
    const float ry2 = ry * ry;
    const float rz2 = rz * rz;

    const float rx2_safe = fmaxf(rx2, eps);
    const float ry2_safe = fmaxf(ry2, eps);
    const float rz2_safe = fmaxf(rz2, eps);
    const float rx_mask = sqmm_clamp_grad_mask(rx2, eps);
    const float ry_mask = sqmm_clamp_grad_mask(ry2, eps);
    const float rz_mask = sqmm_clamp_grad_mask(rz2, eps);

    const float* eg = e1e2 + g * 2;
    const float e1 = eg[0];
    const float e2 = eg[1];

    const float pow_xy = 1.0f / e2;
    const float pow_z = 1.0f / e1;
    const float term_x = powf(rx2_safe, pow_xy);
    const float term_y = powf(ry2_safe, pow_xy);
    const float A = term_x + term_y;
    const float A_safe = fmaxf(A, eps);
    const float A_mask = sqmm_clamp_grad_mask(A, eps);
    const float ratio_e = e2 / e1;
    const float term_A_pow = powf(A_safe, ratio_e);
    const float term_z_pow = powf(rz2_safe, pow_z);

    const float logA = logf(A_safe);
    const float T_A_logA = term_A_pow * logA;
    const float log_rz = logf(rz2_safe);
    const float grad_e1_local =
        -((T_A_logA * e2) + (term_z_pow * log_rz)) / (e1 * e1);

    const float log_rx = logf(rx2_safe);
    const float log_ry = logf(ry2_safe);
    const float term_inner = term_x * log_rx + term_y * log_ry;
    const float term_A_minus_1 = term_A_pow / A_safe;
    const float grad_e2_local =
        (T_A_logA * (1.0f / e1)) -
        (A_mask * term_inner * term_A_minus_1 * (1.0f / (e1 * e2)));

    atomicAdd(grad_e1e2 + g * 2 + 0, grad_e1_local * grad_f);
    atomicAdd(grad_e1e2 + g * 2 + 1, grad_e2_local * grad_f);

    const float coeff_common = A_mask * term_A_minus_1 * (2.0f / e1);

    const float gx = (rx_mask * (term_x / rx2_safe) * rx * coeff_common / sx) * grad_f;
    const float gy = (ry_mask * (term_y / ry2_safe) * ry * coeff_common / sy) * grad_f;
    const float gz = (rz_mask * (term_z_pow / rz2_safe) * rz * (2.0f / e1) / sz) * grad_f;

    atomicAdd(grad_s + g * 3 + 0, -(ux / sx) * gx);
    atomicAdd(grad_s + g * 3 + 1, -(uy / sy) * gy);
    atomicAdd(grad_s + g * 3 + 2, -(uz / sz) * gz);

    atomicAdd(grad_R + g * 9 + 0, dx * gx);
    atomicAdd(grad_R + g * 9 + 1, dx * gy);
    atomicAdd(grad_R + g * 9 + 2, dx * gz);
    atomicAdd(grad_R + g * 9 + 3, dy * gx);
    atomicAdd(grad_R + g * 9 + 4, dy * gy);
    atomicAdd(grad_R + g * 9 + 5, dy * gz);
    atomicAdd(grad_R + g * 9 + 6, dz * gx);
    atomicAdd(grad_R + g * 9 + 7, dz * gy);
    atomicAdd(grad_R + g * 9 + 8, dz * gz);

    const float grad_dx = gx * Rg[0] + gy * Rg[1] + gz * Rg[2];
    const float grad_dy = gx * Rg[3] + gy * Rg[4] + gz * Rg[5];
    const float grad_dz = gx * Rg[6] + gy * Rg[7] + gz * Rg[8];

    atomicAdd(grad_m + g * 3 + 0, -grad_dx);
    atomicAdd(grad_m + g * 3 + 1, -grad_dy);
    atomicAdd(grad_m + g * 3 + 2, -grad_dz);
}

} // namespace

std::vector<torch::Tensor> local_agg_sqmm_forward_cuda(
    torch::Tensor x,
    torch::Tensor m,
    torch::Tensor s,
    torch::Tensor R,
    torch::Tensor e1e2,
    torch::Tensor feat,
    torch::Tensor idx_pts,
    torch::Tensor idx_gs,
    float eps,
    bool sorted_by_point
) {
    auto opts = x.options();
    int64_t P = x.size(0);
    int C = static_cast<int>(feat.size(1));
    int64_t K = idx_pts.size(0);

    auto density_sum = torch::zeros({P}, opts);
    auto density_pair = torch::zeros({K}, opts);
    auto feat_wsum = torch::zeros({P, C}, opts);

    if (K > 0) {
        const int threads = 256;
        const int blocks = static_cast<int>((K + threads - 1) / threads);
        local_agg_sqmm_forward_kernel<<<blocks, threads>>>(
            x.data_ptr<float>(),
            m.data_ptr<float>(),
            s.data_ptr<float>(),
            R.data_ptr<float>(),
            e1e2.data_ptr<float>(),
            feat.data_ptr<float>(),
            idx_pts.data_ptr<int32_t>(),
            idx_gs.data_ptr<int32_t>(),
            density_pair.data_ptr<float>(),
            density_sum.data_ptr<float>(),
            feat_wsum.data_ptr<float>(),
            K,
            C,
            sorted_by_point,
            eps
        );
    }

    if (P > 0 && C > 0) {
        const int threads = 256;
        const int total = static_cast<int>(P * static_cast<int64_t>(C));
        const int blocks = (total + threads - 1) / threads;
        local_agg_sqmm_normalize_feat_kernel<<<blocks, threads>>>(
            density_sum.data_ptr<float>(),
            feat_wsum.data_ptr<float>(),
            static_cast<int>(P),
            C,
            eps
        );
    }

    return {density_sum, feat_wsum, density_pair};
}

std::vector<torch::Tensor> local_agg_sqmm_forward_infer_cuda(
    torch::Tensor x,
    torch::Tensor m,
    torch::Tensor s,
    torch::Tensor R,
    torch::Tensor e1e2,
    torch::Tensor feat,
    torch::Tensor idx_pts,
    torch::Tensor idx_gs,
    float eps,
    bool sorted_by_point
) {
    auto opts = x.options();
    int64_t P = x.size(0);
    int C = static_cast<int>(feat.size(1));
    int64_t K = idx_pts.size(0);

    auto density_sum = torch::zeros({P}, opts);
    auto feat_wsum = torch::zeros({P, C}, opts);

    if (K > 0) {
        const int threads = 256;
        const int blocks = static_cast<int>((K + threads - 1) / threads);
        local_agg_sqmm_forward_infer_kernel<<<blocks, threads>>>(
            x.data_ptr<float>(),
            m.data_ptr<float>(),
            s.data_ptr<float>(),
            R.data_ptr<float>(),
            e1e2.data_ptr<float>(),
            feat.data_ptr<float>(),
            idx_pts.data_ptr<int32_t>(),
            idx_gs.data_ptr<int32_t>(),
            density_sum.data_ptr<float>(),
            feat_wsum.data_ptr<float>(),
            K,
            C,
            sorted_by_point,
            eps
        );
    }

    if (P > 0 && C > 0) {
        const int threads = 256;
        const int total = static_cast<int>(P * static_cast<int64_t>(C));
        const int blocks = (total + threads - 1) / threads;
        local_agg_sqmm_normalize_feat_kernel<<<blocks, threads>>>(
            density_sum.data_ptr<float>(),
            feat_wsum.data_ptr<float>(),
            static_cast<int>(P),
            C,
            eps
        );
    }

    return {density_sum, feat_wsum};
}

std::vector<torch::Tensor> local_agg_sqmm_backward_cuda(
    torch::Tensor grad_density,
    torch::Tensor grad_feat,
    torch::Tensor x,
    torch::Tensor m,
    torch::Tensor s,
    torch::Tensor R,
    torch::Tensor e1e2,
    torch::Tensor feat,
    torch::Tensor idx_pts,
    torch::Tensor idx_gs,
    torch::Tensor density_pair,
    torch::Tensor density_sum,
    torch::Tensor feat_wsum,
    float eps
) {
    auto grad_m = torch::zeros_like(m);
    auto grad_s = torch::zeros_like(s);
    auto grad_R = torch::zeros_like(R);
    auto grad_e1e2 = torch::zeros_like(e1e2);
    auto grad_feat_out = torch::zeros_like(feat);

    int64_t K = idx_pts.size(0);
    int C = static_cast<int>(feat.size(1));

    if (K > 0) {
        const int threads = 256;
        const int blocks = static_cast<int>((K + threads - 1) / threads);
        local_agg_sqmm_backward_kernel<<<blocks, threads>>>(
            grad_density.data_ptr<float>(),
            grad_feat.data_ptr<float>(),
            x.data_ptr<float>(),
            m.data_ptr<float>(),
            s.data_ptr<float>(),
            R.data_ptr<float>(),
            e1e2.data_ptr<float>(),
            feat.data_ptr<float>(),
            idx_pts.data_ptr<int32_t>(),
            idx_gs.data_ptr<int32_t>(),
            density_pair.data_ptr<float>(),
            density_sum.data_ptr<float>(),
            feat_wsum.data_ptr<float>(),
            grad_feat_out.data_ptr<float>(),
            grad_m.data_ptr<float>(),
            grad_s.data_ptr<float>(),
            grad_R.data_ptr<float>(),
            grad_e1e2.data_ptr<float>(),
            K,
            C,
            eps
        );
    }

    return {grad_m, grad_s, grad_R, grad_e1e2, grad_feat_out};
}

std::vector<torch::Tensor> local_agg_sqmm_backward_infer_cuda(
    torch::Tensor grad_density,
    torch::Tensor grad_feat,
    torch::Tensor x,
    torch::Tensor m,
    torch::Tensor s,
    torch::Tensor R,
    torch::Tensor e1e2,
    torch::Tensor feat,
    torch::Tensor idx_pts,
    torch::Tensor idx_gs,
    torch::Tensor density_sum,
    torch::Tensor feat_wsum,
    float eps
) {
    auto grad_m = torch::zeros_like(m);
    auto grad_s = torch::zeros_like(s);
    auto grad_R = torch::zeros_like(R);
    auto grad_e1e2 = torch::zeros_like(e1e2);
    auto grad_feat_out = torch::zeros_like(feat);

    int64_t K = idx_pts.size(0);
    int C = static_cast<int>(feat.size(1));

    if (K > 0) {
        const int threads = 256;
        const int blocks = static_cast<int>((K + threads - 1) / threads);
        local_agg_sqmm_backward_infer_kernel<<<blocks, threads>>>(
            grad_density.data_ptr<float>(),
            grad_feat.data_ptr<float>(),
            x.data_ptr<float>(),
            m.data_ptr<float>(),
            s.data_ptr<float>(),
            R.data_ptr<float>(),
            e1e2.data_ptr<float>(),
            feat.data_ptr<float>(),
            idx_pts.data_ptr<int32_t>(),
            idx_gs.data_ptr<int32_t>(),
            density_sum.data_ptr<float>(),
            feat_wsum.data_ptr<float>(),
            grad_feat_out.data_ptr<float>(),
            grad_m.data_ptr<float>(),
            grad_s.data_ptr<float>(),
            grad_R.data_ptr<float>(),
            grad_e1e2.data_ptr<float>(),
            K,
            C,
            eps
        );
    }

    return {grad_m, grad_s, grad_R, grad_e1e2, grad_feat_out};
}
