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

__global__ void local_agg_gmm_forward_kernel(
    const float* __restrict__ x,
    const float* __restrict__ m,
    const float* __restrict__ I,
    const float* __restrict__ feat,
    const int32_t* __restrict__ idx_pts,
    const int32_t* __restrict__ idx_gs,
    float* __restrict__ density_pair,
    float* __restrict__ density_sum,
    float* __restrict__ feat_wsum,
    int64_t K,
    int C,
    bool sorted_by_point
) {
    int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= K) return;

    int p = idx_pts[k];
    int g = idx_gs[k];

    float dx = x[p * 3 + 0] - m[g * 3 + 0];
    float dy = x[p * 3 + 1] - m[g * 3 + 1];
    float dz = x[p * 3 + 2] - m[g * 3 + 2];

    const float* Ig = I + g * 9;
    float score =
        dx * dx * Ig[0] +
        dy * dy * Ig[4] +
        dz * dz * Ig[8] +
        2.0f * dx * dy * Ig[1] +
        2.0f * dx * dz * Ig[2] +
        2.0f * dy * dz * Ig[5];

    float den = expf(-0.5f * score);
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

__global__ void local_agg_gmm_forward_infer_kernel(
    const float* __restrict__ x,
    const float* __restrict__ m,
    const float* __restrict__ I,
    const float* __restrict__ feat,
    const int32_t* __restrict__ idx_pts,
    const int32_t* __restrict__ idx_gs,
    float* __restrict__ density_sum,
    float* __restrict__ feat_wsum,
    int64_t K,
    int C,
    bool sorted_by_point
) {
    int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= K) return;

    int p = idx_pts[k];
    int g = idx_gs[k];

    float dx = x[p * 3 + 0] - m[g * 3 + 0];
    float dy = x[p * 3 + 1] - m[g * 3 + 1];
    float dz = x[p * 3 + 2] - m[g * 3 + 2];

    const float* Ig = I + g * 9;
    float score =
        dx * dx * Ig[0] +
        dy * dy * Ig[4] +
        dz * dz * Ig[8] +
        2.0f * dx * dy * Ig[1] +
        2.0f * dx * dz * Ig[2] +
        2.0f * dy * dz * Ig[5];

    float den = expf(-0.5f * score);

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

__global__ void local_agg_gmm_density_forward_kernel(
    const float* __restrict__ x,
    const float* __restrict__ m,
    const float* __restrict__ I,
    const int32_t* __restrict__ idx_pts,
    const int32_t* __restrict__ idx_gs,
    float* __restrict__ density_pair,
    float* __restrict__ density_sum,
    int64_t K,
    bool sorted_by_point
) {
    int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= K) return;

    int p = idx_pts[k];
    int g = idx_gs[k];

    float dx = x[p * 3 + 0] - m[g * 3 + 0];
    float dy = x[p * 3 + 1] - m[g * 3 + 1];
    float dz = x[p * 3 + 2] - m[g * 3 + 2];

    const float* Ig = I + g * 9;
    float score =
        dx * dx * Ig[0] +
        dy * dy * Ig[4] +
        dz * dz * Ig[8] +
        2.0f * dx * dy * Ig[1] +
        2.0f * dx * dz * Ig[2] +
        2.0f * dy * dz * Ig[5];

    float den = expf(-0.5f * score);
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
    } else {
        atomicAdd(density_sum + p, den);
    }
}

__global__ void local_agg_gmm_normalize_feat_kernel(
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

__global__ void local_agg_gmm_feat_forward_kernel(
    const float* __restrict__ density_pair,
    const float* __restrict__ feat,
    const int32_t* __restrict__ idx_pts,
    const int32_t* __restrict__ idx_gs,
    float* __restrict__ feat_wsum,
    int64_t K,
    int C,
    bool sorted_by_point
) {
    int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= K) return;

    int p = idx_pts[k];
    int g = idx_gs[k];
    float den = density_pair[k];

    if (sorted_by_point) {
        unsigned int active_mask = __activemask();
        unsigned int same_p_mask = __match_any_sync(active_mask, p);
        int lane = threadIdx.x & 31;
        int leader = __ffs(static_cast<int>(same_p_mask)) - 1;

        for (int c = 0; c < C; ++c) {
            float contrib = den * feat[g * C + c];
            float contrib_sum = warp_masked_sum(contrib, same_p_mask, lane);
            if (lane == leader) {
                atomicAdd(feat_wsum + p * C + c, contrib_sum);
            }
        }
    } else {
        for (int c = 0; c < C; ++c) {
            atomicAdd(feat_wsum + p * C + c, den * feat[g * C + c]);
        }
    }
}

__global__ void local_agg_gmm_feat_backward_kernel(
    const float* __restrict__ grad_feat,
    const float* __restrict__ density_pair,
    const float* __restrict__ density_sum,
    const float* __restrict__ feat,
    const int32_t* __restrict__ idx_pts,
    const int32_t* __restrict__ idx_gs,
    const float* __restrict__ feat_wsum,
    float* __restrict__ grad_density_pair,
    float* __restrict__ grad_feat_out,
    int64_t K,
    int C,
    float eps,
    bool normalize_feat
) {
    int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= K) return;

    int p = idx_pts[k];
    int g = idx_gs[k];
    float den = density_pair[k];

    const float* grad_feat_p = grad_feat + p * C;
    const float* feat_g = feat + g * C;
    const float* feat_wsum_p = feat_wsum + p * C;
    float* grad_feat_out_g = grad_feat_out + g * C;

    float grad_den = 0.0f;
    if (normalize_feat) {
        float inv_D = 1.0f / (density_sum[p] + eps);
        float weight = den * inv_D;
        for (int c = 0; c < C; ++c) {
            float gp = grad_feat_p[c];
            grad_den += gp * (feat_g[c] - feat_wsum_p[c]);
            atomicAdd(grad_feat_out_g + c, gp * weight);
        }
        grad_density_pair[k] = grad_den * inv_D;
    } else {
        for (int c = 0; c < C; ++c) {
            float gp = grad_feat_p[c];
            grad_den += gp * feat_g[c];
            atomicAdd(grad_feat_out_g + c, gp * den);
        }
        grad_density_pair[k] = grad_den;
    }
}

__global__ void local_agg_gmm_density_backward_kernel(
    const float* __restrict__ grad_density,
    const float* __restrict__ grad_density_pair,
    const float* __restrict__ x,
    const float* __restrict__ m,
    const float* __restrict__ I,
    const int32_t* __restrict__ idx_pts,
    const int32_t* __restrict__ idx_gs,
    const float* __restrict__ density_pair,
    float* __restrict__ grad_m,
    float* __restrict__ grad_I,
    int64_t K,
    bool has_grad_density_pair
) {
    int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= K) return;

    int p = idx_pts[k];
    int g = idx_gs[k];

    float grad_w = grad_density[p];
    if (has_grad_density_pair) {
        grad_w += grad_density_pair[k];
    }
    float grad_exp = grad_w * density_pair[k];

    float dx = x[p * 3 + 0] - m[g * 3 + 0];
    float dy = x[p * 3 + 1] - m[g * 3 + 1];
    float dz = x[p * 3 + 2] - m[g * 3 + 2];

    const float* Ig = I + g * 9;
    float id0 = Ig[0] * dx + Ig[1] * dy + Ig[2] * dz;
    float id1 = Ig[3] * dx + Ig[4] * dy + Ig[5] * dz;
    float id2 = Ig[6] * dx + Ig[7] * dy + Ig[8] * dz;

    atomicAdd(grad_m + g * 3 + 0, grad_exp * id0);
    atomicAdd(grad_m + g * 3 + 1, grad_exp * id1);
    atomicAdd(grad_m + g * 3 + 2, grad_exp * id2);

    float outer00 = dx * dx;
    float outer01 = dx * dy;
    float outer02 = dx * dz;
    float outer10 = dy * dx;
    float outer11 = dy * dy;
    float outer12 = dy * dz;
    float outer20 = dz * dx;
    float outer21 = dz * dy;
    float outer22 = dz * dz;

    float coeff = -0.5f * grad_exp;
    atomicAdd(grad_I + g * 9 + 0, coeff * outer00);
    atomicAdd(grad_I + g * 9 + 1, coeff * outer01);
    atomicAdd(grad_I + g * 9 + 2, coeff * outer02);
    atomicAdd(grad_I + g * 9 + 3, coeff * outer10);
    atomicAdd(grad_I + g * 9 + 4, coeff * outer11);
    atomicAdd(grad_I + g * 9 + 5, coeff * outer12);
    atomicAdd(grad_I + g * 9 + 6, coeff * outer20);
    atomicAdd(grad_I + g * 9 + 7, coeff * outer21);
    atomicAdd(grad_I + g * 9 + 8, coeff * outer22);
}

__global__ void local_agg_gmm_backward_kernel(
    const float* __restrict__ grad_density,
    const float* __restrict__ grad_feat,
    const float* __restrict__ x,
    const float* __restrict__ m,
    const float* __restrict__ I,
    const float* __restrict__ feat,
    const int32_t* __restrict__ idx_pts,
    const int32_t* __restrict__ idx_gs,
    const float* __restrict__ density_pair,
    const float* __restrict__ density_sum,
    const float* __restrict__ feat_wsum,
    float* __restrict__ grad_feat_out,
    float* __restrict__ grad_m,
    float* __restrict__ grad_I,
    int64_t K,
    int C,
    float eps,
    bool normalize_feat
) {
    int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= K) return;

    int p = idx_pts[k];
    int g = idx_gs[k];

    float den = density_pair[k];

    const float* grad_feat_p = grad_feat + p * C;
    const float* feat_g = feat + g * C;
    const float* feat_wsum_p = feat_wsum + p * C;
    float* grad_feat_out_g = grad_feat_out + g * C;

    float dot_term = 0.0f;
    if (normalize_feat) {
        float inv_D = 1.0f / (density_sum[p] + eps);
        float den_over_D = den * inv_D;
        for (int c = 0; c < C; ++c) {
            float gp = grad_feat_p[c];
            float diff = feat_g[c] - feat_wsum_p[c];
            dot_term += gp * diff;

            atomicAdd(grad_feat_out_g + c, gp * den_over_D);
        }
        dot_term *= den_over_D;
    } else {
        for (int c = 0; c < C; ++c) {
            float gp = grad_feat_p[c];
            dot_term += gp * feat_g[c];

            atomicAdd(grad_feat_out_g + c, gp * den);
        }
        dot_term *= den;
    }
    float grad_exp = grad_density[p] * den + dot_term;

    float dx = x[p * 3 + 0] - m[g * 3 + 0];
    float dy = x[p * 3 + 1] - m[g * 3 + 1];
    float dz = x[p * 3 + 2] - m[g * 3 + 2];

    const float* Ig = I + g * 9;
    float id0 = Ig[0] * dx + Ig[1] * dy + Ig[2] * dz;
    float id1 = Ig[3] * dx + Ig[4] * dy + Ig[5] * dz;
    float id2 = Ig[6] * dx + Ig[7] * dy + Ig[8] * dz;

    atomicAdd(grad_m + g * 3 + 0, grad_exp * id0);
    atomicAdd(grad_m + g * 3 + 1, grad_exp * id1);
    atomicAdd(grad_m + g * 3 + 2, grad_exp * id2);

    float outer00 = dx * dx;
    float outer01 = dx * dy;
    float outer02 = dx * dz;
    float outer10 = dy * dx;
    float outer11 = dy * dy;
    float outer12 = dy * dz;
    float outer20 = dz * dx;
    float outer21 = dz * dy;
    float outer22 = dz * dz;

    float coeff = -0.5f * grad_exp;
    atomicAdd(grad_I + g * 9 + 0, coeff * outer00);
    atomicAdd(grad_I + g * 9 + 1, coeff * outer01);
    atomicAdd(grad_I + g * 9 + 2, coeff * outer02);
    atomicAdd(grad_I + g * 9 + 3, coeff * outer10);
    atomicAdd(grad_I + g * 9 + 4, coeff * outer11);
    atomicAdd(grad_I + g * 9 + 5, coeff * outer12);
    atomicAdd(grad_I + g * 9 + 6, coeff * outer20);
    atomicAdd(grad_I + g * 9 + 7, coeff * outer21);
    atomicAdd(grad_I + g * 9 + 8, coeff * outer22);
}

__global__ void local_agg_gmm_backward_infer_kernel(
    const float* __restrict__ grad_density,
    const float* __restrict__ grad_feat,
    const float* __restrict__ x,
    const float* __restrict__ m,
    const float* __restrict__ I,
    const float* __restrict__ feat,
    const int32_t* __restrict__ idx_pts,
    const int32_t* __restrict__ idx_gs,
    const float* __restrict__ density_sum,
    const float* __restrict__ feat_wsum,
    float* __restrict__ grad_feat_out,
    float* __restrict__ grad_m,
    float* __restrict__ grad_I,
    int64_t K,
    int C,
    float eps,
    bool normalize_feat
) {
    int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= K) return;

    int p = idx_pts[k];
    int g = idx_gs[k];

    float dx = x[p * 3 + 0] - m[g * 3 + 0];
    float dy = x[p * 3 + 1] - m[g * 3 + 1];
    float dz = x[p * 3 + 2] - m[g * 3 + 2];

    const float* Ig = I + g * 9;
    float score =
        dx * dx * Ig[0] +
        dy * dy * Ig[4] +
        dz * dz * Ig[8] +
        2.0f * dx * dy * Ig[1] +
        2.0f * dx * dz * Ig[2] +
        2.0f * dy * dz * Ig[5];

    float den = expf(-0.5f * score);

    const float* grad_feat_p = grad_feat + p * C;
    const float* feat_g = feat + g * C;
    const float* feat_wsum_p = feat_wsum + p * C;
    float* grad_feat_out_g = grad_feat_out + g * C;

    float dot_term = 0.0f;
    if (normalize_feat) {
        float inv_D = 1.0f / (density_sum[p] + eps);
        float den_over_D = den * inv_D;
        for (int c = 0; c < C; ++c) {
            float gp = grad_feat_p[c];
            float diff = feat_g[c] - feat_wsum_p[c];
            dot_term += gp * diff;

            atomicAdd(grad_feat_out_g + c, gp * den_over_D);
        }
        dot_term *= den_over_D;
    } else {
        for (int c = 0; c < C; ++c) {
            float gp = grad_feat_p[c];
            dot_term += gp * feat_g[c];

            atomicAdd(grad_feat_out_g + c, gp * den);
        }
        dot_term *= den;
    }
    float grad_exp = grad_density[p] * den + dot_term;

    float id0 = Ig[0] * dx + Ig[1] * dy + Ig[2] * dz;
    float id1 = Ig[3] * dx + Ig[4] * dy + Ig[5] * dz;
    float id2 = Ig[6] * dx + Ig[7] * dy + Ig[8] * dz;

    atomicAdd(grad_m + g * 3 + 0, grad_exp * id0);
    atomicAdd(grad_m + g * 3 + 1, grad_exp * id1);
    atomicAdd(grad_m + g * 3 + 2, grad_exp * id2);

    float outer00 = dx * dx;
    float outer01 = dx * dy;
    float outer02 = dx * dz;
    float outer10 = dy * dx;
    float outer11 = dy * dy;
    float outer12 = dy * dz;
    float outer20 = dz * dx;
    float outer21 = dz * dy;
    float outer22 = dz * dz;

    float coeff = -0.5f * grad_exp;
    atomicAdd(grad_I + g * 9 + 0, coeff * outer00);
    atomicAdd(grad_I + g * 9 + 1, coeff * outer01);
    atomicAdd(grad_I + g * 9 + 2, coeff * outer02);
    atomicAdd(grad_I + g * 9 + 3, coeff * outer10);
    atomicAdd(grad_I + g * 9 + 4, coeff * outer11);
    atomicAdd(grad_I + g * 9 + 5, coeff * outer12);
    atomicAdd(grad_I + g * 9 + 6, coeff * outer20);
    atomicAdd(grad_I + g * 9 + 7, coeff * outer21);
    atomicAdd(grad_I + g * 9 + 8, coeff * outer22);
}

} // namespace

std::vector<torch::Tensor> local_agg_gmm_forward_cuda(
    torch::Tensor x,
    torch::Tensor m,
    torch::Tensor I,
    torch::Tensor feat,
    torch::Tensor idx_pts,
    torch::Tensor idx_gs,
    float eps,
    bool sorted_by_point,
    bool normalize_feat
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
        local_agg_gmm_forward_kernel<<<blocks, threads>>>(
            x.data_ptr<float>(),
            m.data_ptr<float>(),
            I.data_ptr<float>(),
            feat.data_ptr<float>(),
            idx_pts.data_ptr<int32_t>(),
            idx_gs.data_ptr<int32_t>(),
            density_pair.data_ptr<float>(),
            density_sum.data_ptr<float>(),
            feat_wsum.data_ptr<float>(),
            K,
            C,
            sorted_by_point
        );
    }

    if (normalize_feat && P > 0 && C > 0) {
        const int threads = 256;
        const int total = static_cast<int>(P * static_cast<int64_t>(C));
        const int blocks = (total + threads - 1) / threads;
        local_agg_gmm_normalize_feat_kernel<<<blocks, threads>>>(
            density_sum.data_ptr<float>(),
            feat_wsum.data_ptr<float>(),
            static_cast<int>(P),
            C,
            eps
        );
    }

    return {density_sum, feat_wsum, density_pair};
}

std::vector<torch::Tensor> local_agg_gmm_density_forward_cuda(
    torch::Tensor x,
    torch::Tensor m,
    torch::Tensor I,
    torch::Tensor idx_pts,
    torch::Tensor idx_gs,
    bool sorted_by_point
) {
    auto opts = x.options();
    int64_t P = x.size(0);
    int64_t K = idx_pts.size(0);

    auto density_sum = torch::zeros({P}, opts);
    auto density_pair = torch::zeros({K}, opts);

    if (K > 0) {
        const int threads = 256;
        const int blocks = static_cast<int>((K + threads - 1) / threads);
        local_agg_gmm_density_forward_kernel<<<blocks, threads>>>(
            x.data_ptr<float>(),
            m.data_ptr<float>(),
            I.data_ptr<float>(),
            idx_pts.data_ptr<int32_t>(),
            idx_gs.data_ptr<int32_t>(),
            density_pair.data_ptr<float>(),
            density_sum.data_ptr<float>(),
            K,
            sorted_by_point
        );
    }

    return {density_sum, density_pair};
}

std::vector<torch::Tensor> local_agg_gmm_feat_forward_cuda(
    torch::Tensor density_pair,
    torch::Tensor density_sum,
    torch::Tensor feat,
    torch::Tensor idx_pts,
    torch::Tensor idx_gs,
    float eps,
    bool normalize_feat,
    bool sorted_by_point
) {
    auto opts = feat.options();
    int64_t P = density_sum.size(0);
    int C = static_cast<int>(feat.size(1));
    int64_t K = idx_pts.size(0);

    auto feat_wsum = torch::zeros({P, C}, opts);

    if (K > 0) {
        const int threads = 256;
        const int blocks = static_cast<int>((K + threads - 1) / threads);
        local_agg_gmm_feat_forward_kernel<<<blocks, threads>>>(
            density_pair.data_ptr<float>(),
            feat.data_ptr<float>(),
            idx_pts.data_ptr<int32_t>(),
            idx_gs.data_ptr<int32_t>(),
            feat_wsum.data_ptr<float>(),
            K,
            C,
            sorted_by_point
        );
    }

    if (normalize_feat && P > 0 && C > 0) {
        const int threads = 256;
        const int total = static_cast<int>(P * static_cast<int64_t>(C));
        const int blocks = (total + threads - 1) / threads;
        local_agg_gmm_normalize_feat_kernel<<<blocks, threads>>>(
            density_sum.data_ptr<float>(),
            feat_wsum.data_ptr<float>(),
            static_cast<int>(P),
            C,
            eps
        );
    }

    return {feat_wsum};
}

std::vector<torch::Tensor> local_agg_gmm_forward_infer_cuda(
    torch::Tensor x,
    torch::Tensor m,
    torch::Tensor I,
    torch::Tensor feat,
    torch::Tensor idx_pts,
    torch::Tensor idx_gs,
    float eps,
    bool sorted_by_point,
    bool normalize_feat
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
        local_agg_gmm_forward_infer_kernel<<<blocks, threads>>>(
            x.data_ptr<float>(),
            m.data_ptr<float>(),
            I.data_ptr<float>(),
            feat.data_ptr<float>(),
            idx_pts.data_ptr<int32_t>(),
            idx_gs.data_ptr<int32_t>(),
            density_sum.data_ptr<float>(),
            feat_wsum.data_ptr<float>(),
            K,
            C,
            sorted_by_point
        );
    }

    if (normalize_feat && P > 0 && C > 0) {
        const int threads = 256;
        const int total = static_cast<int>(P * static_cast<int64_t>(C));
        const int blocks = (total + threads - 1) / threads;
        local_agg_gmm_normalize_feat_kernel<<<blocks, threads>>>(
            density_sum.data_ptr<float>(),
            feat_wsum.data_ptr<float>(),
            static_cast<int>(P),
            C,
            eps
        );
    }

    return {density_sum, feat_wsum};
}

std::vector<torch::Tensor> local_agg_gmm_density_backward_cuda(
    torch::Tensor grad_density,
    torch::Tensor grad_density_pair,
    torch::Tensor x,
    torch::Tensor m,
    torch::Tensor I,
    torch::Tensor idx_pts,
    torch::Tensor idx_gs,
    torch::Tensor density_pair,
    bool has_grad_density_pair
) {
    auto grad_m = torch::zeros_like(m);
    auto grad_I = torch::zeros_like(I);

    int64_t K = idx_pts.size(0);

    if (K > 0) {
        const int threads = 256;
        const int blocks = static_cast<int>((K + threads - 1) / threads);
        local_agg_gmm_density_backward_kernel<<<blocks, threads>>>(
            grad_density.data_ptr<float>(),
            grad_density_pair.data_ptr<float>(),
            x.data_ptr<float>(),
            m.data_ptr<float>(),
            I.data_ptr<float>(),
            idx_pts.data_ptr<int32_t>(),
            idx_gs.data_ptr<int32_t>(),
            density_pair.data_ptr<float>(),
            grad_m.data_ptr<float>(),
            grad_I.data_ptr<float>(),
            K,
            has_grad_density_pair
        );
    }

    return {grad_m, grad_I};
}

std::vector<torch::Tensor> local_agg_gmm_feat_backward_cuda(
    torch::Tensor grad_feat,
    torch::Tensor density_pair,
    torch::Tensor density_sum,
    torch::Tensor feat,
    torch::Tensor idx_pts,
    torch::Tensor idx_gs,
    torch::Tensor feat_wsum,
    float eps,
    bool normalize_feat
) {
    auto grad_density_pair = torch::zeros_like(density_pair);
    auto grad_feat_out = torch::zeros_like(feat);

    int64_t K = idx_pts.size(0);
    int C = static_cast<int>(feat.size(1));

    if (K > 0) {
        const int threads = 256;
        const int blocks = static_cast<int>((K + threads - 1) / threads);
        local_agg_gmm_feat_backward_kernel<<<blocks, threads>>>(
            grad_feat.data_ptr<float>(),
            density_pair.data_ptr<float>(),
            density_sum.data_ptr<float>(),
            feat.data_ptr<float>(),
            idx_pts.data_ptr<int32_t>(),
            idx_gs.data_ptr<int32_t>(),
            feat_wsum.data_ptr<float>(),
            grad_density_pair.data_ptr<float>(),
            grad_feat_out.data_ptr<float>(),
            K,
            C,
            eps,
            normalize_feat
        );
    }

    return {grad_density_pair, grad_feat_out};
}

std::vector<torch::Tensor> local_agg_gmm_backward_cuda(
    torch::Tensor grad_density,
    torch::Tensor grad_feat,
    torch::Tensor x,
    torch::Tensor m,
    torch::Tensor I,
    torch::Tensor feat,
    torch::Tensor idx_pts,
    torch::Tensor idx_gs,
    torch::Tensor density_pair,
    torch::Tensor density_sum,
    torch::Tensor feat_wsum,
    float eps,
    bool normalize_feat
) {
    auto grad_m = torch::zeros_like(m);
    auto grad_I = torch::zeros_like(I);
    auto grad_feat_out = torch::zeros_like(feat);

    int64_t K = idx_pts.size(0);
    int C = static_cast<int>(feat.size(1));

    if (K > 0) {
        const int threads = 256;
        const int blocks = static_cast<int>((K + threads - 1) / threads);
        local_agg_gmm_backward_kernel<<<blocks, threads>>>(
            grad_density.data_ptr<float>(),
            grad_feat.data_ptr<float>(),
            x.data_ptr<float>(),
            m.data_ptr<float>(),
            I.data_ptr<float>(),
            feat.data_ptr<float>(),
            idx_pts.data_ptr<int32_t>(),
            idx_gs.data_ptr<int32_t>(),
            density_pair.data_ptr<float>(),
            density_sum.data_ptr<float>(),
            feat_wsum.data_ptr<float>(),
            grad_feat_out.data_ptr<float>(),
            grad_m.data_ptr<float>(),
            grad_I.data_ptr<float>(),
            K,
            C,
            eps,
            normalize_feat
        );
    }

    return {grad_m, grad_I, grad_feat_out};
}

std::vector<torch::Tensor> local_agg_gmm_backward_infer_cuda(
    torch::Tensor grad_density,
    torch::Tensor grad_feat,
    torch::Tensor x,
    torch::Tensor m,
    torch::Tensor I,
    torch::Tensor feat,
    torch::Tensor idx_pts,
    torch::Tensor idx_gs,
    torch::Tensor density_sum,
    torch::Tensor feat_wsum,
    float eps,
    bool normalize_feat
) {
    auto grad_m = torch::zeros_like(m);
    auto grad_I = torch::zeros_like(I);
    auto grad_feat_out = torch::zeros_like(feat);

    int64_t K = idx_pts.size(0);
    int C = static_cast<int>(feat.size(1));

    if (K > 0) {
        const int threads = 256;
        const int blocks = static_cast<int>((K + threads - 1) / threads);
        local_agg_gmm_backward_infer_kernel<<<blocks, threads>>>(
            grad_density.data_ptr<float>(),
            grad_feat.data_ptr<float>(),
            x.data_ptr<float>(),
            m.data_ptr<float>(),
            I.data_ptr<float>(),
            feat.data_ptr<float>(),
            idx_pts.data_ptr<int32_t>(),
            idx_gs.data_ptr<int32_t>(),
            density_sum.data_ptr<float>(),
            feat_wsum.data_ptr<float>(),
            grad_feat_out.data_ptr<float>(),
            grad_m.data_ptr<float>(),
            grad_I.data_ptr<float>(),
            K,
            C,
            eps,
            normalize_feat
        );
    }

    return {grad_m, grad_I, grad_feat_out};
}
