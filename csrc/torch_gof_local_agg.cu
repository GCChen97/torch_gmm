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

__global__ void occupancy_accumulate_kernel(
    const float* __restrict__ kernel_pair,
    const int32_t* __restrict__ idx_pts,
    float* __restrict__ log_nonzero,
    int32_t* __restrict__ zero_count,
    int64_t K,
    bool sorted_by_point
) {
    int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= K) return;
    int p = idx_pts[k];
    float kernel = kernel_pair[k];
    bool zero = kernel >= 1.0f;
    float log_q = zero ? 0.0f : log1pf(-kernel);

    if (zero) atomicAdd(zero_count + p, 1);
    if (sorted_by_point) {
        unsigned int mask = __match_any_sync(__activemask(), p);
        int lane = threadIdx.x & 31;
        int leader = __ffs(static_cast<int>(mask)) - 1;
        float sum = warp_masked_sum(log_q, mask, lane);
        if (lane == leader) atomicAdd(log_nonzero + p, sum);
    } else {
        atomicAdd(log_nonzero + p, log_q);
    }
}

__global__ void occupancy_finalize_kernel(
    const float* __restrict__ log_nonzero,
    const int32_t* __restrict__ zero_count,
    float* __restrict__ occupancy,
    int P
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= P) return;
    occupancy[p] = zero_count[p] ? 1.0f : -expm1f(log_nonzero[p]);
}

__global__ void occupancy_backward_kernel(
    const float* __restrict__ grad_occupancy,
    const float* __restrict__ kernel_pair,
    const int32_t* __restrict__ idx_pts,
    const float* __restrict__ log_nonzero,
    const int32_t* __restrict__ zero_count,
    float* __restrict__ grad_kernel_pair,
    int64_t K
) {
    int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= K) return;
    int p = idx_pts[k];
    float kernel = kernel_pair[k];
    int zeros = zero_count[p];
    float excluded = 0.0f;
    if (zeros == 0) {
        excluded = expf(log_nonzero[p] - log1pf(-kernel));
    } else if (zeros == 1 && kernel == 1.0f) {
        excluded = expf(log_nonzero[p]);
    }
    grad_kernel_pair[k] = grad_occupancy[p] * excluded;
}

__global__ void weight_backward_pair_kernel(
    const float* __restrict__ grad_weight,
    const float* __restrict__ kernel_pair,
    const float* __restrict__ opacity,
    const float* __restrict__ factor,
    const float* __restrict__ weight,
    const int32_t* __restrict__ idx_gs,
    float* __restrict__ grad_kernel,
    float* __restrict__ grad_opacity,
    float* __restrict__ det_scale,
    int64_t K,
    bool use_pdf
) {
    int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= K) return;
    int g = idx_gs[k];
    float grad = grad_weight[k];
    float pdf = factor[g];
    grad_kernel[k] = grad * opacity[g] * pdf;
    atomicAdd(grad_opacity + g, grad * kernel_pair[k] * pdf);
    if (use_pdf) atomicAdd(det_scale + g, grad * weight[k]);
}

__global__ void weight_backward_info_kernel(
    const float* __restrict__ I,
    const float* __restrict__ det_scale,
    float* __restrict__ grad_I,
    int G
) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= G) return;
    const float* a = I + 9 * g;
    float c00 = a[4] * a[8] - a[5] * a[7];
    float c01 = a[5] * a[6] - a[3] * a[8];
    float c02 = a[3] * a[7] - a[4] * a[6];
    float c10 = a[2] * a[7] - a[1] * a[8];
    float c11 = a[0] * a[8] - a[2] * a[6];
    float c12 = a[1] * a[6] - a[0] * a[7];
    float c20 = a[1] * a[5] - a[2] * a[4];
    float c21 = a[2] * a[3] - a[0] * a[5];
    float c22 = a[0] * a[4] - a[1] * a[3];
    float scale = 0.5f * det_scale[g] / (a[0] * c00 + a[1] * c01 + a[2] * c02);
    float* out = grad_I + 9 * g;
    out[0] = scale * c00;
    out[1] = scale * c01;
    out[2] = scale * c02;
    out[3] = scale * c10;
    out[4] = scale * c11;
    out[5] = scale * c12;
    out[6] = scale * c20;
    out[7] = scale * c21;
    out[8] = scale * c22;
}

__global__ void weight_factor_kernel(
    const float* __restrict__ I,
    float* __restrict__ factor,
    int G,
    bool use_pdf,
    float constant_factor
) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= G) return;
    if (!use_pdf) {
        factor[g] = constant_factor;
        return;
    }
    const float* a = I + 9 * g;
    float det = a[0] * (a[4] * a[8] - a[5] * a[7])
              + a[1] * (a[5] * a[6] - a[3] * a[8])
              + a[2] * (a[3] * a[7] - a[4] * a[6]);
    factor[g] = powf(2.0f * 3.14159265358979323846f, -1.5f) * sqrtf(det);
}

__global__ void weight_forward_pair_kernel(
    const float* __restrict__ kernel_pair,
    const float* __restrict__ opacity,
    const float* __restrict__ factor,
    const int32_t* __restrict__ idx_pts,
    const int32_t* __restrict__ idx_gs,
    float* __restrict__ weight_pair,
    float* __restrict__ weight_sum,
    int64_t K,
    bool sorted_by_point
) {
    int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= K) return;
    int p = idx_pts[k];
    int g = idx_gs[k];
    float weight = kernel_pair[k] * opacity[g] * factor[g];
    weight_pair[k] = weight;
    if (sorted_by_point) {
        unsigned int mask = __match_any_sync(__activemask(), p);
        int lane = threadIdx.x & 31;
        float sum = warp_masked_sum(weight, mask, lane);
        if (lane == __ffs(static_cast<int>(mask)) - 1) atomicAdd(weight_sum + p, sum);
    } else {
        atomicAdd(weight_sum + p, weight);
    }
}

__global__ void weight_finalize_kernel(
    float* __restrict__ weight_sum,
    bool* __restrict__ active,
    int P,
    float min_weight
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= P) return;
    bool valid = weight_sum[p] > min_weight;
    active[p] = valid;
    if (!valid) weight_sum[p] = 1.0f;
}

__global__ void semantic_fallback_forward_kernel(
    const float* __restrict__ semantic,
    const bool* __restrict__ active,
    float* __restrict__ result,
    int64_t total,
    int C
) {
    int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= total) return;
    int p = static_cast<int>(k / C);
    int c = static_cast<int>(k % C);
    result[k] = active[p] ? semantic[k] : (c == C - 1 ? 0.0f : 1.0f / (C - 1));
}

__global__ void semantic_fallback_backward_kernel(
    const float* __restrict__ grad_semantic,
    const bool* __restrict__ active,
    float* __restrict__ grad_result,
    int64_t total,
    int C
) {
    int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= total) return;
    grad_result[k] = active[k / C] ? grad_semantic[k] : 0.0f;
}

} // namespace

std::vector<torch::Tensor> local_agg_gof_occupancy_forward_cuda(
    torch::Tensor kernel_pair,
    torch::Tensor idx_pts,
    int64_t num_points,
    bool sorted_by_point
) {
    auto opts = kernel_pair.options();
    auto log_nonzero = torch::zeros({num_points}, opts);
    auto zero_count = torch::zeros({num_points}, opts.dtype(torch::kInt32));
    auto occupancy = torch::zeros({num_points}, opts);
    int64_t K = kernel_pair.numel();

    if (K > 0) {
        int blocks = static_cast<int>((K + 255) / 256);
        occupancy_accumulate_kernel<<<blocks, 256>>>(
            kernel_pair.data_ptr<float>(), idx_pts.data_ptr<int32_t>(),
            log_nonzero.data_ptr<float>(), zero_count.data_ptr<int32_t>(),
            K, sorted_by_point
        );
    }
    if (num_points > 0) {
        int blocks = static_cast<int>((num_points + 255) / 256);
        occupancy_finalize_kernel<<<blocks, 256>>>(
            log_nonzero.data_ptr<float>(), zero_count.data_ptr<int32_t>(),
            occupancy.data_ptr<float>(), static_cast<int>(num_points)
        );
    }
    return {occupancy, log_nonzero, zero_count};
}

std::vector<torch::Tensor> local_agg_gof_occupancy_backward_cuda(
    torch::Tensor grad_occupancy,
    torch::Tensor kernel_pair,
    torch::Tensor idx_pts,
    torch::Tensor log_nonzero,
    torch::Tensor zero_count
) {
    auto grad_kernel_pair = torch::zeros_like(kernel_pair);
    int64_t K = kernel_pair.numel();
    if (K > 0) {
        int blocks = static_cast<int>((K + 255) / 256);
        occupancy_backward_kernel<<<blocks, 256>>>(
            grad_occupancy.data_ptr<float>(), kernel_pair.data_ptr<float>(),
            idx_pts.data_ptr<int32_t>(), log_nonzero.data_ptr<float>(),
            zero_count.data_ptr<int32_t>(), grad_kernel_pair.data_ptr<float>(), K
        );
    }
    return {grad_kernel_pair};
}

std::vector<torch::Tensor> local_agg_gof_weight_backward_cuda(
    torch::Tensor grad_weight,
    torch::Tensor kernel_pair,
    torch::Tensor I,
    torch::Tensor opacity,
    torch::Tensor idx_gs,
    torch::Tensor factor,
    torch::Tensor weight,
    bool use_pdf
) {
    auto grad_kernel = torch::empty_like(kernel_pair);
    auto grad_opacity = torch::zeros_like(opacity);
    auto grad_I = use_pdf ? torch::zeros_like(I) : torch::empty({0}, I.options());
    auto det_scale = use_pdf ? torch::zeros_like(opacity) : torch::empty({0}, opacity.options());

    int64_t K = kernel_pair.numel();
    if (K > 0) {
        int blocks = static_cast<int>((K + 255) / 256);
        weight_backward_pair_kernel<<<blocks, 256>>>(
            grad_weight.data_ptr<float>(), kernel_pair.data_ptr<float>(),
            opacity.data_ptr<float>(), factor.data_ptr<float>(), weight.data_ptr<float>(),
            idx_gs.data_ptr<int32_t>(), grad_kernel.data_ptr<float>(),
            grad_opacity.data_ptr<float>(),
            use_pdf ? det_scale.data_ptr<float>() : nullptr, K, use_pdf
        );
    }
    if (use_pdf && I.size(0) > 0) {
        int blocks = static_cast<int>((I.size(0) + 255) / 256);
        weight_backward_info_kernel<<<blocks, 256>>>(
            I.data_ptr<float>(), det_scale.data_ptr<float>(), grad_I.data_ptr<float>(),
            static_cast<int>(I.size(0))
        );
    }
    return {grad_kernel, grad_I, grad_opacity};
}

std::vector<torch::Tensor> local_agg_gof_weight_forward_cuda(
    torch::Tensor kernel_pair,
    torch::Tensor I,
    torch::Tensor opacity,
    torch::Tensor idx_pts,
    torch::Tensor idx_gs,
    int64_t num_points,
    bool use_pdf,
    float constant_factor,
    float min_weight,
    bool sorted_by_point
) {
    auto factor = torch::empty_like(opacity);
    auto weight_pair = torch::empty_like(kernel_pair);
    auto safe_sum = torch::zeros({num_points}, kernel_pair.options());
    auto active = torch::empty({num_points}, kernel_pair.options().dtype(torch::kBool));
    int64_t G = opacity.numel();
    int64_t K = kernel_pair.numel();
    if (G > 0) {
        weight_factor_kernel<<<static_cast<int>((G + 255) / 256), 256>>>(
            I.data_ptr<float>(), factor.data_ptr<float>(), static_cast<int>(G),
            use_pdf, constant_factor
        );
    }
    if (K > 0) {
        weight_forward_pair_kernel<<<static_cast<int>((K + 255) / 256), 256>>>(
            kernel_pair.data_ptr<float>(), opacity.data_ptr<float>(), factor.data_ptr<float>(),
            idx_pts.data_ptr<int32_t>(), idx_gs.data_ptr<int32_t>(),
            weight_pair.data_ptr<float>(), safe_sum.data_ptr<float>(), K, sorted_by_point
        );
    }
    if (num_points > 0) {
        weight_finalize_kernel<<<static_cast<int>((num_points + 255) / 256), 256>>>(
            safe_sum.data_ptr<float>(), active.data_ptr<bool>(),
            static_cast<int>(num_points), min_weight
        );
    }
    return {weight_pair, safe_sum, active, factor};
}

torch::Tensor local_agg_gof_semantic_forward_cuda(torch::Tensor semantic, torch::Tensor active) {
    auto result = torch::empty_like(semantic);
    int64_t total = semantic.numel();
    if (total > 0) {
        semantic_fallback_forward_kernel<<<static_cast<int>((total + 255) / 256), 256>>>(
            semantic.data_ptr<float>(), active.data_ptr<bool>(), result.data_ptr<float>(),
            total, static_cast<int>(semantic.size(1))
        );
    }
    return result;
}

torch::Tensor local_agg_gof_semantic_backward_cuda(torch::Tensor grad_semantic, torch::Tensor active) {
    auto grad_result = torch::empty_like(grad_semantic);
    int64_t total = grad_semantic.numel();
    if (total > 0) {
        semantic_fallback_backward_kernel<<<static_cast<int>((total + 255) / 256), 256>>>(
            grad_semantic.data_ptr<float>(), active.data_ptr<bool>(), grad_result.data_ptr<float>(),
            total, static_cast<int>(grad_semantic.size(1))
        );
    }
    return grad_result;
}
