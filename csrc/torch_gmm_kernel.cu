#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>
#include <limits>

template <bool upper_bound>
__device__ __forceinline__ int binary_search_bound_readonly(
    const float* __restrict__ sorted_points,
    float value,
    int P
) {
    int l = 0;
    int r = P;
    while (l < r) {
        int mid = l + ((r - l) >> 1);
        float mid_val = __ldg(sorted_points + mid);
        if constexpr (upper_bound) {
            if (mid_val <= value) {
                l = mid + 1;
            } else {
                r = mid;
            }
        } else {
            if (mid_val < value) {
                l = mid + 1;
            } else {
                r = mid;
            }
        }
    }
    return l;
}

// CUDA kernel for counting pairs in 1D
__global__ void find_pairs_1D_count_kernel(
    const float* __restrict__ sorted_points,
    const int32_t* __restrict__ sort_indices,
    const float* __restrict__ means,
    const float* __restrict__ stds,
    int32_t* __restrict__ counts,
    int P,
    int M
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    
    float mean = means[i];
    float std = stds[i];
    float left = mean - std;
    float right = mean + std;
    
    int start = binary_search_bound_readonly<false>(sorted_points, left, P);
    int end = binary_search_bound_readonly<true>(sorted_points, right, P);
    
    counts[i] = end - start;
}

// CUDA kernel for filling pairs in 1D
__global__ void find_pairs_1D_fill_kernel(
    const float* __restrict__ sorted_points,
    const int32_t* __restrict__ sort_indices,
    const float* __restrict__ means,
    const float* __restrict__ stds,
    const int32_t* __restrict__ offsets,
    int32_t* __restrict__ idx_pts,
    int32_t* __restrict__ idx_k,
    int P,
    int M
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    
    float mean = means[i];
    float std = stds[i];
    float left = mean - std;
    float right = mean + std;
    
    int start = binary_search_bound_readonly<false>(sorted_points, left, P);
    int end = binary_search_bound_readonly<true>(sorted_points, right, P);
    
    int32_t offset = offsets[i];
    for (int j = start; j < end; j++) {
        int32_t pos = offset + (j - start);
        idx_pts[pos] = sort_indices[j];
        idx_k[pos] = i;
    }
}

// CUDA kernel for counting pairs in 3D with optional Mahalanobis filter
__global__ void find_pairs_3D_count_kernel(
    const float* __restrict__ sorted_points,
    const int32_t* __restrict__ sort_indices,
    const float* __restrict__ data3D,
    const float* __restrict__ means1D,
    const float* __restrict__ stds1D,
    const float* __restrict__ means3D,
    const float* __restrict__ iCovs,
    int32_t* __restrict__ counts,
    int P,
    int M,
    int dim0,
    int dim1,
    int dim2,
    float num_sigma,
    bool mahal_filter
) {
    int i = blockIdx.x;
    int tid = threadIdx.x;
    if (i >= M) return;
    
    // Stage 1: Binary search on dim0
    float mean0 = means1D[i * 3 + dim0];
    float std0 = stds1D[i * 3 + dim0];
    float left = mean0 - std0 * num_sigma;
    float right = mean0 + std0 * num_sigma;
    
    int start = binary_search_bound_readonly<false>(sorted_points, left, P);
    int end = binary_search_bound_readonly<true>(sorted_points, right, P);
    
    // Preload symmetric inverse covariance entries if needed
    float I00 = 0.0f, I11 = 0.0f, I22 = 0.0f;
    float I01 = 0.0f, I02 = 0.0f, I12 = 0.0f;
    
    if (mahal_filter) {
        const float* icov = &iCovs[i * 9];
        I00 = icov[0];
        I11 = icov[4];
        I22 = icov[8];
        I01 = icov[1];
        I02 = icov[2];
        I12 = icov[5];
    }
    
    float mean1 = means1D[i * 3 + dim1];
    float std1 = stds1D[i * 3 + dim1];
    float mean2 = means1D[i * 3 + dim2];
    float std2 = stds1D[i * 3 + dim2];
    float std1_ns = std1 * num_sigma;
    float std2_ns = std2 * num_sigma;
    
    float mean3D_x = 0.0f;
    float mean3D_y = 0.0f;
    float mean3D_z = 0.0f;
    if (mahal_filter) {
        mean3D_x = means3D[i * 3 + 0];
        mean3D_y = means3D[i * 3 + 1];
        mean3D_z = means3D[i * 3 + 2];
    }
    
    float threshold_sq = num_sigma * num_sigma;
    
    int local_count = 0;
    for (int j = start + tid; j < end; j += blockDim.x) {
        int pt_idx = sort_indices[j];
        
        // Stage 2: Check dim1
        float val1 = data3D[pt_idx * 3 + dim1];
        if (fabsf(val1 - mean1) > std1_ns) continue;
        
        // Stage 3: Check dim2
        float val2 = data3D[pt_idx * 3 + dim2];
        if (fabsf(val2 - mean2) > std2_ns) continue;
        
        // Stage 4: Mahalanobis distance filter (optional)
        if (mahal_filter) {
            float dx = data3D[pt_idx * 3 + 0] - mean3D_x;
            float dy = data3D[pt_idx * 3 + 1] - mean3D_y;
            float dz = data3D[pt_idx * 3 + 2] - mean3D_z;
            
            float mahal_sq =
                dx * dx * I00 + dy * dy * I11 + dz * dz * I22 +
                2.0f * dx * dy * I01 + 2.0f * dx * dz * I02 + 2.0f * dy * dz * I12;
            
            if (mahal_sq > threshold_sq) continue;
        }
        
        local_count++;
    }

    __shared__ int s_counts[256];
    s_counts[tid] = local_count;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_counts[tid] += s_counts[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        counts[i] = s_counts[0];
    }
}

// CUDA kernel for filling pairs in 3D with optional Mahalanobis filter
__global__ void find_pairs_3D_fill_kernel(
    const float* __restrict__ sorted_points,
    const int32_t* __restrict__ sort_indices,
    const float* __restrict__ data3D,
    const float* __restrict__ means1D,
    const float* __restrict__ stds1D,
    const float* __restrict__ means3D,
    const float* __restrict__ iCovs,
    const int32_t* __restrict__ offsets,
    int32_t* __restrict__ idx_pts,
    int32_t* __restrict__ idx_k,
    int P,
    int M,
    int dim0,
    int dim1,
    int dim2,
    float num_sigma,
    bool mahal_filter
) {
    int i = blockIdx.x;
    int tid = threadIdx.x;
    if (i >= M) return;
    
    // Stage 1: Binary search on dim0
    float mean0 = means1D[i * 3 + dim0];
    float std0 = stds1D[i * 3 + dim0];
    float left = mean0 - std0 * num_sigma;
    float right = mean0 + std0 * num_sigma;
    
    int start = binary_search_bound_readonly<false>(sorted_points, left, P);
    int end = binary_search_bound_readonly<true>(sorted_points, right, P);
    
    // Preload symmetric inverse covariance entries if needed
    float I00 = 0.0f, I11 = 0.0f, I22 = 0.0f;
    float I01 = 0.0f, I02 = 0.0f, I12 = 0.0f;
    
    if (mahal_filter) {
        const float* icov = &iCovs[i * 9];
        I00 = icov[0];
        I11 = icov[4];
        I22 = icov[8];
        I01 = icov[1];
        I02 = icov[2];
        I12 = icov[5];
    }
    
    float mean1 = means1D[i * 3 + dim1];
    float std1 = stds1D[i * 3 + dim1];
    float mean2 = means1D[i * 3 + dim2];
    float std2 = stds1D[i * 3 + dim2];
    float std1_ns = std1 * num_sigma;
    float std2_ns = std2 * num_sigma;
    
    float mean3D_x = 0.0f;
    float mean3D_y = 0.0f;
    float mean3D_z = 0.0f;
    if (mahal_filter) {
        mean3D_x = means3D[i * 3 + 0];
        mean3D_y = means3D[i * 3 + 1];
        mean3D_z = means3D[i * 3 + 2];
    }
    
    float threshold_sq = num_sigma * num_sigma;
    
    int local_count = 0;
    for (int j = start + tid; j < end; j += blockDim.x) {
        int pt_idx = sort_indices[j];
        
        // Stage 2: Check dim1
        float val1 = data3D[pt_idx * 3 + dim1];
        if (fabsf(val1 - mean1) > std1_ns) continue;
        
        // Stage 3: Check dim2
        float val2 = data3D[pt_idx * 3 + dim2];
        if (fabsf(val2 - mean2) > std2_ns) continue;
        
        // Stage 4: Mahalanobis distance filter (optional)
        if (mahal_filter) {
            float dx = data3D[pt_idx * 3 + 0] - mean3D_x;
            float dy = data3D[pt_idx * 3 + 1] - mean3D_y;
            float dz = data3D[pt_idx * 3 + 2] - mean3D_z;
            
            float mahal_sq =
                dx * dx * I00 + dy * dy * I11 + dz * dz * I22 +
                2.0f * dx * dy * I01 + 2.0f * dx * dz * I02 + 2.0f * dy * dz * I12;
            
            if (mahal_sq > threshold_sq) continue;
        }
        
        local_count++;
    }

    __shared__ int s_counts[256];
    s_counts[tid] = local_count;
    __syncthreads();

    for (int stride = 1; stride < blockDim.x; stride <<= 1) {
        int val = (tid >= stride) ? s_counts[tid - stride] : 0;
        __syncthreads();
        s_counts[tid] += val;
        __syncthreads();
    }

    int thread_base = s_counts[tid] - local_count;
    int32_t offset = offsets[i];
    int local_pos = 0;

    for (int j = start + tid; j < end; j += blockDim.x) {
        int pt_idx = sort_indices[j];

        // Stage 2: Check dim1
        float val1 = data3D[pt_idx * 3 + dim1];
        if (fabsf(val1 - mean1) > std1_ns) continue;

        // Stage 3: Check dim2
        float val2 = data3D[pt_idx * 3 + dim2];
        if (fabsf(val2 - mean2) > std2_ns) continue;

        // Stage 4: Mahalanobis distance filter (optional)
        if (mahal_filter) {
            float dx = data3D[pt_idx * 3 + 0] - mean3D_x;
            float dy = data3D[pt_idx * 3 + 1] - mean3D_y;
            float dz = data3D[pt_idx * 3 + 2] - mean3D_z;

            float mahal_sq =
                dx * dx * I00 + dy * dy * I11 + dz * dz * I22 +
                2.0f * dx * dy * I01 + 2.0f * dx * dz * I02 + 2.0f * dy * dz * I12;

            if (mahal_sq > threshold_sq) continue;
        }

        int32_t out_pos = offset + thread_base + local_pos;
        idx_pts[out_pos] = pt_idx;
        idx_k[out_pos] = i;
        local_pos++;
    }
}

// C++ launcher for find_pairs_1D
std::vector<torch::Tensor> find_pairs_1D_cuda(
    torch::Tensor points,
    torch::Tensor means,
    torch::Tensor stds
) {
    auto device = points.device();
    int P = points.size(0);
    int M = means.size(0);
    
    // Sort points
    auto sorted_result = torch::sort(points);
    auto sorted_points = std::get<0>(sorted_result);
    auto sort_indices = std::get<1>(sorted_result).to(torch::kInt32);
    
    // Allocate counts
    auto counts = torch::zeros({M}, torch::TensorOptions().dtype(torch::kInt32).device(device));
    
    // Launch count kernel
    const int threads = 256;
    const int blocks = (M + threads - 1) / threads;
    
    find_pairs_1D_count_kernel<<<blocks, threads>>>(
        sorted_points.data_ptr<float>(),
        sort_indices.data_ptr<int32_t>(),
        means.data_ptr<float>(),
        stds.data_ptr<float>(),
        counts.data_ptr<int32_t>(),
        P, M
    );
    
    // Compute offsets via prefix sum
    auto offsets = torch::zeros({M}, torch::TensorOptions().dtype(torch::kInt32).device(device));
    if (M > 0) {
        offsets = (counts.cumsum(0) - counts).to(torch::kInt32);
    }
    
    int64_t total_pairs = counts.sum().item<int64_t>();
    TORCH_CHECK(total_pairs <= std::numeric_limits<int32_t>::max(),
                "total_pairs exceeds int32 range");
    
    if (total_pairs == 0) {
        auto empty_int = torch::empty({0}, torch::TensorOptions().dtype(torch::kInt32).device(device));
        return {empty_int.clone(), empty_int.clone()};
    }
    
    // Allocate output
    auto idx_pts = torch::empty({total_pairs}, torch::TensorOptions().dtype(torch::kInt32).device(device));
    auto idx_k = torch::empty({total_pairs}, torch::TensorOptions().dtype(torch::kInt32).device(device));
    
    // Launch fill kernel
    find_pairs_1D_fill_kernel<<<blocks, threads>>>(
        sorted_points.data_ptr<float>(),
        sort_indices.data_ptr<int32_t>(),
        means.data_ptr<float>(),
        stds.data_ptr<float>(),
        offsets.data_ptr<int32_t>(),
        idx_pts.data_ptr<int32_t>(),
        idx_k.data_ptr<int32_t>(),
        P, M
    );
    
    return {idx_pts, idx_k};
}

// C++ launcher for find_pairs_3D
std::vector<torch::Tensor> find_pairs_3D_cuda(
    torch::Tensor data1D,
    torch::Tensor means1D,
    torch::Tensor stds1D,
    torch::Tensor data3D,
    torch::Tensor means3D,
    torch::Tensor iCovs,
    int dim0,
    int dim1,
    int dim2,
    float num_sigma,
    bool mahal_filter
) {
    auto device = data1D.device();
    int P = data1D.size(0);
    int M = means3D.size(0);  // Use means3D which is [M, 3]
    
    // Sort points along dim0
    auto sorted_result = torch::sort(data1D);
    auto sorted_points = std::get<0>(sorted_result);
    auto sort_indices = std::get<1>(sorted_result).to(torch::kInt32);
    
    // Allocate counts
    auto counts = torch::zeros({M}, torch::TensorOptions().dtype(torch::kInt32).device(device));
    
    // Launch count kernel
    const int threads = 256;
    const int blocks = M;
    const float* icov_ptr = iCovs.numel() > 0 ? iCovs.data_ptr<float>() : nullptr;
    
    find_pairs_3D_count_kernel<<<blocks, threads>>>(
        sorted_points.data_ptr<float>(),
        sort_indices.data_ptr<int32_t>(),
        data3D.data_ptr<float>(),
        means1D.data_ptr<float>(),
        stds1D.data_ptr<float>(),
        means3D.data_ptr<float>(),
        icov_ptr,
        counts.data_ptr<int32_t>(),
        P, M, dim0, dim1, dim2, num_sigma, mahal_filter
    );
    
    // Compute offsets via prefix sum
    auto offsets = torch::zeros({M}, torch::TensorOptions().dtype(torch::kInt32).device(device));
    if (M > 0) {
        offsets = (counts.cumsum(0) - counts).to(torch::kInt32);
    }
    
    int64_t total_pairs = counts.sum().item<int64_t>();
    TORCH_CHECK(total_pairs <= std::numeric_limits<int32_t>::max(),
                "total_pairs exceeds int32 range");
    
    if (total_pairs == 0) {
        auto empty_int = torch::empty({0}, torch::TensorOptions().dtype(torch::kInt32).device(device));
        return {empty_int.clone(), empty_int.clone()};
    }
    
    // Allocate output
    auto idx_pts = torch::empty({total_pairs}, torch::TensorOptions().dtype(torch::kInt32).device(device));
    auto idx_k = torch::empty({total_pairs}, torch::TensorOptions().dtype(torch::kInt32).device(device));
    
    // Launch fill kernel
    find_pairs_3D_fill_kernel<<<blocks, threads>>>(
        sorted_points.data_ptr<float>(),
        sort_indices.data_ptr<int32_t>(),
        data3D.data_ptr<float>(),
        means1D.data_ptr<float>(),
        stds1D.data_ptr<float>(),
        means3D.data_ptr<float>(),
        icov_ptr,
        offsets.data_ptr<int32_t>(),
        idx_pts.data_ptr<int32_t>(),
        idx_k.data_ptr<int32_t>(),
        P, M, dim0, dim1, dim2, num_sigma, mahal_filter
    );
    
    return {idx_pts, idx_k};
}
