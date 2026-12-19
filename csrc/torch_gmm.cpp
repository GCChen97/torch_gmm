#include <torch/extension.h>
#include <limits>
#include <vector>

// Forward declarations of CUDA functions
std::vector<torch::Tensor> find_pairs_1D_cuda(
    torch::Tensor points,
    torch::Tensor means,
    torch::Tensor stds
);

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
);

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
);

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
);

std::vector<torch::Tensor> local_agg_gmm_density_forward_cuda(
    torch::Tensor x,
    torch::Tensor m,
    torch::Tensor I,
    torch::Tensor idx_pts,
    torch::Tensor idx_gs,
    bool sorted_by_point
);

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
);

std::vector<torch::Tensor> local_agg_gmm_feat_forward_cuda(
    torch::Tensor density_pair,
    torch::Tensor density_sum,
    torch::Tensor feat,
    torch::Tensor idx_pts,
    torch::Tensor idx_gs,
    float eps,
    bool normalize_feat,
    bool sorted_by_point
);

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
);

std::vector<torch::Tensor> local_agg_gof_occupancy_forward_cuda(
    torch::Tensor kernel_pair,
    torch::Tensor idx_pts,
    int64_t num_points,
    bool sorted_by_point
);

std::vector<torch::Tensor> local_agg_gof_occupancy_backward_cuda(
    torch::Tensor grad_occupancy,
    torch::Tensor kernel_pair,
    torch::Tensor idx_pts,
    torch::Tensor log_nonzero,
    torch::Tensor zero_count
);

std::vector<torch::Tensor> local_agg_gof_weight_backward_cuda(
    torch::Tensor grad_weight,
    torch::Tensor kernel_pair,
    torch::Tensor I,
    torch::Tensor opacity,
    torch::Tensor idx_gs,
    torch::Tensor factor,
    torch::Tensor weight,
    bool use_pdf
);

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
);

torch::Tensor local_agg_gof_semantic_forward_cuda(torch::Tensor semantic, torch::Tensor active);
torch::Tensor local_agg_gof_semantic_backward_cuda(torch::Tensor grad_semantic, torch::Tensor active);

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
);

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
);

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
);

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
);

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
);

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
);

// Wrapper functions that check tensor properties
std::vector<torch::Tensor> find_pairs_1D(
    torch::Tensor points,
    torch::Tensor means,
    torch::Tensor stds
) {
    TORCH_CHECK(points.is_cuda(), "points must be a CUDA tensor");
    TORCH_CHECK(means.is_cuda(), "means must be a CUDA tensor");
    TORCH_CHECK(stds.is_cuda(), "stds must be a CUDA tensor");
    TORCH_CHECK(points.dtype() == torch::kFloat32, "points must be float32");
    TORCH_CHECK(means.dtype() == torch::kFloat32, "means must be float32");
    TORCH_CHECK(stds.dtype() == torch::kFloat32, "stds must be float32");
    TORCH_CHECK(points.dim() == 1, "points must be 1D");
    TORCH_CHECK(means.dim() == 1, "means must be 1D");
    TORCH_CHECK(stds.dim() == 1, "stds must be 1D");
    
    return find_pairs_1D_cuda(points, means, stds);
}

std::vector<torch::Tensor> find_pairs_3D(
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
    TORCH_CHECK(data1D.is_cuda(), "data1D must be a CUDA tensor");
    TORCH_CHECK(means1D.is_cuda(), "means1D must be a CUDA tensor");
    TORCH_CHECK(stds1D.is_cuda(), "stds1D must be a CUDA tensor");
    TORCH_CHECK(data3D.is_cuda(), "data3D must be a CUDA tensor");
    TORCH_CHECK(means3D.is_cuda(), "means3D must be a CUDA tensor");
    if (mahal_filter) {
        TORCH_CHECK(iCovs.is_cuda(), "iCovs must be a CUDA tensor when mahal_filter=true");
    }
    
    TORCH_CHECK(data1D.dtype() == torch::kFloat32, "data1D must be float32");
    TORCH_CHECK(means1D.dtype() == torch::kFloat32, "means1D must be float32");
    TORCH_CHECK(stds1D.dtype() == torch::kFloat32, "stds1D must be float32");
    TORCH_CHECK(data3D.dtype() == torch::kFloat32, "data3D must be float32");
    TORCH_CHECK(means3D.dtype() == torch::kFloat32, "means3D must be float32");
    if (mahal_filter) {
        TORCH_CHECK(iCovs.dtype() == torch::kFloat32, "iCovs must be float32 when mahal_filter=true");
    }
    
    TORCH_CHECK(data1D.dim() == 1, "data1D must be 1D");
    TORCH_CHECK(means1D.dim() == 1, "means1D must be 1D");
    TORCH_CHECK(stds1D.dim() == 1, "stds1D must be 1D");
    TORCH_CHECK(data3D.dim() == 2 && data3D.size(1) == 3, "data3D must be [P, 3]");
    TORCH_CHECK(means3D.dim() == 2 && means3D.size(1) == 3, "means3D must be [M, 3]");
    if (mahal_filter) {
        TORCH_CHECK(iCovs.dim() == 3 && iCovs.size(1) == 3 && iCovs.size(2) == 3, "iCovs must be [M, 3, 3] when mahal_filter=true");
    }
    
    return find_pairs_3D_cuda(
        data1D, means1D, stds1D, data3D, means3D, iCovs,
        dim0, dim1, dim2, num_sigma, mahal_filter
    );
}

std::vector<torch::Tensor> local_agg_gmm_forward(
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
    TORCH_CHECK(x.is_cuda() && m.is_cuda() && I.is_cuda() && feat.is_cuda(),
                "x, m, I, feat must be CUDA tensors");
    TORCH_CHECK(idx_pts.is_cuda() && idx_gs.is_cuda(), "idx_pts and idx_gs must be CUDA tensors");
    TORCH_CHECK(x.dtype() == torch::kFloat32 && m.dtype() == torch::kFloat32 && I.dtype() == torch::kFloat32 && feat.dtype() == torch::kFloat32,
                "x, m, I, feat must be float32");
    TORCH_CHECK(idx_pts.dtype() == torch::kInt32 && idx_gs.dtype() == torch::kInt32,
                "idx_pts and idx_gs must be int32");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 3, "x must be [P, 3]");
    TORCH_CHECK(m.dim() == 2 && m.size(1) == 3, "m must be [G, 3]");
    TORCH_CHECK(I.dim() == 3 && I.size(1) == 3 && I.size(2) == 3, "I must be [G, 3, 3]");
    TORCH_CHECK(feat.dim() == 2, "feat must be [G, C]");
    TORCH_CHECK(idx_pts.dim() == 1 && idx_gs.dim() == 1, "idx_pts and idx_gs must be 1D");
    TORCH_CHECK(idx_pts.size(0) == idx_gs.size(0), "idx_pts and idx_gs must have same length");
    TORCH_CHECK(m.size(0) == I.size(0), "m and I must have same G");
    TORCH_CHECK(m.size(0) == feat.size(0), "m and feat must have same G");

    return local_agg_gmm_forward_cuda(
        x,
        m,
        I,
        feat,
        idx_pts,
        idx_gs,
        eps,
        sorted_by_point,
        normalize_feat
    );
}

std::vector<torch::Tensor> local_agg_gmm_backward(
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
    TORCH_CHECK(grad_density.is_cuda() && grad_feat.is_cuda(), "grad_density and grad_feat must be CUDA tensors");
    TORCH_CHECK(x.is_cuda() && m.is_cuda() && I.is_cuda() && feat.is_cuda(),
                "x, m, I, feat must be CUDA tensors");
    TORCH_CHECK(idx_pts.is_cuda() && idx_gs.is_cuda(), "idx_pts and idx_gs must be CUDA tensors");
    TORCH_CHECK(density_pair.is_cuda() && density_sum.is_cuda() && feat_wsum.is_cuda(),
                "density_pair, density_sum, feat_wsum must be CUDA tensors");

    TORCH_CHECK(grad_density.dtype() == torch::kFloat32 && grad_feat.dtype() == torch::kFloat32,
                "grad_density and grad_feat must be float32");
    TORCH_CHECK(x.dtype() == torch::kFloat32 && m.dtype() == torch::kFloat32 && I.dtype() == torch::kFloat32 && feat.dtype() == torch::kFloat32,
                "x, m, I, feat must be float32");
    TORCH_CHECK(idx_pts.dtype() == torch::kInt32 && idx_gs.dtype() == torch::kInt32,
                "idx_pts and idx_gs must be int32");
    TORCH_CHECK(density_pair.dtype() == torch::kFloat32 && density_sum.dtype() == torch::kFloat32 && feat_wsum.dtype() == torch::kFloat32,
                "density_pair, density_sum, feat_wsum must be float32");

    return local_agg_gmm_backward_cuda(
        grad_density,
        grad_feat,
        x,
        m,
        I,
        feat,
        idx_pts,
        idx_gs,
        density_pair,
        density_sum,
        feat_wsum,
        eps,
        normalize_feat
    );
}

std::vector<torch::Tensor> local_agg_gmm_density_forward(
    torch::Tensor x,
    torch::Tensor m,
    torch::Tensor I,
    torch::Tensor idx_pts,
    torch::Tensor idx_gs,
    bool sorted_by_point
) {
    TORCH_CHECK(x.is_cuda() && m.is_cuda() && I.is_cuda(),
                "x, m, I must be CUDA tensors");
    TORCH_CHECK(idx_pts.is_cuda() && idx_gs.is_cuda(), "idx_pts and idx_gs must be CUDA tensors");
    TORCH_CHECK(x.dtype() == torch::kFloat32 && m.dtype() == torch::kFloat32 && I.dtype() == torch::kFloat32,
                "x, m, I must be float32");
    TORCH_CHECK(idx_pts.dtype() == torch::kInt32 && idx_gs.dtype() == torch::kInt32,
                "idx_pts and idx_gs must be int32");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 3, "x must be [P, 3]");
    TORCH_CHECK(m.dim() == 2 && m.size(1) == 3, "m must be [G, 3]");
    TORCH_CHECK(I.dim() == 3 && I.size(1) == 3 && I.size(2) == 3, "I must be [G, 3, 3]");
    TORCH_CHECK(idx_pts.dim() == 1 && idx_gs.dim() == 1, "idx_pts and idx_gs must be 1D");
    TORCH_CHECK(idx_pts.size(0) == idx_gs.size(0), "idx_pts and idx_gs must have same length");
    TORCH_CHECK(m.size(0) == I.size(0), "m and I must have same G");

    return local_agg_gmm_density_forward_cuda(
        x,
        m,
        I,
        idx_pts,
        idx_gs,
        sorted_by_point
    );
}

std::vector<torch::Tensor> local_agg_gmm_density_backward(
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
    TORCH_CHECK(grad_density.is_cuda(), "grad_density must be a CUDA tensor");
    if (has_grad_density_pair) {
        TORCH_CHECK(grad_density_pair.is_cuda(), "grad_density_pair must be a CUDA tensor when has_grad_density_pair=true");
    }
    TORCH_CHECK(x.is_cuda() && m.is_cuda() && I.is_cuda(),
                "x, m, I must be CUDA tensors");
    TORCH_CHECK(idx_pts.is_cuda() && idx_gs.is_cuda(), "idx_pts and idx_gs must be CUDA tensors");
    TORCH_CHECK(density_pair.is_cuda(), "density_pair must be a CUDA tensor");

    TORCH_CHECK(grad_density.dtype() == torch::kFloat32, "grad_density must be float32");
    if (has_grad_density_pair) {
        TORCH_CHECK(grad_density_pair.dtype() == torch::kFloat32, "grad_density_pair must be float32 when has_grad_density_pair=true");
    }
    TORCH_CHECK(x.dtype() == torch::kFloat32 && m.dtype() == torch::kFloat32 && I.dtype() == torch::kFloat32,
                "x, m, I must be float32");
    TORCH_CHECK(idx_pts.dtype() == torch::kInt32 && idx_gs.dtype() == torch::kInt32,
                "idx_pts and idx_gs must be int32");
    TORCH_CHECK(density_pair.dtype() == torch::kFloat32, "density_pair must be float32");
    TORCH_CHECK(grad_density.dim() == 1, "grad_density must be [P]");
    if (has_grad_density_pair) {
        TORCH_CHECK(grad_density_pair.dim() == 1, "grad_density_pair must be [K] when has_grad_density_pair=true");
    }
    TORCH_CHECK(density_pair.dim() == 1, "density_pair must be [K]");
    TORCH_CHECK(idx_pts.dim() == 1 && idx_gs.dim() == 1, "idx_pts and idx_gs must be 1D");
    TORCH_CHECK(idx_pts.size(0) == idx_gs.size(0), "idx_pts and idx_gs must have same length");
    TORCH_CHECK(idx_pts.size(0) == density_pair.size(0), "density_pair length must match pair indices");
    if (has_grad_density_pair) {
        TORCH_CHECK(idx_pts.size(0) == grad_density_pair.size(0), "grad_density_pair length must match pair indices");
    }

    return local_agg_gmm_density_backward_cuda(
        grad_density,
        grad_density_pair,
        x,
        m,
        I,
        idx_pts,
        idx_gs,
        density_pair,
        has_grad_density_pair
    );
}

std::vector<torch::Tensor> local_agg_gmm_feat_forward(
    torch::Tensor density_pair,
    torch::Tensor density_sum,
    torch::Tensor feat,
    torch::Tensor idx_pts,
    torch::Tensor idx_gs,
    float eps,
    bool normalize_feat,
    bool sorted_by_point
) {
    TORCH_CHECK(density_pair.is_cuda() && density_sum.is_cuda() && feat.is_cuda(),
                "density_pair, density_sum, feat must be CUDA tensors");
    TORCH_CHECK(idx_pts.is_cuda() && idx_gs.is_cuda(), "idx_pts and idx_gs must be CUDA tensors");
    TORCH_CHECK(density_pair.dtype() == torch::kFloat32 && density_sum.dtype() == torch::kFloat32 && feat.dtype() == torch::kFloat32,
                "density_pair, density_sum, feat must be float32");
    TORCH_CHECK(idx_pts.dtype() == torch::kInt32 && idx_gs.dtype() == torch::kInt32,
                "idx_pts and idx_gs must be int32");
    TORCH_CHECK(density_pair.dim() == 1, "density_pair must be [K]");
    TORCH_CHECK(density_sum.dim() == 1, "density_sum must be [P]");
    TORCH_CHECK(feat.dim() == 2, "feat must be [G, C]");
    TORCH_CHECK(idx_pts.dim() == 1 && idx_gs.dim() == 1, "idx_pts and idx_gs must be 1D");
    TORCH_CHECK(idx_pts.size(0) == idx_gs.size(0), "idx_pts and idx_gs must have same length");
    TORCH_CHECK(idx_pts.size(0) == density_pair.size(0), "density_pair length must match pair indices");

    return local_agg_gmm_feat_forward_cuda(
        density_pair,
        density_sum,
        feat,
        idx_pts,
        idx_gs,
        eps,
        normalize_feat,
        sorted_by_point
    );
}

std::vector<torch::Tensor> local_agg_gmm_feat_backward(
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
    TORCH_CHECK(grad_feat.is_cuda() && density_pair.is_cuda() && density_sum.is_cuda() && feat.is_cuda(),
                "grad_feat, density_pair, density_sum, feat must be CUDA tensors");
    TORCH_CHECK(idx_pts.is_cuda() && idx_gs.is_cuda(), "idx_pts and idx_gs must be CUDA tensors");
    TORCH_CHECK(feat_wsum.is_cuda(), "feat_wsum must be a CUDA tensor");

    TORCH_CHECK(grad_feat.dtype() == torch::kFloat32 && density_pair.dtype() == torch::kFloat32 &&
                density_sum.dtype() == torch::kFloat32 && feat.dtype() == torch::kFloat32,
                "grad_feat, density_pair, density_sum, feat must be float32");
    TORCH_CHECK(idx_pts.dtype() == torch::kInt32 && idx_gs.dtype() == torch::kInt32,
                "idx_pts and idx_gs must be int32");
    TORCH_CHECK(feat_wsum.dtype() == torch::kFloat32, "feat_wsum must be float32");

    TORCH_CHECK(grad_feat.dim() == 2, "grad_feat must be [P, C]");
    TORCH_CHECK(density_pair.dim() == 1, "density_pair must be [K]");
    TORCH_CHECK(density_sum.dim() == 1, "density_sum must be [P]");
    TORCH_CHECK(feat.dim() == 2, "feat must be [G, C]");
    TORCH_CHECK(feat_wsum.dim() == 2, "feat_wsum must be [P, C]");
    TORCH_CHECK(idx_pts.dim() == 1 && idx_gs.dim() == 1, "idx_pts and idx_gs must be 1D");
    TORCH_CHECK(idx_pts.size(0) == idx_gs.size(0), "idx_pts and idx_gs must have same length");
    TORCH_CHECK(idx_pts.size(0) == density_pair.size(0), "density_pair length must match pair indices");
    TORCH_CHECK(grad_feat.size(0) == density_sum.size(0), "grad_feat and density_sum must have same P");
    TORCH_CHECK(feat_wsum.size(0) == density_sum.size(0), "feat_wsum and density_sum must have same P");
    TORCH_CHECK(grad_feat.size(1) == feat.size(1), "grad_feat and feat must have same C");
    TORCH_CHECK(feat_wsum.size(1) == feat.size(1), "feat_wsum and feat must have same C");

    return local_agg_gmm_feat_backward_cuda(
        grad_feat,
        density_pair,
        density_sum,
        feat,
        idx_pts,
        idx_gs,
        feat_wsum,
        eps,
        normalize_feat
    );
}

std::vector<torch::Tensor> local_agg_gmm_forward_infer(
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
    TORCH_CHECK(x.is_cuda() && m.is_cuda() && I.is_cuda() && feat.is_cuda(),
                "x, m, I, feat must be CUDA tensors");
    TORCH_CHECK(idx_pts.is_cuda() && idx_gs.is_cuda(), "idx_pts and idx_gs must be CUDA tensors");
    TORCH_CHECK(x.dtype() == torch::kFloat32 && m.dtype() == torch::kFloat32 && I.dtype() == torch::kFloat32 && feat.dtype() == torch::kFloat32,
                "x, m, I, feat must be float32");
    TORCH_CHECK(idx_pts.dtype() == torch::kInt32 && idx_gs.dtype() == torch::kInt32,
                "idx_pts and idx_gs must be int32");
    TORCH_CHECK(idx_pts.dim() == 1 && idx_gs.dim() == 1, "idx_pts and idx_gs must be 1D");
    TORCH_CHECK(idx_pts.size(0) == idx_gs.size(0), "idx_pts and idx_gs must have same length");

    return local_agg_gmm_forward_infer_cuda(
        x,
        m,
        I,
        feat,
        idx_pts,
        idx_gs,
        eps,
        sorted_by_point,
        normalize_feat
    );
}

std::vector<torch::Tensor> local_agg_gmm_backward_infer(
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
    TORCH_CHECK(grad_density.is_cuda() && grad_feat.is_cuda(), "grad_density and grad_feat must be CUDA tensors");
    TORCH_CHECK(x.is_cuda() && m.is_cuda() && I.is_cuda() && feat.is_cuda(),
                "x, m, I, feat must be CUDA tensors");
    TORCH_CHECK(idx_pts.is_cuda() && idx_gs.is_cuda(), "idx_pts and idx_gs must be CUDA tensors");
    TORCH_CHECK(density_sum.is_cuda() && feat_wsum.is_cuda(),
                "density_sum, feat_wsum must be CUDA tensors");

    TORCH_CHECK(grad_density.dtype() == torch::kFloat32 && grad_feat.dtype() == torch::kFloat32,
                "grad_density and grad_feat must be float32");
    TORCH_CHECK(x.dtype() == torch::kFloat32 && m.dtype() == torch::kFloat32 && I.dtype() == torch::kFloat32 && feat.dtype() == torch::kFloat32,
                "x, m, I, feat must be float32");
    TORCH_CHECK(idx_pts.dtype() == torch::kInt32 && idx_gs.dtype() == torch::kInt32,
                "idx_pts and idx_gs must be int32");
    TORCH_CHECK(density_sum.dtype() == torch::kFloat32 && feat_wsum.dtype() == torch::kFloat32,
                "density_sum, feat_wsum must be float32");

    return local_agg_gmm_backward_infer_cuda(
        grad_density,
        grad_feat,
        x,
        m,
        I,
        feat,
        idx_pts,
        idx_gs,
        density_sum,
        feat_wsum,
        eps,
        normalize_feat
    );
}

std::vector<torch::Tensor> local_agg_sqmm_forward(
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
    TORCH_CHECK(x.is_cuda() && m.is_cuda() && s.is_cuda() && R.is_cuda() && e1e2.is_cuda() && feat.is_cuda(),
                "x, m, s, R, e1e2, feat must be CUDA tensors");
    TORCH_CHECK(idx_pts.is_cuda() && idx_gs.is_cuda(), "idx_pts and idx_gs must be CUDA tensors");
    TORCH_CHECK(x.dtype() == torch::kFloat32 && m.dtype() == torch::kFloat32 && s.dtype() == torch::kFloat32 &&
                R.dtype() == torch::kFloat32 && e1e2.dtype() == torch::kFloat32 && feat.dtype() == torch::kFloat32,
                "x, m, s, R, e1e2, feat must be float32");
    TORCH_CHECK(idx_pts.dtype() == torch::kInt32 && idx_gs.dtype() == torch::kInt32,
                "idx_pts and idx_gs must be int32");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 3, "x must be [P, 3]");
    TORCH_CHECK(m.dim() == 2 && m.size(1) == 3, "m must be [G, 3]");
    TORCH_CHECK(s.dim() == 2 && s.size(1) == 3, "s must be [G, 3]");
    TORCH_CHECK(R.dim() == 3 && R.size(1) == 3 && R.size(2) == 3, "R must be [G, 3, 3]");
    TORCH_CHECK(e1e2.dim() == 2 && e1e2.size(1) == 2, "e1e2 must be [G, 2]");
    TORCH_CHECK(feat.dim() == 2, "feat must be [G, C]");
    TORCH_CHECK(idx_pts.dim() == 1 && idx_gs.dim() == 1, "idx_pts and idx_gs must be 1D");
    TORCH_CHECK(idx_pts.size(0) == idx_gs.size(0), "idx_pts and idx_gs must have same length");
    TORCH_CHECK(m.size(0) == s.size(0) && m.size(0) == R.size(0) && m.size(0) == e1e2.size(0) && m.size(0) == feat.size(0),
                "m, s, R, e1e2, feat must have same G");

    return local_agg_sqmm_forward_cuda(
        x,
        m,
        s,
        R,
        e1e2,
        feat,
        idx_pts,
        idx_gs,
        eps,
        sorted_by_point
    );
}

std::vector<torch::Tensor> local_agg_sqmm_backward(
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
    TORCH_CHECK(grad_density.is_cuda() && grad_feat.is_cuda(), "grad_density and grad_feat must be CUDA tensors");
    TORCH_CHECK(x.is_cuda() && m.is_cuda() && s.is_cuda() && R.is_cuda() && e1e2.is_cuda() && feat.is_cuda(),
                "x, m, s, R, e1e2, feat must be CUDA tensors");
    TORCH_CHECK(idx_pts.is_cuda() && idx_gs.is_cuda(), "idx_pts and idx_gs must be CUDA tensors");
    TORCH_CHECK(density_pair.is_cuda() && density_sum.is_cuda() && feat_wsum.is_cuda(),
                "density_pair, density_sum, feat_wsum must be CUDA tensors");

    TORCH_CHECK(grad_density.dtype() == torch::kFloat32 && grad_feat.dtype() == torch::kFloat32,
                "grad_density and grad_feat must be float32");
    TORCH_CHECK(x.dtype() == torch::kFloat32 && m.dtype() == torch::kFloat32 && s.dtype() == torch::kFloat32 &&
                R.dtype() == torch::kFloat32 && e1e2.dtype() == torch::kFloat32 && feat.dtype() == torch::kFloat32,
                "x, m, s, R, e1e2, feat must be float32");
    TORCH_CHECK(idx_pts.dtype() == torch::kInt32 && idx_gs.dtype() == torch::kInt32,
                "idx_pts and idx_gs must be int32");
    TORCH_CHECK(density_pair.dtype() == torch::kFloat32 && density_sum.dtype() == torch::kFloat32 && feat_wsum.dtype() == torch::kFloat32,
                "density_pair, density_sum, feat_wsum must be float32");

    return local_agg_sqmm_backward_cuda(
        grad_density,
        grad_feat,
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
        eps
    );
}

std::vector<torch::Tensor> local_agg_sqmm_forward_infer(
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
    TORCH_CHECK(x.is_cuda() && m.is_cuda() && s.is_cuda() && R.is_cuda() && e1e2.is_cuda() && feat.is_cuda(),
                "x, m, s, R, e1e2, feat must be CUDA tensors");
    TORCH_CHECK(idx_pts.is_cuda() && idx_gs.is_cuda(), "idx_pts and idx_gs must be CUDA tensors");
    TORCH_CHECK(x.dtype() == torch::kFloat32 && m.dtype() == torch::kFloat32 && s.dtype() == torch::kFloat32 &&
                R.dtype() == torch::kFloat32 && e1e2.dtype() == torch::kFloat32 && feat.dtype() == torch::kFloat32,
                "x, m, s, R, e1e2, feat must be float32");
    TORCH_CHECK(idx_pts.dtype() == torch::kInt32 && idx_gs.dtype() == torch::kInt32,
                "idx_pts and idx_gs must be int32");
    TORCH_CHECK(idx_pts.dim() == 1 && idx_gs.dim() == 1, "idx_pts and idx_gs must be 1D");
    TORCH_CHECK(idx_pts.size(0) == idx_gs.size(0), "idx_pts and idx_gs must have same length");

    return local_agg_sqmm_forward_infer_cuda(
        x,
        m,
        s,
        R,
        e1e2,
        feat,
        idx_pts,
        idx_gs,
        eps,
        sorted_by_point
    );
}

std::vector<torch::Tensor> local_agg_sqmm_backward_infer(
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
    TORCH_CHECK(grad_density.is_cuda() && grad_feat.is_cuda(), "grad_density and grad_feat must be CUDA tensors");
    TORCH_CHECK(x.is_cuda() && m.is_cuda() && s.is_cuda() && R.is_cuda() && e1e2.is_cuda() && feat.is_cuda(),
                "x, m, s, R, e1e2, feat must be CUDA tensors");
    TORCH_CHECK(idx_pts.is_cuda() && idx_gs.is_cuda(), "idx_pts and idx_gs must be CUDA tensors");
    TORCH_CHECK(density_sum.is_cuda() && feat_wsum.is_cuda(),
                "density_sum, feat_wsum must be CUDA tensors");

    TORCH_CHECK(grad_density.dtype() == torch::kFloat32 && grad_feat.dtype() == torch::kFloat32,
                "grad_density and grad_feat must be float32");
    TORCH_CHECK(x.dtype() == torch::kFloat32 && m.dtype() == torch::kFloat32 && s.dtype() == torch::kFloat32 &&
                R.dtype() == torch::kFloat32 && e1e2.dtype() == torch::kFloat32 && feat.dtype() == torch::kFloat32,
                "x, m, s, R, e1e2, feat must be float32");
    TORCH_CHECK(idx_pts.dtype() == torch::kInt32 && idx_gs.dtype() == torch::kInt32,
                "idx_pts and idx_gs must be int32");
    TORCH_CHECK(density_sum.dtype() == torch::kFloat32 && feat_wsum.dtype() == torch::kFloat32,
                "density_sum, feat_wsum must be float32");

    return local_agg_sqmm_backward_infer_cuda(
        grad_density,
        grad_feat,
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
        eps
    );
}

std::vector<torch::Tensor> local_agg_gof_occupancy_forward(
    torch::Tensor kernel_pair,
    torch::Tensor idx_pts,
    int64_t num_points,
    bool sorted_by_point
) {
    TORCH_CHECK(kernel_pair.is_cuda() && idx_pts.is_cuda(), "kernel_pair and idx_pts must be CUDA tensors");
    TORCH_CHECK(kernel_pair.dtype() == torch::kFloat32 && idx_pts.dtype() == torch::kInt32,
                "kernel_pair must be float32 and idx_pts must be int32");
    TORCH_CHECK(kernel_pair.dim() == 1 && idx_pts.dim() == 1, "kernel_pair and idx_pts must be 1D");
    TORCH_CHECK(kernel_pair.numel() == idx_pts.numel(), "kernel_pair and idx_pts must have the same length");
    TORCH_CHECK(num_points >= 0 && num_points <= std::numeric_limits<int>::max(), "num_points out of range");
    TORCH_CHECK(kernel_pair.is_contiguous() && idx_pts.is_contiguous(), "inputs must be contiguous");
    return local_agg_gof_occupancy_forward_cuda(kernel_pair, idx_pts, num_points, sorted_by_point);
}

std::vector<torch::Tensor> local_agg_gof_occupancy_backward(
    torch::Tensor grad_occupancy,
    torch::Tensor kernel_pair,
    torch::Tensor idx_pts,
    torch::Tensor log_nonzero,
    torch::Tensor zero_count
) {
    TORCH_CHECK(grad_occupancy.is_cuda() && kernel_pair.is_cuda() && idx_pts.is_cuda() &&
                log_nonzero.is_cuda() && zero_count.is_cuda(), "all inputs must be CUDA tensors");
    TORCH_CHECK(grad_occupancy.dtype() == torch::kFloat32 && kernel_pair.dtype() == torch::kFloat32 &&
                log_nonzero.dtype() == torch::kFloat32 && idx_pts.dtype() == torch::kInt32 &&
                zero_count.dtype() == torch::kInt32, "invalid occupancy backward input dtype");
    TORCH_CHECK(grad_occupancy.dim() == 1 && kernel_pair.dim() == 1 && idx_pts.dim() == 1 &&
                log_nonzero.dim() == 1 && zero_count.dim() == 1, "occupancy backward inputs must be 1D");
    TORCH_CHECK(kernel_pair.numel() == idx_pts.numel(), "kernel_pair and idx_pts length mismatch");
    TORCH_CHECK(grad_occupancy.numel() == log_nonzero.numel() &&
                grad_occupancy.numel() == zero_count.numel(), "point buffer lengths mismatch");
    TORCH_CHECK(grad_occupancy.is_contiguous() && kernel_pair.is_contiguous() && idx_pts.is_contiguous() &&
                log_nonzero.is_contiguous() && zero_count.is_contiguous(), "inputs must be contiguous");
    return local_agg_gof_occupancy_backward_cuda(
        grad_occupancy, kernel_pair, idx_pts, log_nonzero, zero_count
    );
}

std::vector<torch::Tensor> local_agg_gof_weight_forward(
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
    TORCH_CHECK(kernel_pair.is_cuda() && I.is_cuda() && opacity.is_cuda() &&
                idx_pts.is_cuda() && idx_gs.is_cuda(), "all inputs must be CUDA tensors");
    TORCH_CHECK(kernel_pair.device() == I.device() && kernel_pair.device() == opacity.device() &&
                kernel_pair.device() == idx_pts.device() && kernel_pair.device() == idx_gs.device(),
                "all inputs must be on the same device");
    TORCH_CHECK(kernel_pair.dtype() == torch::kFloat32 && I.dtype() == torch::kFloat32 &&
                opacity.dtype() == torch::kFloat32 && idx_pts.dtype() == torch::kInt32 &&
                idx_gs.dtype() == torch::kInt32, "invalid GOF weight forward input dtype");
    TORCH_CHECK(kernel_pair.dim() == 1 && opacity.dim() == 1 && idx_pts.dim() == 1 &&
                idx_gs.dim() == 1 && I.dim() == 3 && I.size(1) == 3 && I.size(2) == 3,
                "invalid GOF weight forward input shape");
    TORCH_CHECK(kernel_pair.numel() == idx_pts.numel() && kernel_pair.numel() == idx_gs.numel() &&
                I.size(0) == opacity.numel(), "GOF weight forward buffer lengths mismatch");
    TORCH_CHECK(num_points >= 0 && num_points <= std::numeric_limits<int>::max() &&
                I.size(0) <= std::numeric_limits<int>::max(), "point or Gaussian count out of range");
    TORCH_CHECK(kernel_pair.is_contiguous() && I.is_contiguous() && opacity.is_contiguous() &&
                idx_pts.is_contiguous() && idx_gs.is_contiguous(), "inputs must be contiguous");
    return local_agg_gof_weight_forward_cuda(
        kernel_pair, I, opacity, idx_pts, idx_gs, num_points, use_pdf,
        constant_factor, min_weight, sorted_by_point
    );
}

void check_gof_semantic_inputs(torch::Tensor semantic, torch::Tensor active) {
    TORCH_CHECK(semantic.is_cuda() && active.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(semantic.device() == active.device(), "inputs must be on the same device");
    TORCH_CHECK(semantic.dtype() == torch::kFloat32 && active.dtype() == torch::kBool,
                "semantic must be float32 and active must be bool");
    TORCH_CHECK(semantic.dim() == 2 && active.dim() == 1 &&
                semantic.size(0) == active.numel() && semantic.size(1) >= 2,
                "invalid GOF semantic input shape");
    TORCH_CHECK(semantic.is_contiguous() && active.is_contiguous(), "inputs must be contiguous");
}

torch::Tensor local_agg_gof_semantic_forward(torch::Tensor semantic, torch::Tensor active) {
    check_gof_semantic_inputs(semantic, active);
    return local_agg_gof_semantic_forward_cuda(semantic, active);
}

torch::Tensor local_agg_gof_semantic_backward(torch::Tensor grad_semantic, torch::Tensor active) {
    check_gof_semantic_inputs(grad_semantic, active);
    return local_agg_gof_semantic_backward_cuda(grad_semantic, active);
}

std::vector<torch::Tensor> local_agg_gof_weight_backward(
    torch::Tensor grad_weight,
    torch::Tensor kernel_pair,
    torch::Tensor I,
    torch::Tensor opacity,
    torch::Tensor idx_gs,
    torch::Tensor factor,
    torch::Tensor weight,
    bool use_pdf
) {
    TORCH_CHECK(grad_weight.is_cuda() && kernel_pair.is_cuda() && I.is_cuda() &&
                opacity.is_cuda() && idx_gs.is_cuda() && factor.is_cuda() && weight.is_cuda(),
                "all inputs must be CUDA tensors");
    TORCH_CHECK(grad_weight.device() == kernel_pair.device() && I.device() == kernel_pair.device() &&
                opacity.device() == kernel_pair.device() && idx_gs.device() == kernel_pair.device() &&
                factor.device() == kernel_pair.device() && weight.device() == kernel_pair.device(),
                "all inputs must be on the same device");
    TORCH_CHECK(grad_weight.dtype() == torch::kFloat32 && kernel_pair.dtype() == torch::kFloat32 &&
                I.dtype() == torch::kFloat32 && opacity.dtype() == torch::kFloat32 &&
                idx_gs.dtype() == torch::kInt32 && factor.dtype() == torch::kFloat32 &&
                weight.dtype() == torch::kFloat32, "invalid GOF weight backward input dtype");
    TORCH_CHECK(grad_weight.dim() == 1 && kernel_pair.dim() == 1 && idx_gs.dim() == 1 &&
                opacity.dim() == 1 && factor.dim() == 1 && weight.dim() == 1 &&
                I.dim() == 3 && I.size(1) == 3 && I.size(2) == 3,
                "invalid GOF weight backward input shape");
    TORCH_CHECK(grad_weight.numel() == kernel_pair.numel() && idx_gs.numel() == kernel_pair.numel() &&
                weight.numel() == kernel_pair.numel(), "pair buffer lengths mismatch");
    TORCH_CHECK(I.size(0) == opacity.numel() && I.size(0) == factor.numel() &&
                I.size(0) <= std::numeric_limits<int>::max(), "Gaussian buffer lengths mismatch");
    TORCH_CHECK(grad_weight.is_contiguous() && kernel_pair.is_contiguous() && I.is_contiguous() &&
                opacity.is_contiguous() && idx_gs.is_contiguous() && factor.is_contiguous() &&
                weight.is_contiguous(), "inputs must be contiguous");
    return local_agg_gof_weight_backward_cuda(
        grad_weight, kernel_pair, I, opacity, idx_gs, factor, weight, use_pdf
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("find_pairs_1D", &find_pairs_1D, "Find pairs in 1D (CUDA)",
          py::arg("points"), py::arg("means"), py::arg("stds"));
    m.def("find_pairs_3D", &find_pairs_3D, "Find pairs in 3D (CUDA)",
          py::arg("data1D"), py::arg("means1D"), py::arg("stds1D"),
            py::arg("data3D"), py::arg("means3D"), py::arg("iCovs"),
          py::arg("dim0"), py::arg("dim1"), py::arg("dim2"),
          py::arg("num_sigma"), py::arg("mahal_filter"));
        m.def("local_agg_gmm_forward", &local_agg_gmm_forward, "Local GMM aggregation forward (CUDA)",
            py::arg("x"), py::arg("m"), py::arg("I"), py::arg("feat"),
            py::arg("idx_pts"), py::arg("idx_gs"), py::arg("eps") = 1e-8f,
            py::arg("sorted_by_point") = false,
            py::arg("normalize_feat") = true);
        m.def("local_agg_gmm_backward", &local_agg_gmm_backward, "Local GMM aggregation backward (CUDA)",
            py::arg("grad_density"), py::arg("grad_feat"),
            py::arg("x"), py::arg("m"), py::arg("I"), py::arg("feat"),
            py::arg("idx_pts"), py::arg("idx_gs"),
            py::arg("density_pair"), py::arg("density_sum"), py::arg("feat_wsum"),
            py::arg("eps") = 1e-8f,
            py::arg("normalize_feat") = true);
        m.def("local_agg_gmm_density_forward", &local_agg_gmm_density_forward, "Local GMM density forward (CUDA)",
            py::arg("x"), py::arg("m"), py::arg("I"),
            py::arg("idx_pts"), py::arg("idx_gs"),
            py::arg("sorted_by_point") = false);
        m.def("local_agg_gmm_density_backward", &local_agg_gmm_density_backward, "Local GMM density backward (CUDA)",
            py::arg("grad_density"), py::arg("grad_density_pair"),
            py::arg("x"), py::arg("m"), py::arg("I"),
            py::arg("idx_pts"), py::arg("idx_gs"),
            py::arg("density_pair"),
            py::arg("has_grad_density_pair") = true);
        m.def("local_agg_gmm_feat_forward", &local_agg_gmm_feat_forward, "Local GMM feature forward (CUDA)",
            py::arg("density_pair"), py::arg("density_sum"), py::arg("feat"),
            py::arg("idx_pts"), py::arg("idx_gs"),
            py::arg("eps") = 1e-8f,
            py::arg("normalize_feat") = true,
            py::arg("sorted_by_point") = false);
        m.def("local_agg_gmm_feat_backward", &local_agg_gmm_feat_backward, "Local GMM feature backward (CUDA)",
            py::arg("grad_feat"),
            py::arg("density_pair"), py::arg("density_sum"), py::arg("feat"),
            py::arg("idx_pts"), py::arg("idx_gs"), py::arg("feat_wsum"),
            py::arg("eps") = 1e-8f,
            py::arg("normalize_feat") = true);
        m.def("local_agg_gof_occupancy_forward", &local_agg_gof_occupancy_forward,
            "Local occupancy forward from Gaussian pair kernels (CUDA)",
            py::arg("kernel_pair"), py::arg("idx_pts"), py::arg("num_points"),
            py::arg("sorted_by_point") = false);
        m.def("local_agg_gof_occupancy_backward", &local_agg_gof_occupancy_backward,
            "Local occupancy pair gradient (CUDA)",
            py::arg("grad_occupancy"), py::arg("kernel_pair"), py::arg("idx_pts"),
            py::arg("log_nonzero"), py::arg("zero_count"));
        m.def("local_agg_gof_weight_forward", &local_agg_gof_weight_forward,
            "Local GOF pair weights and point sums (CUDA)",
            py::arg("kernel_pair"), py::arg("I"), py::arg("opacity"),
            py::arg("idx_pts"), py::arg("idx_gs"), py::arg("num_points"),
            py::arg("use_pdf"), py::arg("constant_factor"),
            py::arg("min_weight"), py::arg("sorted_by_point") = false);
        m.def("local_agg_gof_weight_backward", &local_agg_gof_weight_backward,
            "Local GOF pair weight gradient (CUDA)",
            py::arg("grad_weight"), py::arg("kernel_pair"), py::arg("I"),
            py::arg("opacity"), py::arg("idx_gs"), py::arg("factor"),
            py::arg("weight"), py::arg("use_pdf") = true);
        m.def("local_agg_gof_semantic_forward", &local_agg_gof_semantic_forward,
            "Local GOF semantic empty-weight fallback (CUDA)",
            py::arg("semantic"), py::arg("active"));
        m.def("local_agg_gof_semantic_backward", &local_agg_gof_semantic_backward,
            "Local GOF semantic fallback gradient (CUDA)",
            py::arg("grad_semantic"), py::arg("active"));
        m.def("local_agg_gmm_forward_infer", &local_agg_gmm_forward_infer, "Local GMM aggregation forward infer mode (CUDA)",
            py::arg("x"), py::arg("m"), py::arg("I"), py::arg("feat"),
            py::arg("idx_pts"), py::arg("idx_gs"), py::arg("eps") = 1e-8f,
            py::arg("sorted_by_point") = false,
            py::arg("normalize_feat") = true);
        m.def("local_agg_gmm_backward_infer", &local_agg_gmm_backward_infer, "Local GMM aggregation backward infer mode (CUDA)",
            py::arg("grad_density"), py::arg("grad_feat"),
            py::arg("x"), py::arg("m"), py::arg("I"), py::arg("feat"),
            py::arg("idx_pts"), py::arg("idx_gs"),
            py::arg("density_sum"), py::arg("feat_wsum"),
            py::arg("eps") = 1e-8f,
            py::arg("normalize_feat") = true);
        m.def("local_agg_sqmm_forward", &local_agg_sqmm_forward, "Local SQMM aggregation forward (CUDA)",
            py::arg("x"), py::arg("m"), py::arg("s"), py::arg("R"), py::arg("e1e2"), py::arg("feat"),
            py::arg("idx_pts"), py::arg("idx_gs"), py::arg("eps") = 1e-8f,
            py::arg("sorted_by_point") = false);
        m.def("local_agg_sqmm_backward", &local_agg_sqmm_backward, "Local SQMM aggregation backward (CUDA)",
            py::arg("grad_density"), py::arg("grad_feat"),
            py::arg("x"), py::arg("m"), py::arg("s"), py::arg("R"), py::arg("e1e2"), py::arg("feat"),
            py::arg("idx_pts"), py::arg("idx_gs"),
            py::arg("density_pair"), py::arg("density_sum"), py::arg("feat_wsum"),
            py::arg("eps") = 1e-8f);
        m.def("local_agg_sqmm_forward_infer", &local_agg_sqmm_forward_infer, "Local SQMM aggregation forward infer mode (CUDA)",
            py::arg("x"), py::arg("m"), py::arg("s"), py::arg("R"), py::arg("e1e2"), py::arg("feat"),
            py::arg("idx_pts"), py::arg("idx_gs"), py::arg("eps") = 1e-8f,
            py::arg("sorted_by_point") = false);
        m.def("local_agg_sqmm_backward_infer", &local_agg_sqmm_backward_infer, "Local SQMM aggregation backward infer mode (CUDA)",
            py::arg("grad_density"), py::arg("grad_feat"),
            py::arg("x"), py::arg("m"), py::arg("s"), py::arg("R"), py::arg("e1e2"), py::arg("feat"),
            py::arg("idx_pts"), py::arg("idx_gs"),
            py::arg("density_sum"), py::arg("feat_wsum"),
            py::arg("eps") = 1e-8f);
}
