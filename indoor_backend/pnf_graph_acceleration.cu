// All-view graph evidence: one block = 32 edges x 8 interleaved views.
// No V x E workspace, atomics, reduced precision, or changed thresholds.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <math_constants.h>

template<bool DEPTH>
__global__ void evidence_kernel(const int64_t* src, const int64_t* dst,
    const bool* vis, const float* depth, int64_t N, int V, int64_t E,
    float jump_threshold, float absolute_threshold, int* shared,
    float* relative, int* jumps) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t e = int64_t(blockIdx.x) * 32 + lane;
    int count = 0, jump_count = 0;
    float total = 0.f;
    if (e < E) {
        const int64_t i = src[e], j = dst[e];
        for (int v = warp; v < V; v += 8) {
            const int64_t offset = int64_t(v) * N;
            if (vis[offset + i] && vis[offset + j]) {
                ++count;
                if (DEPTH) {
                    const float zi = depth[offset + i], zj = depth[offset + j];
                    const float absolute = fabsf(zi - zj);
                    // torch.minimum and clamp_min propagate NaN. fminf/fmaxf
                    // alone would not, so make propagation explicit.
                    const float lower = (isnan(zi) || isnan(zj)) ? CUDART_NAN_F
                        : fminf(fabsf(zi), fabsf(zj));
                    const float denom = isnan(lower) ? lower : fmaxf(lower, 1.e-3f);
                    const float ratio = __fdiv_rn(absolute, denom);
                    total += ratio;
                    jump_count += (ratio >= jump_threshold && absolute >= absolute_threshold);
                }
            }
        }
    }
    __shared__ int counts[8][32], jump_counts[8][32];
    __shared__ float totals[8][32];
    counts[warp][lane] = count;
    jump_counts[warp][lane] = jump_count;
    totals[warp][lane] = total;
    __syncthreads();
    if (warp == 0 && e < E) {
        count = 0; jump_count = 0; total = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            count += counts[k][lane];
            jump_count += jump_counts[k][lane];
            total += totals[k][lane];
        }
        shared[e] = count; relative[e] = total; jumps[e] = jump_count;
    }
}

std::vector<torch::Tensor> evidence(torch::Tensor src, torch::Tensor dst,
    torch::Tensor vis, torch::Tensor depth, double jump_threshold, double abs_threshold) {
    TORCH_CHECK(src.is_cuda() && src.dim() == 1 && src.scalar_type() == at::kLong
        && src.is_contiguous(), "invalid edge source");
    TORCH_CHECK(dst.device() == src.device() && dst.sizes() == src.sizes()
        && dst.scalar_type() == at::kLong && dst.is_contiguous(), "invalid edge target");
    TORCH_CHECK(vis.device() == src.device() && vis.dim() == 2 && vis.scalar_type() == at::kBool
        && vis.is_contiguous(), "invalid visibility");
    const bool use_depth = depth.numel() != 0;
    TORCH_CHECK(!use_depth || (depth.device() == src.device() && depth.sizes() == vis.sizes()
        && depth.scalar_type() == at::kFloat && depth.is_contiguous()), "invalid depth");
    const int64_t edges = src.numel();
    auto shared = torch::empty({edges}, src.options().dtype(torch::kInt32));
    auto relative = torch::empty({edges}, src.options().dtype(torch::kFloat32));
    auto jumps = torch::empty_like(shared);
    if (edges == 0) return {shared, relative, jumps};
    c10::cuda::CUDAGuard guard(src.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    #define LAUNCH(D) evidence_kernel<D><<<(edges+31)/32, 256, 0, stream>>>( \
        src.data_ptr<int64_t>(), dst.data_ptr<int64_t>(), vis.data_ptr<bool>(), \
        use_depth ? depth.data_ptr<float>() : nullptr, vis.size(1), vis.size(0), edges, \
        float(jump_threshold), float(abs_threshold), shared.data_ptr<int>(), \
        relative.data_ptr<float>(), jumps.data_ptr<int>())
    if (use_depth) { LAUNCH(true); } else { LAUNCH(false); }
    #undef LAUNCH
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {shared, relative, jumps};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("evidence", &evidence); }
