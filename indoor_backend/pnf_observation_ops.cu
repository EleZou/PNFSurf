// Fuse target construction only; camera projection/depth cross-product remain
// the original implementation. No normal/stencil/support approximation.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cfloat>

__device__ float clean(float v) {
    return isnan(v) ? 0.f : (isinf(v) ? copysignf(FLT_MAX,v) : v);
}

__global__ void targets_kernel(const float* normal, const float* depth,
    const float* alpha, bool* valid, float* target, float* omega,
    int W, int H, float min_alpha) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= W*H) return;
    const int x = p%W, y = p/W;
    const float a = normal[3*p], b = normal[3*p+1], c = normal[3*p+2];
    // Same float32 sum/sqrt norm, no reciprocal/rsqrt or fast-math shortcut.
    const float raw_norm = sqrtf((a*a+b*b)+c*c);
    bool ok = x>0 && y>0 && x<W-1 && y<H-1 && isfinite(a) && isfinite(b)
        && isfinite(c) && raw_norm>.5f;
    if (ok) {
        #pragma unroll
        for (int dy=-1;dy<=1;++dy) {
            #pragma unroll
            for (int dx=-1;dx<=1;++dx) {
                const int q=(y+dy)*W+x+dx;
                ok = ok && isfinite(alpha[q]) && alpha[q]>=min_alpha
                    && isfinite(depth[q]) && depth[q]>0.f;
            }
        }
    }
    valid[p] = ok;
    omega[p] = ok ? fminf(1.f, fmaxf(0.f,alpha[p])) : 0.f;
    if (!ok) {
        #pragma unroll
        for(int k=0;k<6;++k) target[p*6+k]=0.f;
        return;
    }
    const float na=clean(a), nb=clean(b), nc=clean(c);
    const float norm=fmaxf(sqrtf((na*na+nb*nb)+nc*nc),1.e-8f);
    const float nx=__fdiv_rn(na,norm),ny=__fdiv_rn(nb,norm),nz=__fdiv_rn(nc,norm);
    target[p*6]=nx*nx;target[p*6+1]=ny*ny;target[p*6+2]=nz*nz;
    // pack_symmetric adds both off-diagonals before dividing by sqrt(2).
    // PyTorch scalar division uses a float32 reciprocal multiply.
    const float inv_sqrt2=0.7071067811865475244f;
    target[p*6+3]=(nx*ny+ny*nx)*inv_sqrt2;
    target[p*6+4]=(nx*nz+nz*nx)*inv_sqrt2;
    target[p*6+5]=(ny*nz+nz*ny)*inv_sqrt2;
}

std::vector<torch::Tensor> targets(torch::Tensor normal, torch::Tensor depth,
    torch::Tensor alpha, double min_alpha) {
    for (auto t: {normal,depth,alpha}) TORCH_CHECK(t.is_cuda() && t.is_contiguous()
        && t.scalar_type()==at::kFloat && t.device()==depth.device(),"invalid target inputs");
    TORCH_CHECK(depth.dim()==2 && normal.dim()==2 && normal.size(1)==3
        && normal.size(0)==depth.numel() && alpha.numel()==depth.numel(),"invalid image dimensions");
    c10::cuda::CUDAGuard guard(depth.device());
    const int64_t pixels=depth.numel();
    auto valid=torch::empty({pixels},depth.options().dtype(torch::kBool));
    auto target=torch::empty({pixels,6},depth.options());
    auto omega=torch::empty({pixels},depth.options());
    if(pixels) targets_kernel<<<(pixels+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(
        normal.data_ptr<float>(),depth.data_ptr<float>(),alpha.data_ptr<float>(),valid.data_ptr<bool>(),
        target.data_ptr<float>(),omega.data_ptr<float>(),depth.size(1),depth.size(0),float(min_alpha));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {valid,target,omega};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("targets",&targets);}
