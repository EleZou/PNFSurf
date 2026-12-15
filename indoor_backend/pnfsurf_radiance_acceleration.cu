// All common views, original SH polynomials and FP32 arithmetic. No fast math.
// Batch cameras only to amortize edge-array traffic, preserving view sum order.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

__global__ void colors_kernel(const float* xyz, const float* sh, const float* centers,
    const bool* visible, float* colors, int64_t n, int k, int degree, int first) {
    const int64_t i = int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const int v = blockIdx.y, camera = first+v;
    if(i>=n) return;
    if(!visible[int64_t(camera)*n+i]) {
        for(int c=0;c<3;++c) colors[(int64_t(v)*n+i)*3+c]=0.f;
        return;
    }
    float x=xyz[i*3]-centers[camera*3], y=xyz[i*3+1]-centers[camera*3+1],
          z=xyz[i*3+2]-centers[camera*3+2];
    const float norm=fmaxf(sqrtf(x*x+y*y+z*z),1.e-8f);
    x=x/norm; y=y/norm; z=z/norm;
    const float xx=x*x, yy=y*y, zz=z*z, xy=x*y, yz=y*z, xz=x*z;
    #pragma unroll
    for(int c=0;c<3;++c) {
        const float* s=sh+i*k*3+c;
        float r=.28209479177387814f*s[0];
        if(degree>0) {
            r=r-.4886025119029199f*y*s[3]+.4886025119029199f*z*s[6]-.4886025119029199f*x*s[9];
        }
        if(degree>1) {
            r=r+1.0925484305920792f*xy*s[12]-1.0925484305920792f*yz*s[15]
                +.31539156525252005f*(2.f*zz-xx-yy)*s[18]
                -1.0925484305920792f*xz*s[21]+.5462742152960396f*(xx-yy)*s[24];
        }
        if(degree>2) {
            r=r-.5900435899266435f*y*(3.f*xx-yy)*s[27]
                +2.890611442640554f*xy*z*s[30]
                -.4570457994644658f*y*(4.f*zz-xx-yy)*s[33]
                +.3731763325901154f*z*(2.f*zz-3.f*xx-3.f*yy)*s[36]
                -.4570457994644658f*x*(4.f*zz-xx-yy)*s[39]
                +1.445305721320277f*z*(xx-yy)*s[42]
                -.5900435899266435f*x*(xx-3.f*yy)*s[45];
        }
        if(degree>3) {
            r=r+2.5033429417967046f*xy*(xx-yy)*s[48]
                -1.7701307697799304f*yz*(3.f*xx-yy)*s[51]
                +.9461746957575601f*xy*(7.f*zz-1.f)*s[54]
                -.6690465435572892f*yz*(7.f*zz-3.f)*s[57]
                +.10578554691520431f*(zz*(35.f*zz-30.f)+3.f)*s[60]
                -.6690465435572892f*xz*(7.f*zz-3.f)*s[63]
                +.47308734787878004f*(xx-yy)*(7.f*zz-1.f)*s[66]
                -1.7701307697799304f*xz*(xx-3.f*yy)*s[69]
                +.6258357354491761f*(xx*(xx-3.f*yy)-yy*(3.f*xx-yy))*s[72];
        }
        colors[(int64_t(v)*n+i)*3+c]=fmaxf(r+.5f,0.f);
    }
}

__global__ void edges_kernel(const int64_t* src,const int64_t* dst,const bool* vis,
    const float* colors,float* total,int64_t* counts,int64_t n,int64_t edges,
    int first,int batch,bool paper,float legacy_denom) {
    const int64_t e=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(e>=edges) return;
    const int64_t i=src[e],j=dst[e];
    float sum=total[e]; int64_t count=counts[e];
    for(int v=0;v<batch;++v) {
        if(vis[int64_t(first+v)*n+i] && vis[int64_t(first+v)*n+j]) {
            const float* a=colors+(int64_t(v)*n+i)*3;
            const float* b=colors+(int64_t(v)*n+j)*3;
            const float dx=a[0]-b[0],dy=a[1]-b[1],dz=a[2]-b[2];
            const float difference=dx*dx+dy*dy+dz*dz;
            sum+=paper?difference:expf(-difference/legacy_denom);
            ++count;
        }
    }
    total[e]=sum; counts[e]=count;
}

void accumulate(torch::Tensor xyz,torch::Tensor sh,torch::Tensor centers,
    torch::Tensor vis,torch::Tensor src,torch::Tensor dst,torch::Tensor colors,
    torch::Tensor total,torch::Tensor counts,int64_t degree,int64_t first,
    int64_t batch,bool paper,double legacy_denom) {
    for(auto t:{xyz,sh,centers,colors,total})
        TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type()==at::kFloat && t.device()==xyz.device(),"invalid FP32 radiance buffer");
    for(auto t:{src,dst,counts})
        TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type()==at::kLong && t.device()==xyz.device(),"invalid radiance index buffer");
    TORCH_CHECK(vis.is_cuda() && vis.is_contiguous() && vis.scalar_type()==at::kBool && vis.device()==xyz.device(),"invalid visibility");
    TORCH_CHECK(xyz.dim()==2 && xyz.size(1)==3 && sh.dim()==3 && sh.size(0)==xyz.size(0) && sh.size(2)==3,"invalid Gaussian shape");
    TORCH_CHECK(centers.dim()==2 && centers.size(1)==3 && vis.dim()==2 && vis.size(0)==centers.size(0) && vis.size(1)==xyz.size(0),"invalid view shape");
    TORCH_CHECK(degree>=0 && degree<=4 && sh.size(1)>=(degree+1)*(degree+1),"invalid SH degree");
    TORCH_CHECK(first>=0 && batch>0 && first+batch<=centers.size(0) && colors.numel()>=batch*xyz.size(0)*3,"invalid view batch");
    TORCH_CHECK(src.dim()==1 && dst.sizes()==src.sizes() && total.sizes()==src.sizes() && counts.sizes()==src.sizes(),"invalid edge shapes");
    c10::cuda::CUDAGuard guard(xyz.device());
    const auto stream=at::cuda::getCurrentCUDAStream();
    const int64_t n=xyz.size(0),edges=src.numel();
    if(n) colors_kernel<<<dim3((n+255)/256,batch),256,0,stream>>>(xyz.data_ptr<float>(),sh.data_ptr<float>(),centers.data_ptr<float>(),vis.data_ptr<bool>(),colors.data_ptr<float>(),n,sh.size(1),degree,first);
    if(edges) edges_kernel<<<(edges+255)/256,256,0,stream>>>(src.data_ptr<int64_t>(),dst.data_ptr<int64_t>(),vis.data_ptr<bool>(),colors.data_ptr<float>(),total.data_ptr<float>(),counts.data_ptr<int64_t>(),n,edges,first,batch,paper,float(legacy_denom));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("accumulate",&accumulate);}
