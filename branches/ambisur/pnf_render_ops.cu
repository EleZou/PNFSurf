// Fixed physical alpha-compositing operator for rendering-aware PNF.
// Separate extension: never modifies or replaces diff_plane_rasterization._C.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include "pnf_ambisur_alpha.h"

template<bool WRITE>
__global__ void contributions(const float2* xy, const float4* conic,
    const uint2* ranges, const unsigned* ids, const unsigned* last,
    const bool* valid, int W, int H, int* counts, float* sums,
    const int64_t* offsets, int* columns, float* weights) {
    const int lane = threadIdx.y * 16 + threadIdx.x;
    const int x = blockIdx.x * 16 + threadIdx.x;
    const int y = blockIdx.y * 16 + threadIdx.y;
    const int p = y * W + x;
    const bool inside = x < W && y < H;
    bool done = !inside || !valid[p];
    const uint2 range = ranges[blockIdx.y * gridDim.x + blockIdx.x];
    __shared__ int gi[256];
    __shared__ float2 gx[256];
    __shared__ float4 gc[256];
    float T = 1.f, sum = 0.f;
    int count = 0;
    const unsigned end = inside ? last[p] : 0;
    for (unsigned base = range.x; base < range.y; base += 256) {
        if (__syncthreads_count(done) == 256) break;
        const unsigned pos = base + lane;
        if (pos < range.y) {
            const int i = ids[pos];
            gi[lane] = i; gx[lane] = xy[i]; gc[lane] = conic[i];
        }
        __syncthreads();
        for (unsigned j = 0; !done && j < min(256u, range.y - base); ++j) {
            // n_contrib is the last accepted contributor, NOT the number
            // of accepted splats. This also matches early termination.
            if (base + j - range.x >= end) { done = true; break; }
            const float2 q = gx[j]; const float4 c = gc[j];
            const float dx = q.x - x, dy = q.y - y;
            const float power = -.5f * (c.x*dx*dx + c.z*dy*dy) - c.y*dx*dy;
            if (power > 0.f) continue;
            const float alpha = min(.99f, c.w * expf(pnf_truncated_power(power)));
            if (alpha < 1.f/255.f) continue;
            const float nextT = T * (1.f-alpha);
            if (nextT < .0001f) { done = true; break; }
            const float nu = alpha*T;
            if (WRITE) {
                const int64_t k = offsets[p] + count;
                columns[k] = gi[j]; weights[k] = nu / sums[p];
            }
            sum += nu; ++count; T = nextT;
        }
        __syncthreads();
    }
    if (inside && !WRITE) { counts[p] = count; sums[p] = sum; }
}

__global__ void apply_csr(const int64_t* offsets, const int* cols,
    const float* weights, const float* input, float* output, int rows, int channels,
    bool transpose) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= rows) return;
    // Fixed small feature dimension; no truncation of the pixel support.
    float v[6] = {0,0,0,0,0,0};
    if (transpose) for (int c=0;c<channels;++c) v[c] = input[p*channels+c];
    for (int64_t k=offsets[p];k<offsets[p+1];++k) {
        const int i = cols[k]; const float b = weights[k];
        for (int c=0;c<channels;++c) {
            if (transpose) atomicAdd(output+i*channels+c, b*v[c]);
            else v[c] += b*input[i*channels+c];
        }
    }
    if (!transpose) for (int c=0;c<channels;++c) output[p*channels+c]=v[c];
}

void check(torch::Tensor t, at::ScalarType type) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type()==type,
        "PNF rendering operator expects contiguous CUDA tensors with exact dtypes");
}

std::vector<torch::Tensor> extract(torch::Tensor xy, torch::Tensor conic,
    torch::Tensor ranges, torch::Tensor ids, torch::Tensor last,
    torch::Tensor valid, int64_t W, int64_t H, int64_t max_bytes) {
    check(xy,at::kFloat); check(conic,at::kFloat); check(ranges,at::kInt);
    check(ids,at::kInt); check(last,at::kInt); check(valid,at::kBool);
    TORCH_CHECK(valid.numel()==W*H && last.numel()==W*H && W>0 && H>0, "bad image shape");
    TORCH_CHECK(xy.numel()%2==0 && conic.numel()==xy.numel()*2, "bad Gaussian buffers");
    c10::cuda::CUDAGuard guard(xy.device());
    auto stream=at::cuda::getCurrentCUDAStream();
    auto counts=torch::empty({W*H},ids.options());
    auto sums=torch::empty({W*H},xy.options());
    dim3 grid((W+15)/16,(H+15)/16), block(16,16);
    contributions<false><<<grid,block,0,stream>>>(
        (float2*)xy.data_ptr<float>(),(float4*)conic.data_ptr<float>(),
        (uint2*)ranges.data_ptr<int>(),(unsigned*)ids.data_ptr<int>(),
        (unsigned*)last.data_ptr<int>(),valid.data_ptr<bool>(),W,H,
        counts.data_ptr<int>(),sums.data_ptr<float>(),nullptr,nullptr,nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto offsets=torch::cat({torch::zeros({1},counts.options().dtype(at::kLong)),
        counts.cumsum(0,at::kLong)},0);
    const int64_t nnz=offsets[-1].item<int64_t>();
    TORCH_CHECK(nnz <= max_bytes/8, "PNF single-view contribution memory guard exceeded: ", nnz*8,
        " bytes. No pixel sampling or support truncation was applied.");
    auto columns=torch::empty({nnz},ids.options());
    auto weights=torch::empty({nnz},xy.options());
    contributions<true><<<grid,block,0,stream>>>(
        (float2*)xy.data_ptr<float>(),(float4*)conic.data_ptr<float>(),
        (uint2*)ranges.data_ptr<int>(),(unsigned*)ids.data_ptr<int>(),
        (unsigned*)last.data_ptr<int>(),valid.data_ptr<bool>(),W,H,
        counts.data_ptr<int>(),sums.data_ptr<float>(),offsets.data_ptr<int64_t>(),
        columns.data_ptr<int>(),weights.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {offsets,columns,weights,sums};
}

torch::Tensor apply(torch::Tensor offsets,torch::Tensor cols,torch::Tensor weights,
    torch::Tensor input,int64_t n,bool transpose) {
    check(offsets,at::kLong); check(cols,at::kInt); check(weights,at::kFloat); check(input,at::kFloat);
    TORCH_CHECK(input.dim()==2 && input.size(1)>0 && input.size(1)<=6,"channels must be 1..6");
    const int64_t rows=offsets.numel()-1, channels=input.size(1);
    TORCH_CHECK(input.size(0)==(transpose?rows:n), "bad operator input shape");
    c10::cuda::CUDAGuard guard(input.device());
    auto out=torch::zeros({transpose?n:rows,channels},input.options());
    if (rows) apply_csr<<<(rows+127)/128,128,0,at::cuda::getCurrentCUDAStream()>>>(
        offsets.data_ptr<int64_t>(),cols.data_ptr<int>(),weights.data_ptr<float>(),
        input.data_ptr<float>(),out.data_ptr<float>(),rows,channels,transpose);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// Matrix-free replay of a FIXED rasterization. The compact tile buffers,
// normalization alpha and pixel mask are immutable throughout one solve.
template<bool TRANSPOSE>
__global__ void replay_kernel(const float2* xy,const float4* conic,
    const uint2* ranges,const unsigned* ids,const unsigned* last,
    const float* alpha,const bool* valid,int W,int H,int channels,
    const float* input,float* output) {
    const int lane=threadIdx.y*16+threadIdx.x;
    const int x=blockIdx.x*16+threadIdx.x, y=blockIdx.y*16+threadIdx.y;
    const int p=y*W+x;
    const bool inside=x<W && y<H;
    bool done=!inside || !valid[p];
    const uint2 range=ranges[blockIdx.y*gridDim.x+blockIdx.x];
    const unsigned end=inside?last[p]:0;
    __shared__ int gi[256];
    __shared__ float2 gx[256];
    __shared__ float4 gc[256];
    __shared__ float feature[256*6];
    float T=1.f,v[6]={0,0,0,0,0,0};
    const float inv_alpha=!done?1.f/alpha[p]:0.f;
    if (TRANSPOSE && !done) for(int c=0;c<channels;++c) v[c]=input[p*channels+c];
    for(unsigned base=range.x;base<range.y;base+=256) {
        if(__syncthreads_count(done)==256) break;
        const unsigned pos=base+lane;
        if(pos<range.y) {
            const int i=ids[pos]; gi[lane]=i;gx[lane]=xy[i];gc[lane]=conic[i];
            if(!TRANSPOSE) for(int c=0;c<channels;++c) feature[lane*6+c]=input[i*channels+c];
        }
        __syncthreads();
        for(unsigned j=0;!done && j<min(256u,range.y-base);++j) {
            if(base+j-range.x>=end) {done=true;break;}
            const float2 q=gx[j];const float4 c=gc[j];
            const float dx=q.x-x,dy=q.y-y;
            const float power=-.5f*(c.x*dx*dx+c.z*dy*dy)-c.y*dx*dy;
            if(power>0.f) continue;
            const float a=min(.99f,c.w*expf(pnf_truncated_power(power)));
            if(a<1.f/255.f) continue;
            const float nextT=T*(1.f-a);
            if(nextT<.0001f) {done=true;break;}
            const float b=(a*T)*inv_alpha;
            for(int ch=0;ch<channels;++ch) {
                if(TRANSPOSE) atomicAdd(output+gi[j]*channels+ch,b*v[ch]);
                else v[ch]+=b*feature[j*6+ch];
            }
            T=nextT;
        }
        __syncthreads();
    }
    if(!TRANSPOSE && inside) for(int c=0;c<channels;++c) output[p*channels+c]=v[c];
}

torch::Tensor replay(torch::Tensor xy,torch::Tensor conic,torch::Tensor ranges,
    torch::Tensor ids,torch::Tensor last,torch::Tensor alpha,torch::Tensor valid,
    torch::Tensor input,int64_t W,int64_t H,int64_t n,bool transpose) {
    check(xy,at::kFloat);check(conic,at::kFloat);check(ranges,at::kInt);
    check(ids,at::kInt);check(last,at::kInt);check(alpha,at::kFloat);check(valid,at::kBool);check(input,at::kFloat);
    TORCH_CHECK(input.dim()==2 && input.size(1)>0 && input.size(1)<=6,"bad feature dimensions");
    TORCH_CHECK(input.size(0)==(transpose?W*H:n),"bad replay input dimensions");
    c10::cuda::CUDAGuard guard(xy.device());
    auto output=torch::zeros({transpose?n:W*H,input.size(1)},input.options());
    dim3 grid((W+15)/16,(H+15)/16),block(16,16);
    if(transpose) replay_kernel<true><<<grid,block,0,at::cuda::getCurrentCUDAStream()>>>(
        (float2*)xy.data_ptr<float>(),(float4*)conic.data_ptr<float>(),(uint2*)ranges.data_ptr<int>(),
        (unsigned*)ids.data_ptr<int>(),(unsigned*)last.data_ptr<int>(),alpha.data_ptr<float>(),
        valid.data_ptr<bool>(),W,H,input.size(1),input.data_ptr<float>(),output.data_ptr<float>());
    else replay_kernel<false><<<grid,block,0,at::cuda::getCurrentCUDAStream()>>>(
        (float2*)xy.data_ptr<float>(),(float4*)conic.data_ptr<float>(),(uint2*)ranges.data_ptr<int>(),
        (unsigned*)ids.data_ptr<int>(),(unsigned*)last.data_ptr<int>(),alpha.data_ptr<float>(),
        valid.data_ptr<bool>(),W,H,input.size(1),input.data_ptr<float>(),output.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("extract",&extract); m.def("apply",&apply);m.def("replay",&replay);
}
