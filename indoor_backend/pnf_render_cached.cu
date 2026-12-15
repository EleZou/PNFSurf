// Exact FP32 physical weights, compacted within each 32-pixel warp.
// Rebuilt for each frozen objective, never shared across Gaussian updates.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include "pnf_ambisur_alpha.h"

template<bool WRITE>
__global__ void cache_kernel(const float2* xy, const float4* conic,
    const uint2* ranges, const unsigned* ids, const unsigned* last,
    const float* alpha, const bool* valid, int W, int H,
    int* record_counts, int* weight_counts, const int* roff, const int* woff,
    int* gaussian, unsigned* masks, int* starts, float* weights) {
    const int lane=threadIdx.x, warp=lane>>5, wl=lane&31;
    const int tile=blockIdx.x, tw=(W+15)/16, group=tile*8+warp;
    const int x=(tile%tw)*16+(lane&15),y=(tile/tw)*16+(lane>>4),p=y*W+x;
    const bool supported=x<W && y<H && valid[p];
    bool done=!supported;
    const unsigned end=supported?last[p]:0;
    const float inv_alpha=supported?1.f/alpha[p]:0.f;
    const uint2 range=ranges[tile];
    __shared__ int gi[256];
    __shared__ float2 gx[256];
    __shared__ float4 gc[256];
    float T=1.f; int records=0,count=0;
    const int rbase=WRITE?roff[group]:0,wbase=WRITE?woff[group]:0;
    for(unsigned base=range.x;base<range.y;base+=256) {
        if(__syncthreads_count(done)==256) break;
        const unsigned pos=base+lane;
        if(pos<range.y) {
            const int i=ids[pos];gi[lane]=i;gx[lane]=xy[i];gc[lane]=conic[i];
        }
        __syncthreads();
        for(unsigned j=0;j<min(256u,range.y-base);++j) {
            if(__all_sync(0xffffffff,done)) break;
            float b=0.f;
            if(!done) {
                if(base+j-range.x>=end) done=true;
                else {
                    const float2 q=gx[j];const float4 c=gc[j];
                    const float dx=q.x-x,dy=q.y-y;
                    const float power=-.5f*(c.x*dx*dx+c.z*dy*dy)-c.y*dx*dy;
                    if(power<=0.f) {
                        const float a=min(.99f,c.w*expf(pnf_truncated_power(power)));
                        if(a>=1.f/255.f) {
                            const float nt=T*(1.f-a);
                            if(nt<.0001f) done=true;
                            else {b=(a*T)*inv_alpha;T=nt;}
                        }
                    }
                }
            }
            const unsigned mask=__ballot_sync(0xffffffff,b!=0.f);
            if(mask) {
                if(WRITE) {
                    if(wl==0) {gaussian[rbase+records]=gi[j];masks[rbase+records]=mask;starts[rbase+records]=wbase+count;}
                    if(b!=0.f) weights[wbase+count+__popc(mask&((1u<<wl)-1u))]=b;
                }
                ++records;count+=__popc(mask);
            }
        }
        __syncthreads();
    }
    if(!WRITE && wl==0) {record_counts[group]=records;weight_counts[group]=count;}
}

template<bool GRADIENT,bool COLLECT>
__global__ void cached_quadratic(const int* roff,const int* gaussian,
    const unsigned* masks,const int* starts,const float* weights,
    const bool* valid,const float* target,const float* omega,const float* field,
    float* gradient,float* energy,int W,int H) {
    const int lane=threadIdx.x,wl=lane&31,group=blockIdx.x*8+(lane>>5);
    const int tile=blockIdx.x,tw=(W+15)/16;
    const int x=(tile%tw)*16+(lane&15),y=(tile/tw)*16+(lane>>4),p=y*W+x;
    const bool supported=x<W && y<H && valid[p];
    const int begin=roff[group],end=roff[group+1];
    const unsigned bit=1u<<wl,lower=bit-1u;
    float v[6]={0,0,0,0,0,0};
    for(int r=begin;r<end;++r) {
        const unsigned mask=masks[r];
        if(mask&bit) {
            const int i=gaussian[r];
            const float b=weights[starts[r]+__popc(mask&lower)];
            #pragma unroll
            for(int c=0;c<6;++c) v[c]+=b*field[i*6+c];
        }
    }
    float e=0.f;
    #pragma unroll
    for(int c=0;c<6;++c) {
        const float residual=supported?v[c]-target[p*6+c]:0.f;
        v[c]=supported?residual*omega[p]:0.f;
        if(COLLECT) e+=.5f*residual*v[c];
    }
    if(COLLECT) {
        #pragma unroll
        for(int offset=16;offset>0;offset/=2) e+=__shfl_down_sync(0xffffffff,e,offset);
        __shared__ float subtotal[8];
        if(wl==0) subtotal[lane>>5]=e;
        __syncthreads();
        if(lane==0) {
            float total=0.f;
            #pragma unroll
            for(int w=0;w<8;++w) total+=subtotal[w];
            energy[tile]=total;
        }
    }
    if(!GRADIENT) return;
    for(int r=begin;r<end;++r) {
        const unsigned mask=masks[r];
        const float b=(mask&bit)?weights[starts[r]+__popc(mask&lower)]:0.f;
        const int i=gaussian[r];
        #pragma unroll
        for(int c=0;c<6;++c) {
            float value=b*v[c];
            #pragma unroll
            for(int offset=16;offset>0;offset/=2) value+=__shfl_down_sync(0xffffffff,value,offset);
            if(wl==0) atomicAdd(gradient+i*6+c,value);
        }
    }
}

void check(const torch::Tensor& t,at::ScalarType type,const torch::Tensor& reference) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type()==type && t.device()==reference.device(),"Invalid cached rendering buffer");
}

std::vector<torch::Tensor> prepare(torch::Tensor xy,torch::Tensor conic,torch::Tensor ranges,
    torch::Tensor ids,torch::Tensor last,torch::Tensor alpha,torch::Tensor valid,int64_t W,int64_t H) {
    for(auto t:{xy,conic,alpha}) check(t,at::kFloat,xy);
    for(auto t:{ranges,ids,last}) check(t,at::kInt,xy);
    check(valid,at::kBool,xy);
    const int64_t tiles=((W+15)/16)*((H+15)/16);
    TORCH_CHECK(W>0 && H>0 && alpha.numel()==W*H && valid.numel()==W*H && last.numel()==W*H,"Bad cache image size");
    TORCH_CHECK(xy.numel()%2==0 && conic.numel()==2*xy.numel() && ranges.numel()>=2*tiles,"Bad cache geometry size");
    c10::cuda::CUDAGuard guard(xy.device());auto stream=at::cuda::getCurrentCUDAStream();
    auto nr=torch::empty({tiles*8},ids.options()),nw=torch::empty_like(nr);
    cache_kernel<false><<<tiles,256,0,stream>>>((float2*)xy.data_ptr<float>(),(float4*)conic.data_ptr<float>(),
        (uint2*)ranges.data_ptr<int>(),(unsigned*)ids.data_ptr<int>(),(unsigned*)last.data_ptr<int>(),
        alpha.data_ptr<float>(),valid.data_ptr<bool>(),W,H,nr.data_ptr<int>(),nw.data_ptr<int>(),nullptr,nullptr,nullptr,nullptr,nullptr,nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto ro=torch::cat({torch::zeros({1},nr.options().dtype(at::kLong)),nr.cumsum(0,at::kLong)});
    auto wo=torch::cat({torch::zeros({1},nw.options().dtype(at::kLong)),nw.cumsum(0,at::kLong)});
    TORCH_CHECK(ro[-1].item<int64_t>()<INT_MAX && wo[-1].item<int64_t>()<INT_MAX,"Cache view exceeds int32 index limit");
    return {ro.to(at::kInt),wo.to(at::kInt)};
}

std::vector<torch::Tensor> fill(torch::Tensor xy,torch::Tensor conic,torch::Tensor ranges,
    torch::Tensor ids,torch::Tensor last,torch::Tensor alpha,torch::Tensor valid,
    torch::Tensor ro,torch::Tensor wo,int64_t W,int64_t H,int64_t budget) {
    c10::cuda::CUDAGuard guard(xy.device());auto stream=at::cuda::getCurrentCUDAStream();
    const int64_t nr=ro[-1].item<int>(),nw=wo[-1].item<int>(),tiles=((W+15)/16)*((H+15)/16);
    TORCH_CHECK(nr>=0 && nw>=0 && 12*nr+4*nw+4*ro.numel()<=budget,"Cache memory budget exceeded");
    auto gaussian=torch::empty({nr},ids.options()),masks=torch::empty_like(gaussian),starts=torch::empty_like(gaussian);
    auto weights=torch::empty({nw},xy.options());
    cache_kernel<true><<<tiles,256,0,stream>>>((float2*)xy.data_ptr<float>(),(float4*)conic.data_ptr<float>(),
        (uint2*)ranges.data_ptr<int>(),(unsigned*)ids.data_ptr<int>(),(unsigned*)last.data_ptr<int>(),
        alpha.data_ptr<float>(),valid.data_ptr<bool>(),W,H,nullptr,nullptr,ro.data_ptr<int>(),wo.data_ptr<int>(),
        gaussian.data_ptr<int>(),(unsigned*)masks.data_ptr<int>(),starts.data_ptr<int>(),weights.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();return {ro,gaussian,masks,starts,weights};
}

void quadratic(torch::Tensor ro,torch::Tensor gaussian,torch::Tensor masks,torch::Tensor starts,
    torch::Tensor weights,torch::Tensor valid,torch::Tensor target,torch::Tensor omega,torch::Tensor field,
    torch::Tensor gradient,torch::Tensor energy,int64_t W,int64_t H,bool grad,bool collect) {
    for(auto t:{ro,gaussian,masks,starts}) check(t,at::kInt,field);
    for(auto t:{weights,target,omega,field,gradient,energy}) check(t,at::kFloat,field);
    check(valid,at::kBool,field);
    const int64_t tiles=((W+15)/16)*((H+15)/16);
    TORCH_CHECK(W>0 && H>0 && ro.numel()==tiles*8+1 && masks.numel()==gaussian.numel() && starts.numel()==gaussian.numel(),"Bad cache shape");
    TORCH_CHECK(field.dim()==2 && field.size(1)==6 && gradient.sizes()==field.sizes(),"Bad cache field shape");
    TORCH_CHECK(valid.numel()==W*H && omega.numel()==W*H && target.numel()==6*W*H && (!collect || energy.numel()==tiles),"Bad cache target shape");
    c10::cuda::CUDAGuard guard(field.device());auto stream=at::cuda::getCurrentCUDAStream();
    #define LAUNCH(G,C) cached_quadratic<G,C><<<tiles,256,0,stream>>>(ro.data_ptr<int>(),gaussian.data_ptr<int>(), \
        (unsigned*)masks.data_ptr<int>(),starts.data_ptr<int>(),weights.data_ptr<float>(),valid.data_ptr<bool>(), \
        target.data_ptr<float>(),omega.data_ptr<float>(),field.data_ptr<float>(),gradient.data_ptr<float>(),energy.data_ptr<float>(),W,H)
    if(!grad) {LAUNCH(false,true);}
    else if(collect) {LAUNCH(true,true);} else {LAUNCH(true,false);}
    #undef LAUNCH
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("prepare",&prepare);m.def("fill",&fill);m.def("quadratic",&quadratic);}
