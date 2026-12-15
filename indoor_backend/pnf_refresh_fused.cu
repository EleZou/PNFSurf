// R8: accumulate B^T omega alongside the existing six-component adjoint.
// Original forward, support, FP32, normalization, and per-view gradient sums.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include "pnf_ambisur_alpha.h"

template<bool GRADIENT, bool COLLECT, int WARP>
__global__ void quadratic_kernel(const float2* xy, const float4* conic,
    const uint2* ranges, const unsigned* ids, const unsigned* last,
    const float* alpha, const bool* valid, const float* target, const float* omega,
    const float* field, float* gradient, float* energy, float* mass, int W, int H) {
    const int lane=threadIdx.y*16+threadIdx.x;
    const int x=blockIdx.x*16+threadIdx.x,y=blockIdx.y*16+threadIdx.y,p=y*W+x;
    const bool inside=x<W && y<H, supported=inside && valid[p];
    bool done=!supported;
    const uint2 range=ranges[blockIdx.y*gridDim.x+blockIdx.x];
    const unsigned end=supported?last[p]:0;
    const float inv_alpha=supported?1.f/alpha[p]:0.f;
    const float pixel_mass=supported?omega[p]:0.f;
    __shared__ int gi[256];
    __shared__ float2 gx[256];
    __shared__ float4 gc[256];
    __shared__ float feature[256*6];
    float T=1.f,v[6]={0,0,0,0,0,0};
    for(unsigned base=range.x;base<range.y;base+=256) {
        if(__syncthreads_count(done)==256) break;
        const unsigned pos=base+lane;
        if(pos<range.y) {
            const int i=ids[pos];gi[lane]=i;gx[lane]=xy[i];gc[lane]=conic[i];
            #pragma unroll
            for(int c=0;c<6;++c) feature[lane*6+c]=field[i*6+c];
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
            #pragma unroll
            for(int ch=0;ch<6;++ch) v[ch]+=b*feature[j*6+ch];
            T=nextT;
        }
        __syncthreads();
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
        if((lane&31)==0) feature[lane/32]=e;
        __syncthreads();
        if(lane==0) {
            float total=0.f;
            #pragma unroll
            for(int w=0;w<8;++w) total+=feature[w];
            energy[blockIdx.y*gridDim.x+blockIdx.x]=total;
        }
        __syncthreads();
    }
    if(!GRADIENT) return;
    T=1.f;done=!supported;
    for(unsigned base=range.x;base<range.y;base+=256) {
        if(__syncthreads_count(done)==256) break;
        const unsigned pos=base+lane;
        if(pos<range.y) {
            const int i=ids[pos];gi[lane]=i;gx[lane]=xy[i];gc[lane]=conic[i];
        }
        __syncthreads();
        for(unsigned j=0;j<min(256u,range.y-base);++j) {
            if(WARP && __all_sync(0xffffffff,done)) break;
            if(!WARP && done) break;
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
                            const float nextT=T*(1.f-a);
                            if(nextT<.0001f) done=true;
                            else {b=(a*T)*inv_alpha;T=nextT;}
                        }
                    }
                }
            }
            if(WARP) {
                const unsigned active=__ballot_sync(0xffffffff,b!=0.f);
                if(active && (WARP==1 || __popc(active)>2)) {
                    #pragma unroll
                    for(int ch=0;ch<6;++ch) {
                        float value=b*v[ch];
                        #pragma unroll
                        for(int offset=16;offset>0;offset/=2)
                            value+=__shfl_down_sync(0xffffffff,value,offset);
                        if((lane&31)==0) atomicAdd(gradient+gi[j]*6+ch,value);
                    }
                    float value=b*pixel_mass;
                    #pragma unroll
                    for(int offset=16;offset>0;offset/=2)
                        value+=__shfl_down_sync(0xffffffff,value,offset);
                    if((lane&31)==0) atomicAdd(mass+gi[j],value);
                } else if(active && b!=0.f) {
                    // Very sparse footprints do not benefit from thirty
                    // shuffle instructions. Preserve every contribution.
                    #pragma unroll
                    for(int ch=0;ch<6;++ch) atomicAdd(gradient+gi[j]*6+ch,b*v[ch]);
                    atomicAdd(mass+gi[j],b*pixel_mass);
                }
            } else if(b!=0.f) {
                #pragma unroll
                for(int ch=0;ch<6;++ch) atomicAdd(gradient+gi[j]*6+ch,b*v[ch]);
                atomicAdd(mass+gi[j],b*pixel_mass);
            }
        }
        __syncthreads();
    }
}

void quadratic(torch::Tensor xy,torch::Tensor conic,torch::Tensor ranges,
    torch::Tensor ids,torch::Tensor last,torch::Tensor alpha,torch::Tensor valid,
    torch::Tensor target,torch::Tensor omega,torch::Tensor field,
    torch::Tensor gradient,torch::Tensor energy,torch::Tensor mass,int64_t W,int64_t H,
    bool do_gradient,bool collect,bool warp,bool adaptive) {
    for(auto t : {xy,conic,alpha,target,omega,field,gradient,energy,mass})
        TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type()==at::kFloat && t.device()==field.device(),"invalid float buffers");
    for(auto t : {ranges,ids,last})
        TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type()==at::kInt && t.device()==field.device(),"invalid integer buffers");
    TORCH_CHECK(valid.is_cuda() && valid.is_contiguous() && valid.scalar_type()==at::kBool && valid.device()==field.device(),"invalid validity mask");
    TORCH_CHECK(W>0 && H>0 && field.dim()==2 && field.size(1)==6 && gradient.sizes()==field.sizes(),"invalid field");
    TORCH_CHECK(do_gradient && mass.numel()==field.size(0),"mass fusion requires gradient and N-element output");
    TORCH_CHECK(alpha.numel()==W*H && last.numel()==W*H && valid.numel()==W*H && omega.numel()==W*H && target.numel()==6*W*H,"invalid image buffers");
    TORCH_CHECK(xy.numel()==2*field.size(0) && conic.numel()==4*field.size(0),"invalid Gaussian buffers");
    TORCH_CHECK(ranges.numel()>=2*((W+15)/16)*((H+15)/16) && (!collect || energy.numel()==((W+15)/16)*((H+15)/16)),"invalid tile buffers");
    c10::cuda::CUDAGuard guard(field.device());
    dim3 grid((W+15)/16,(H+15)/16),block(16,16);
    auto stream=at::cuda::getCurrentCUDAStream();
    #define LAUNCH(G,C,R) quadratic_kernel<G,C,R><<<grid,block,0,stream>>>( \
        (float2*)xy.data_ptr<float>(),(float4*)conic.data_ptr<float>(),(uint2*)ranges.data_ptr<int>(), \
        (unsigned*)ids.data_ptr<int>(),(unsigned*)last.data_ptr<int>(),alpha.data_ptr<float>(), \
        valid.data_ptr<bool>(),target.data_ptr<float>(),omega.data_ptr<float>(),field.data_ptr<float>(), \
        gradient.data_ptr<float>(),energy.data_ptr<float>(),mass.data_ptr<float>(),W,H)
    if(!do_gradient) {LAUNCH(false,true,false);}
    else if(adaptive) {
        if(collect) {LAUNCH(true,true,2);} else {LAUNCH(true,false,2);}
    }
    else if(warp) {
        if(collect) {LAUNCH(true,true,true);} else {LAUNCH(true,false,true);}
    } else {
        if(collect) {LAUNCH(true,true,false);} else {LAUNCH(true,false,false);}
    }
    #undef LAUNCH
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("quadratic",&quadratic);}
