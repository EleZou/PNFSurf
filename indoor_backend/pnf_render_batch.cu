// Batched all-view replay. Same per-view kernels, independent per-view atomics;
// ordered FP32 view accumulation preserves the original numerical contract.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include "pnf_ambisur_alpha.h"

template<bool GRADIENT, bool COLLECT, int WARP, bool MASS=false>
__global__ void quadratic_kernel(const int64_t* descriptors,const float* field,
    float* gradient,float* energy,int64_t n,int max_tiles,float* mass=nullptr) {
    const int64_t* row=descriptors+int64_t(blockIdx.z)*11;
    const auto xy=(const float2*)row[0];const auto conic=(const float4*)row[1];
    const auto ranges=(const uint2*)row[2];const auto ids=(const unsigned*)row[3];
    const auto last=(const unsigned*)row[4];const auto alpha=(const float*)row[5];
    const auto valid=(const bool*)row[6];const auto target=(const float*)row[7];
    const auto omega=(const float*)row[8];const int W=row[9],H=row[10],tw=(W+15)/16;
    if(blockIdx.x>=tw || blockIdx.y>=(H+15)/16)return;
    if(GRADIENT)gradient+=int64_t(blockIdx.z)*n*6;
    if(COLLECT)energy+=int64_t(blockIdx.z)*max_tiles;
    if(MASS)mass+=int64_t(blockIdx.z)*n;
    const int lane=threadIdx.y*16+threadIdx.x;
    const int x=blockIdx.x*16+threadIdx.x,y=blockIdx.y*16+threadIdx.y,p=y*W+x;
    const bool inside=x<W && y<H, supported=inside && valid[p];
    bool done=!supported;
    const uint2 range=ranges[blockIdx.y*tw+blockIdx.x];
    const unsigned end=supported?last[p]:0;
    const float inv_alpha=supported?1.f/alpha[p]:0.f;
    const float pixel_mass=MASS && supported?omega[p]:0.f;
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
            energy[blockIdx.y*tw+blockIdx.x]=total;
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
                    if(MASS) {
                        float value=b*pixel_mass;
                        #pragma unroll
                        for(int offset=16;offset>0;offset/=2)
                            value+=__shfl_down_sync(0xffffffff,value,offset);
                        if((lane&31)==0)atomicAdd(mass+gi[j],value);
                    }
                } else if(active && b!=0.f) {
                    // Very sparse footprints do not benefit from thirty
                    // shuffle instructions. Preserve every contribution.
                    #pragma unroll
                    for(int ch=0;ch<6;++ch) atomicAdd(gradient+gi[j]*6+ch,b*v[ch]);
                    if(MASS)atomicAdd(mass+gi[j],b*pixel_mass);
                }
            } else if(b!=0.f) {
                #pragma unroll
                for(int ch=0;ch<6;++ch) atomicAdd(gradient+gi[j]*6+ch,b*v[ch]);
                if(MASS)atomicAdd(mass+gi[j],b*pixel_mass);
            }
        }
        __syncthreads();
    }
}

void quadratic(torch::Tensor descriptors,torch::Tensor field,
    torch::Tensor gradient,torch::Tensor energy,int64_t tw,int64_t th,
    bool do_gradient,bool collect) {
    for(auto t : {field,gradient,energy})
        TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type()==at::kFloat && t.device()==field.device(),"invalid float buffers");
    TORCH_CHECK(descriptors.is_cuda() && descriptors.device()==field.device() && descriptors.scalar_type()==at::kLong && descriptors.is_contiguous() && descriptors.dim()==2 && descriptors.size(1)==11,"invalid descriptors");
    TORCH_CHECK(tw>0 && th>0 && field.dim()==2 && field.size(1)==6,"invalid field/tiles");
    TORCH_CHECK(do_gradient || collect,"at least one output is required");
    int64_t views=descriptors.size(0),n=field.size(0);
    TORCH_CHECK(views>0 && views<=16 && gradient.numel()>=(do_gradient?views*n*6:1) && energy.numel()>=(collect?views*tw*th:1),"insufficient workspace");
    c10::cuda::CUDAGuard guard(field.device());
    dim3 grid(tw,th,views),block(16,16);
    auto stream=at::cuda::getCurrentCUDAStream();
    #define LAUNCH(G,C,R) quadratic_kernel<G,C,R><<<grid,block,0,stream>>>( \
        descriptors.data_ptr<int64_t>(),field.data_ptr<float>(),gradient.data_ptr<float>(),energy.data_ptr<float>(),n,tw*th)
    if(!do_gradient) {LAUNCH(false,true,false);}
    else if(collect) {LAUNCH(true,true,1);} else {LAUNCH(true,false,1);}
    #undef LAUNCH
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void quadratic_mass(torch::Tensor descriptors,torch::Tensor field,
    torch::Tensor gradient,torch::Tensor energy,torch::Tensor mass,int64_t tw,int64_t th) {
    for(auto t : {field,gradient,energy,mass})
        TORCH_CHECK(t.is_cuda() && t.device()==field.device() && t.is_contiguous() && t.scalar_type()==at::kFloat,"invalid float buffers");
    TORCH_CHECK(descriptors.is_cuda() && descriptors.device()==field.device() && descriptors.scalar_type()==at::kLong && descriptors.is_contiguous() && descriptors.dim()==2 && descriptors.size(1)==11,"invalid descriptors");
    TORCH_CHECK(tw>0 && th>0 && field.dim()==2 && field.size(1)==6,"invalid field/tiles");
    auto views=descriptors.size(0),n=field.size(0);
    TORCH_CHECK(views>0 && views<=16 && gradient.numel()==views*n*6 && mass.numel()==views*n && energy.numel()==views*tw*th,"invalid batch workspace");
    c10::cuda::CUDAGuard guard(field.device());auto stream=at::cuda::getCurrentCUDAStream();
    quadratic_kernel<true,true,1,true><<<dim3(tw,th,views),dim3(16,16),0,stream>>>(
        descriptors.data_ptr<int64_t>(),field.data_ptr<float>(),gradient.data_ptr<float>(),energy.data_ptr<float>(),n,tw*th,mass.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void accumulate_kernel(const float* input,float* output,int64_t count,int views) {
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=count)return;
    float sum=output[i];
    for(int v=0;v<views;++v)sum=__fadd_rn(sum,input[int64_t(v)*count+i]);
    output[i]=sum;
}
void accumulate(torch::Tensor input,torch::Tensor output,int64_t views) {
    TORCH_CHECK(input.is_cuda() && output.device()==input.device() && input.scalar_type()==at::kFloat && output.scalar_type()==at::kFloat && input.is_contiguous() && output.is_contiguous(),"invalid accumulation");
    TORCH_CHECK(views>0 && input.numel()==views*output.numel(),"invalid accumulation size");
    c10::cuda::CUDAGuard guard(input.device());auto stream=at::cuda::getCurrentCUDAStream();
    accumulate_kernel<<<(output.numel()+255)/256,256,0,stream>>>(input.data_ptr<float>(),output.data_ptr<float>(),output.numel(),views);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("quadratic",&quadratic);m.def("accumulate",&accumulate);m.def("quadratic_mass",&quadratic_mass);}
