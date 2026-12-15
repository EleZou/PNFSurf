// Full PNF edge equations, with contiguous source-segment warp aggregation.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

namespace {
template<bool COLLECT>
__global__ void edge_kernel(const float* field,const int64_t* Src,const int64_t* Dst,
    const float* Weight,const float* Smooth,const float* Direction,float* gradient,
    float* partial,int64_t E,float beta_s,float beta_t,float beta_q) {
    const int64_t e=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const bool valid=e<E;
    const int64_t src=valid?Src[e]:0,dst=valid?Dst[e]:0;
    const float regularized=valid?Weight[e]*Smooth[e]:0.f;
    const float mi0=field[src*9+0];
    const float mi1=field[src*9+1];
    const float mi2=field[src*9+2];
    const float mi3=field[src*9+3];
    const float mi4=field[src*9+4];
    const float mi5=field[src*9+5];
    const float mi6=field[src*9+6];
    const float mi7=field[src*9+7];
    const float mi8=field[src*9+8];
    const float mj0=field[dst*9+0];
    const float mj1=field[dst*9+1];
    const float mj2=field[dst*9+2];
    const float mj3=field[dst*9+3];
    const float mj4=field[dst*9+4];
    const float mj5=field[dst*9+5];
    const float mj6=field[dst*9+6];
    const float mj7=field[dst*9+7];
    const float mj8=field[dst*9+8];
    const float d0=valid?Direction[e*3+0]:0.f;
    const float d1=valid?Direction[e*3+1]:0.f;
    const float d2=valid?Direction[e*3+2]:0.f;
    float diff0 = mi0 - mj0;
    float diff1 = mi1 - mj1;
    float diff2 = mi2 - mj2;
    float diff3 = mi3 - mj3;
    float diff4 = mi4 - mj4;
    float diff5 = mi5 - mj5;
    float diff6 = mi6 - mj6;
    float diff7 = mi7 - mj7;
    float diff8 = mi8 - mj8;
    float midpoint0 = mi0 + mj0;
    float midpoint1 = mi1 + mj1;
    float midpoint2 = mi2 + mj2;
    float midpoint3 = mi3 + mj3;
    float midpoint4 = mi4 + mj4;
    float midpoint5 = mi5 + mj5;
    float midpoint6 = mi6 + mj6;
    float midpoint7 = mi7 + mj7;
    float midpoint8 = mi8 + mj8;
    float m0 = midpoint0 * d0 + midpoint1 * d1 + midpoint2 * d2;
    float m1 = midpoint3 * d0 + midpoint4 * d1 + midpoint5 * d2;
    float m2 = midpoint6 * d0 + midpoint7 * d1 + midpoint8 * d2;
    float tangent_scale = beta_t * regularized;
    float tangent0 = tangent_scale * m0 * d0;
    float tangent1 = tangent_scale * 0.5f * (m0 * d1 + m1 * d0);
    float tangent2 = tangent_scale * 0.5f * (m0 * d2 + m2 * d0);
    float tangent3 = tangent_scale * 0.5f * (m1 * d0 + m0 * d1);
    float tangent4 = tangent_scale * m1 * d1;
    float tangent5 = tangent_scale * 0.5f * (m1 * d2 + m2 * d1);
    float tangent6 = tangent_scale * 0.5f * (m2 * d0 + m0 * d2);
    float tangent7 = tangent_scale * 0.5f * (m2 * d1 + m1 * d2);
    float tangent8 = tangent_scale * m2 * d2;
    float grad0 = beta_s * regularized * diff0 + tangent0;
    float grad1 = beta_s * regularized * diff1 + tangent1;
    float grad2 = beta_s * regularized * diff2 + tangent2;
    float grad3 = beta_s * regularized * diff3 + tangent3;
    float grad4 = beta_s * regularized * diff4 + tangent4;
    float grad5 = beta_s * regularized * diff5 + tangent5;
    float grad6 = beta_s * regularized * diff6 + tangent6;
    float grad7 = beta_s * regularized * diff7 + tangent7;
    float grad8 = beta_s * regularized * diff8 + tangent8;
    float midpoint_value = ( diff0 * d0 * d0 + diff1 * d0 * d1 + diff2 * d0 * d2 + diff3 * d1 * d0 + diff4 * d1 * d1 + diff5 * d1 * d2 + diff6 * d2 * d0 + diff7 * d2 * d1 + diff8 * d2 * d2 );
    float value = beta_q * (regularized * midpoint_value);
    grad0 = grad0 + value * d0 * d0;
    grad1 = grad1 + value * d0 * d1;
    grad2 = grad2 + value * d0 * d2;
    grad3 = grad3 + value * d1 * d0;
    grad4 = grad4 + value * d1 * d1;
    grad5 = grad5 + value * d1 * d2;
    grad6 = grad6 + value * d2 * d0;
    grad7 = grad7 + value * d2 * d1;
    grad8 = grad8 + value * d2 * d2;
    float gi[9]={grad0,grad1,grad2,grad3,grad4,grad5,grad6,grad7,grad8};
    float gj[9]={-grad0+2.f*tangent0,-grad1+2.f*tangent1,-grad2+2.f*tangent2,-grad3+2.f*tangent3,-grad4+2.f*tangent4,-grad5+2.f*tangent5,-grad6+2.f*tangent6,-grad7+2.f*tangent7,-grad8+2.f*tangent8};
    const int lane=threadIdx.x&31;
    const int source=valid?int(src):-1-lane;
    const int previous=__shfl_up_sync(0xffffffffu,source,1);
    const bool leader=lane==0 || source!=previous;
    const unsigned boundaries=__ballot_sync(0xffffffffu,leader);
    const unsigned later=lane==31?0u:boundaries&(0xffffffffu<<(lane+1));
    const int end=later?__ffs(later)-1:32;
    #pragma unroll
    for(int offset=16;offset>0;offset>>=1) {
        #pragma unroll
        for(int c=0;c<9;++c) {
            const float other=__shfl_down_sync(0xffffffffu,gi[c],offset);
            if(lane+offset<end)gi[c]+=other;
        }
    }
    if(valid) {
        #pragma unroll
        for(int c=0;c<9;++c) {
            if(leader)atomicAdd(gradient+src*9+c,gi[c]);
            atomicAdd(gradient+dst*9+c,gj[c]);
        }
    }
    if(COLLECT) {
        float eh=0.f,et=0.f,eq=0.f;
        float hessian = 0.5f * beta_s * regularized * ( diff0 * diff0 + diff1 * diff1 + diff2 * diff2 + diff3 * diff3 + diff4 * diff4 + diff5 * diff5 + diff6 * diff6 + diff7 * diff7 + diff8 * diff8 );
        float mid_gradient = 0.5f * beta_t * regularized * ( m0 * m0 + m1 * m1 + m2 * m2 );
        float mid_value_energy = 0.5f * beta_q * regularized * midpoint_value * midpoint_value;
        eh=valid?hessian:0.f;et=valid?mid_gradient:0.f;eq=valid?mid_value_energy:0.f;
        #pragma unroll
        for(int offset=16;offset>0;offset>>=1) {
            eh+=__shfl_down_sync(0xffffffffu,eh,offset);
            et+=__shfl_down_sync(0xffffffffu,et,offset);
            eq+=__shfl_down_sync(0xffffffffu,eq,offset);
        }
        __shared__ float reduced[8*3];
        const int warp=threadIdx.x>>5;
        if(lane==0){reduced[warp*3]=eh;reduced[warp*3+1]=et;reduced[warp*3+2]=eq;}
        __syncthreads();
        if(threadIdx.x<3) {
            float sum=0.f;
            for(int w=0;w<int(blockDim.x)/32;++w)sum+=reduced[w*3+threadIdx.x];
            partial[blockIdx.x*3+threadIdx.x]=sum;
        }
    }
}
} // namespace

torch::Tensor edge_gradient(torch::Tensor field,torch::Tensor src,torch::Tensor dst,
    torch::Tensor weight,torch::Tensor smooth,torch::Tensor direction,torch::Tensor gradient,
    double beta_s,double beta_t,double beta_q,bool collect,int block) {
    c10::cuda::CUDAGuard guard(field.device());
    TORCH_CHECK(block==128 || block==256,"Expected 128 or 256 threads");
    const int64_t e=src.numel(),blocks=(e+block-1)/block;
    auto partial=torch::empty({collect?blocks:0,3},field.options());
    if(e) {
        auto stream=at::cuda::getCurrentCUDAStream();
        if(collect)edge_kernel<true><<<blocks,block,0,stream>>>(field.data_ptr<float>(),
            src.data_ptr<int64_t>(),dst.data_ptr<int64_t>(),weight.data_ptr<float>(),
            smooth.data_ptr<float>(),direction.data_ptr<float>(),gradient.data_ptr<float>(),
            partial.data_ptr<float>(),e,beta_s,beta_t,beta_q);
        else edge_kernel<false><<<blocks,block,0,stream>>>(field.data_ptr<float>(),
            src.data_ptr<int64_t>(),dst.data_ptr<int64_t>(),weight.data_ptr<float>(),
            smooth.data_ptr<float>(),direction.data_ptr<float>(),gradient.data_ptr<float>(),
            partial.data_ptr<float>(),e,beta_s,beta_t,beta_q);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return partial;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("edge_gradient",&edge_gradient);}
