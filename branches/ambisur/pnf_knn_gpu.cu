// Exact k=17 query with one extra rank for boundary-tie detection.
// Morton ordering is only an index: branch-and-bound visits every necessary
// leaf, never a fixed local window. Distances/bounds use reference FP64.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cfloat>

__device__ uint64_t spread(uint64_t v) {
    v &= 0x1fffff;
    v=(v|(v<<32))&0x1f00000000ffffULL;
    v=(v|(v<<16))&0x1f0000ff0000ffULL;
    v=(v|(v<<8))&0x100f00f00f00f00fULL;
    v=(v|(v<<4))&0x10c30c30c30c30c3ULL;
    return (v|(v<<2))&0x1249249249249249ULL;
}

__global__ void morton_kernel(const float* xyz,const float* lo,const float* hi,int64_t* keys,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    uint64_t key=0;
    #pragma unroll
    for(int c=0;c<3;++c) {
        double range=double(hi[c])-double(lo[c]);
        double q=range>0?(double(xyz[3*i+c])-double(lo[c]))/range:0.;
        uint64_t v=uint64_t(fmin(2097151.,fmax(0.,q*2097151.)));
        key|=spread(v)<<c;
    }
    keys[i]=int64_t(key);
}

__global__ void leaf_kernel(const float* xyz,const int64_t* order,float* sorted,float* bounds,int n,int leaves,int leafsize) {
    int leaf=blockIdx.x*blockDim.x+threadIdx.x;if(leaf>=leaves)return;
    float lo[3]={INFINITY,INFINITY,INFINITY},hi[3]={-INFINITY,-INFINITY,-INFINITY};
    for(int j=leaf*leafsize;j<min(n,(leaf+1)*leafsize);++j) {
        int id=order[j];
        #pragma unroll
        for(int c=0;c<3;++c) {float v=xyz[id*3+c];sorted[j*3+c]=v;lo[c]=fminf(lo[c],v);hi[c]=fmaxf(hi[c],v);}
    }
    #pragma unroll
    for(int c=0;c<3;++c) {bounds[(leaves+leaf)*6+c]=lo[c];bounds[(leaves+leaf)*6+3+c]=hi[c];}
}

__global__ void parent_kernel(float* b,int first,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;int node=first+i;
    #pragma unroll
    for(int c=0;c<3;++c) {b[node*6+c]=fminf(b[node*12+c],b[(node*2+1)*6+c]);b[node*6+c+3]=fmaxf(b[node*12+c+3],b[(node*2+1)*6+c+3]);}
}

__device__ double lower_bound(const float* bounds,int node,const double* p) {
    double sum=0.;
    #pragma unroll
    for(int c=0;c<3;++c) {
        double lo=bounds[node*6+c],hi=bounds[node*6+3+c];
        if(lo>hi)return INFINITY;
        double d=p[c]<lo?lo-p[c]:(p[c]>hi?p[c]-hi:0.);
        sum=sum+d*d;
    }
    return sum;
}

// Every positive subtract/multiply/add rounds DOWN. Thus this is a lower
// bound on the exact FP64 squared distance, not a nearest-neighbor
// approximation. Leaf candidates still use the original FP64 arithmetic.
__device__ float lower_bound_directed(const float* bounds,int node,const double* p) {
    float sum=0.f;
    #pragma unroll
    for(int c=0;c<3;++c) {
        float lo=bounds[node*6+c],hi=bounds[node*6+3+c],x=float(p[c]);
        if(lo>hi)return INFINITY;
        float d=x<lo?__fsub_rd(lo,x):(x>hi?__fsub_rd(x,hi):0.f);
        sum=__fadd_rd(sum,__fmul_rd(d,d));
    }
    return sum;
}

template<bool DIRECTED>
__global__ void query_kernel(const float* sorted,const int64_t* order,const float* bounds,
    int64_t* neighbors,float* distances,bool* ties,int n,int leaves,int leafsize,
    const bool* active=nullptr,int* candidates=nullptr,double* outside_lower=nullptr) {
    int pos=blockIdx.x*blockDim.x+threadIdx.x;if(pos>=n)return;
    const int original=order[pos];
    if(active && !active[original])return;
    double p[3]={double(sorted[pos*3]),double(sorted[pos*3+1]),double(sorted[pos*3+2])};
    double best[18];int ids[18];
    #pragma unroll
    for(int k=0;k<18;++k){best[k]=INFINITY;ids[k]=-1;}
    int stack[32];int size=0,node=1;
    while(node) {
        if((DIRECTED?double(lower_bound_directed(bounds,node,p)):lower_bound(bounds,node,p))<=best[17]) {
            if(node>=leaves) {
                int first=(node-leaves)*leafsize,end=min(n,first+leafsize);
                for(int j=first;j<end;++j) {
                    if(DIRECTED) {
                        float sq=0.f;
                        #pragma unroll
                        for(int c=0;c<3;++c) {
                            float a=float(p[c]),b=sorted[j*3+c];
                            float diff=a>b?__fsub_rd(a,b):__fsub_rd(b,a);
                            sq=__fadd_rd(sq,__fmul_rd(diff,diff));
                        }
                        if(double(sq)>best[17])continue;
                    }
                    double dx=p[0]-double(sorted[j*3]),dy=p[1]-double(sorted[j*3+1]),dz=p[2]-double(sorted[j*3+2]);
                    double d=(dx*dx+dy*dy)+dz*dz;
                    if(d<=best[17]) {
                        int id=order[j];
                        #pragma unroll
                        for(int k=0;k<18;++k) {
                            if(d<best[k] || (d==best[k] && id<ids[k])) {
                                double old=best[k];best[k]=d;d=old;int oldid=ids[k];ids[k]=id;id=oldid;
                            }
                        }
                    }
                }
            } else {
                int a=node*2,b=a+1;
                double da=DIRECTED?double(lower_bound_directed(bounds,a,p)):lower_bound(bounds,a,p);
                double db=DIRECTED?double(lower_bound_directed(bounds,b,p)):lower_bound(bounds,b,p);
                if(da>db){int tmp=a;a=b;b=tmp;double td=da;da=db;db=td;}
                if(db<=best[17])stack[size++]=b;
                if(da<=best[17]){node=a;continue;}
            }
        }
        node=size?stack[--size]:0;
    }
    bool ambiguous=false;
    #pragma unroll
    for(int k=0;k<17;++k) {
        ambiguous|=fabs(best[k+1]-best[k])<=2.e-14*fmax(1.e-30,fmax(best[k],best[k+1]));
    }
    #pragma unroll
    for(int k=1;k<17;++k) {neighbors[int64_t(original)*16+k-1]=ids[k];distances[int64_t(original)*16+k-1]=float(sqrt(best[k]));}
    ties[original]=ambiguous;
    if(candidates) {
        #pragma unroll
        for(int k=0;k<18;++k)candidates[int64_t(original)*18+k]=ids[k];
        // A strict margin dominates FP64 rounding of the lower radius.
        outside_lower[original]=sqrt(best[17])*(1.-1.e-12);
    }
}

__global__ void displacement_kernel(const float* xyz,const float* previous,double* motion,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    double x=double(xyz[i*3])-double(previous[i*3]);
    double y=double(xyz[i*3+1])-double(previous[i*3+1]);
    double z=double(xyz[i*3+2])-double(previous[i*3+2]);
    motion[i]=sqrt((x*x+y*y)+z*z)*(1.+1.e-12)+1.e-300;
}

__global__ void certify_kernel(const float* xyz,int* candidates,double* lower,
    const double* motion,const double* maxmotion,int64_t* neighbors,float* distances,
    bool* ties,bool* active,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    double best[18];int ids[18];
    #pragma unroll
    for(int k=0;k<18;++k){best[k]=INFINITY;ids[k]=-1;}
    for(int j=0;j<18;++j) {
        int id=candidates[int64_t(i)*18+j];
        double x=double(xyz[i*3])-double(xyz[id*3]);
        double y=double(xyz[i*3+1])-double(xyz[id*3+1]);
        double z=double(xyz[i*3+2])-double(xyz[id*3+2]);
        double d=(x*x+y*y)+z*z;
        #pragma unroll
        for(int k=0;k<18;++k)if(d<best[k] || (d==best[k] && id<ids[k])) {
            double old=best[k];best[k]=d;d=old;int oldid=ids[k];ids[k]=id;id=oldid;
        }
    }
    // For every node outside the retained candidate set, the triangle
    // inequality bounds its new distance below by this value. No drift
    // threshold or approximate-neighbor acceptance is used.
    double bound=fmax(0.,__dsub_rd(__dsub_rd(lower[i],motion[i]),maxmotion[0]));
    lower[i]=bound;
    bool certified=sqrt(best[16])*(1.+1.e-12)<bound;
    active[i]=!certified;
    bool ambiguous=false;
    #pragma unroll
    for(int k=0;k<17;++k)ambiguous|=fabs(best[k+1]-best[k])<=2.e-14*fmax(1.e-30,fmax(best[k],best[k+1]));
    ties[i]=ambiguous;
    #pragma unroll
    for(int k=0;k<18;++k)candidates[int64_t(i)*18+k]=ids[k];
    #pragma unroll
    for(int k=1;k<17;++k){neighbors[int64_t(i)*16+k-1]=ids[k];distances[int64_t(i)*16+k-1]=float(sqrt(best[k]));}
}

std::vector<torch::Tensor> certify(torch::Tensor xyz,torch::Tensor previous,
    torch::Tensor candidates,torch::Tensor lower) {
    TORCH_CHECK(xyz.is_cuda() && xyz.scalar_type()==at::kFloat && xyz.is_contiguous() && xyz.dim()==2 && xyz.size(1)==3,"invalid xyz");
    auto n=xyz.size(0);TORCH_CHECK(n>=18 && n<(1<<27),"invalid count");
    TORCH_CHECK(previous.device()==xyz.device() && previous.scalar_type()==at::kFloat && previous.is_contiguous() && previous.sizes()==xyz.sizes(),"invalid previous positions");
    TORCH_CHECK(candidates.device()==xyz.device() && candidates.scalar_type()==at::kInt && candidates.is_contiguous() && candidates.numel()==n*18,"invalid candidates");
    TORCH_CHECK(lower.device()==xyz.device() && lower.scalar_type()==at::kDouble && lower.is_contiguous() && lower.numel()==n,"invalid certificate");
    c10::cuda::CUDAGuard guard(xyz.device());auto stream=at::cuda::getCurrentCUDAStream();
    auto motion=torch::empty({n},xyz.options().dtype(at::kDouble));
    displacement_kernel<<<(n+255)/256,256,0,stream>>>(xyz.data_ptr<float>(),previous.data_ptr<float>(),motion.data_ptr<double>(),n);
    auto maximum=motion.amax();
    auto ids=torch::empty({n,16},xyz.options().dtype(at::kLong)),distances=torch::empty({n,16},xyz.options());
    auto ties=torch::empty({n},xyz.options().dtype(at::kBool)),active=torch::empty_like(ties);
    certify_kernel<<<(n+127)/128,128,0,stream>>>(xyz.data_ptr<float>(),candidates.data_ptr<int>(),lower.data_ptr<double>(),motion.data_ptr<double>(),maximum.data_ptr<double>(),ids.data_ptr<int64_t>(),distances.data_ptr<float>(),ties.data_ptr<bool>(),active.data_ptr<bool>(),n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();return {ids,distances,ties,active};
}

torch::Tensor morton(torch::Tensor xyz) {
    TORCH_CHECK(xyz.is_cuda() && xyz.scalar_type()==at::kFloat && xyz.dim()==2 && xyz.size(1)==3 && xyz.is_contiguous(),"expected contiguous CUDA FP32 [N,3]");
    TORCH_CHECK(xyz.size(0)>0 && xyz.size(0)<INT_MAX,"invalid node count");
    c10::cuda::CUDAGuard guard(xyz.device());auto stream=at::cuda::getCurrentCUDAStream();
    auto lo=xyz.amin(0),hi=xyz.amax(0),keys=torch::empty({xyz.size(0)},xyz.options().dtype(at::kLong));
    morton_kernel<<<(xyz.size(0)+255)/256,256,0,stream>>>(xyz.data_ptr<float>(),lo.data_ptr<float>(),hi.data_ptr<float>(),keys.data_ptr<int64_t>(),xyz.size(0));
    C10_CUDA_KERNEL_LAUNCH_CHECK();return keys;
}

std::vector<torch::Tensor> query(torch::Tensor xyz,torch::Tensor order,int64_t leafsize,bool directed) {
    TORCH_CHECK(xyz.is_cuda() && xyz.scalar_type()==at::kFloat && xyz.dim()==2 && xyz.size(1)==3 && xyz.is_contiguous(),"invalid xyz");
    TORCH_CHECK(order.device()==xyz.device() && order.scalar_type()==at::kLong && order.is_contiguous() && order.numel()==xyz.size(0),"invalid sort order");
    TORCH_CHECK(xyz.size(0)>=18 && xyz.size(0)<(1<<27) && leafsize>=4 && leafsize<=64,"unsupported query dimensions");
    c10::cuda::CUDAGuard guard(xyz.device());auto stream=at::cuda::getCurrentCUDAStream();
    int n=xyz.size(0),leaves=1;while(leaves<(n+leafsize-1)/leafsize)leaves*=2;
    auto bounds=torch::empty({leaves*2,6},xyz.options()),sorted=torch::empty_like(xyz);
    leaf_kernel<<<(leaves+255)/256,256,0,stream>>>(xyz.data_ptr<float>(),order.data_ptr<int64_t>(),sorted.data_ptr<float>(),bounds.data_ptr<float>(),n,leaves,leafsize);
    for(int first=leaves/2;first>=1;first/=2)parent_kernel<<<(first+255)/256,256,0,stream>>>(bounds.data_ptr<float>(),first,first);
    auto ids=torch::empty({n,16},order.options()),distances=torch::empty({n,16},xyz.options()),ties=torch::empty({n},xyz.options().dtype(at::kBool));
    if(directed)query_kernel<true><<<(n+127)/128,128,0,stream>>>(sorted.data_ptr<float>(),order.data_ptr<int64_t>(),bounds.data_ptr<float>(),ids.data_ptr<int64_t>(),distances.data_ptr<float>(),ties.data_ptr<bool>(),n,leaves,leafsize);
    else query_kernel<false><<<(n+127)/128,128,0,stream>>>(sorted.data_ptr<float>(),order.data_ptr<int64_t>(),bounds.data_ptr<float>(),ids.data_ptr<int64_t>(),distances.data_ptr<float>(),ties.data_ptr<bool>(),n,leaves,leafsize);
    C10_CUDA_KERNEL_LAUNCH_CHECK();return {ids,distances,ties};
}
void query_update(torch::Tensor xyz,torch::Tensor order,int64_t leafsize,
    torch::Tensor active,torch::Tensor ids,torch::Tensor distances,torch::Tensor ties,
    torch::Tensor candidates,torch::Tensor lower) {
    TORCH_CHECK(xyz.is_cuda() && xyz.scalar_type()==at::kFloat && xyz.is_contiguous() && xyz.dim()==2 && xyz.size(1)==3,"invalid xyz");
    int n=xyz.size(0);TORCH_CHECK(n>=18 && n<(1<<27) && leafsize>=4 && leafsize<=64,"invalid dimensions");
    for(auto t : {order,active,ids,distances,ties,candidates,lower})TORCH_CHECK(t.device()==xyz.device() && t.is_contiguous(),"invalid buffer device/layout");
    TORCH_CHECK(order.scalar_type()==at::kLong && order.numel()==n && ids.scalar_type()==at::kLong && ids.numel()==int64_t(n)*16,"invalid indices");
    TORCH_CHECK(distances.scalar_type()==at::kFloat && distances.numel()==int64_t(n)*16 && ties.scalar_type()==at::kBool && ties.numel()==n,"invalid outputs");
    TORCH_CHECK(active.scalar_type()==at::kBool && (active.numel()==0 || active.numel()==n),"invalid active mask");
    TORCH_CHECK(candidates.scalar_type()==at::kInt && candidates.numel()==int64_t(n)*18 && lower.scalar_type()==at::kDouble && lower.numel()==n,"invalid cache");
    c10::cuda::CUDAGuard guard(xyz.device());auto stream=at::cuda::getCurrentCUDAStream();
    int leaves=1;while(leaves<(n+leafsize-1)/leafsize)leaves*=2;
    auto bounds=torch::empty({leaves*2,6},xyz.options()),sorted=torch::empty_like(xyz);
    leaf_kernel<<<(leaves+255)/256,256,0,stream>>>(xyz.data_ptr<float>(),order.data_ptr<int64_t>(),sorted.data_ptr<float>(),bounds.data_ptr<float>(),n,leaves,leafsize);
    for(int first=leaves/2;first>=1;first/=2)parent_kernel<<<(first+255)/256,256,0,stream>>>(bounds.data_ptr<float>(),first,first);
    query_kernel<true><<<(n+127)/128,128,0,stream>>>(sorted.data_ptr<float>(),order.data_ptr<int64_t>(),bounds.data_ptr<float>(),ids.data_ptr<int64_t>(),distances.data_ptr<float>(),ties.data_ptr<bool>(),n,leaves,leafsize,active.numel()?active.data_ptr<bool>():nullptr,candidates.data_ptr<int>(),lower.data_ptr<double>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("morton",&morton);m.def("query",&query);m.def("certify",&certify);m.def("query_update",&query_update);}
