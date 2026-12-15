"""Forward-only PNF observations with the original geometric computation.

The five used geometry maps replace the native 11/13-channel diagnostic maps.
Normal orientation and plane distance retain the original FP32 reduction order
and cuBLAS transforms. This module never replaces a training/backward renderer.
"""
import os
from pathlib import Path

import torch
import triton
import triton.language as tl
import triton.language.libdevice as libdevice


@triton.jit
def orient_kernel(X,Axis,Center,Out,N:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);valid=i<N
    x=tl.load(X+3*i,valid,0);y=tl.load(X+3*i+1,valid,0);z=tl.load(X+3*i+2,valid,0)
    a=tl.load(Axis+3*i,valid,0);b=tl.load(Axis+3*i+1,valid,0);c=tl.load(Axis+3*i+2,valid,0)
    cx=tl.load(Center);cy=tl.load(Center+1);cz=tl.load(Center+2)
    dot=libdevice.add_rn(libdevice.add_rn(libdevice.mul_rn(a,libdevice.sub_rn(cx,x)),libdevice.mul_rn(c,libdevice.sub_rn(cz,z))),libdevice.mul_rn(b,libdevice.sub_rn(cy,y)))
    sign=tl.where(dot<0.,-1.,1.)
    tl.store(Out+3*i,a*sign,valid);tl.store(Out+3*i+1,b*sign,valid);tl.store(Out+3*i+2,c*sign,valid)


@triton.jit
def map_kernel(Normal,Points,Translation,Maps,N:tl.constexpr,C:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);valid=i<N
    a=tl.load(Normal+3*i,valid,0);b=tl.load(Normal+3*i+1,valid,0);c=tl.load(Normal+3*i+2,valid,0)
    x=libdevice.add_rn(tl.load(Points+3*i,valid,0),tl.load(Translation))
    y=libdevice.add_rn(tl.load(Points+3*i+1,valid,0),tl.load(Translation+1))
    z=libdevice.add_rn(tl.load(Points+3*i+2,valid,0),tl.load(Translation+2))
    d=tl.abs(libdevice.add_rn(libdevice.add_rn(libdevice.mul_rn(a,x),libdevice.mul_rn(c,z)),libdevice.mul_rn(b,y)))
    tl.store(Maps+i*C,a,valid);tl.store(Maps+i*C+1,b,valid);tl.store(Maps+i*C+2,c,valid)
    tl.store(Maps+i*C+3,1.,valid);tl.store(Maps+i*C+4,d,valid)
    for j in tl.static_range(5,C):tl.store(Maps+i*C+j,0.,valid)


@torch.no_grad()
def prepare_maps(camera,gaussians,geometry,channels):
    xyz=gaussians.get_xyz.detach();n=len(xyz)
    axis=(geometry['axis'] if geometry is not None else gaussians.get_smallest_axis().detach()).contiguous()
    workspace=None if geometry is None else geometry.get('_compact_observation_workspace')
    if workspace is None or workspace['shape']!=(n,channels) or workspace['device']!=xyz.device:
        workspace=dict(shape=(n,channels),device=xyz.device,
            normal=torch.empty_like(xyz),local=torch.empty_like(xyz),points=torch.empty_like(xyz),
            maps=xyz.new_empty((n,channels)),colors=xyz.new_zeros((n,3)))
        if geometry is not None:geometry['_compact_observation_workspace']=workspace
    # Both camera vectors can be strided views. The kernels read packed xyz.
    parameters=workspace.setdefault('camera_parameters',{})
    key=(id(camera),camera.world_view_transform.data_ptr(),camera.world_view_transform._version,
         camera.camera_center.data_ptr(),camera.camera_center._version)
    if key not in parameters:
        parameters[key]=(camera.camera_center.contiguous(),camera.world_view_transform[3,:3].contiguous())
    center,translation=parameters[key]
    orient_kernel[(triton.cdiv(n,256),)](xyz,axis,center,workspace['normal'],n,256)
    rotation=camera.world_view_transform[:3,:3]
    # Keep the original cuBLAS matmuls, including their rounding behavior.
    torch.mm(workspace['normal'],rotation,out=workspace['local'])
    torch.mm(xyz,rotation,out=workspace['points'])
    map_kernel[(triton.cdiv(n,256),)](workspace['local'],workspace['points'],
        translation,workspace['maps'],n,channels,256)
    return workspace['maps'],workspace['colors']


_COMPACT=None

def extension():
    global _COMPACT
    if _COMPACT is None:
        from torch.utils.cpp_extension import load
        root=Path(__file__).resolve().parent
        folder=root/'submodules/pnfsurf-observation-compact'
        _COMPACT=load(name='pnfsurf_observation_compact5_v1',sources=[str(folder/n) for n in
            ['cuda_rasterizer/rasterizer_impl.cu','cuda_rasterizer/forward.cu','rasterize_points.cu','ext.cpp']],
            extra_cuda_cflags=['-Xcompiler','-fno-gnu-unique','-I'+str(root.parent/'branches/ambisur/submodules/diff-plane-rasterization/third_party/glm')],verbose=False)
    return _COMPACT


def supported(gaussians,backend,probe_field):
    xyz=gaussians.get_xyz
    return (os.environ.get('PNFSURF_RUN_COMPACT_OBSERVATIONS','1')!='0' and backend=='replay'
            and probe_field is None and xyz.is_cuda and xyz.dtype==torch.float32
            and xyz.is_contiguous() and len(xyz)>0)
