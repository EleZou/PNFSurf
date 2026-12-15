"""Small real-rasterizer forward/backward and replay test, requiring CUDA."""
from argparse import ArgumentParser
from pathlib import Path
import tempfile


def check():
    import numpy as np
    import torch
    from PIL import Image
    from arguments import OptimizationParams, PipelineParams
    from gaussian_renderer import render
    from scene.gaussian_model import GaussianModel
    from scene.cameras import Camera
    from utils.graphics_utils import BasicPointCloud
    from pnf_rendering import render_observation, unpack_symmetric
    parser=ArgumentParser(); op=OptimizationParams(parser); pp=PipelineParams(parser)
    args=parser.parse_args([]);pipe=pp.extract(args)
    coordinates=np.linspace(-.6,.6,8,dtype=np.float32)
    x,y=np.meshgrid(coordinates,coordinates)
    xyz=np.stack((x.ravel(),y.ravel(),np.full(64,2.,dtype=np.float32)),axis=1)
    cloud=BasicPointCloud(points=xyz,colors=np.full_like(xyz,.5),normals=np.zeros_like(xyz))
    model=GaussianModel(3);model.create_from_pcd(cloud,1.);model.training_setup(op.extract(args))
    from ambisur_integration import configure_model
    from types import SimpleNamespace
    configure_model(model, SimpleNamespace(backbone='ambisur'))
    with torch.no_grad():
        model._scaling[:,:2]=np.log(.2);model._scaling[:,2]=np.log(.02)
        model._opacity.fill_(2.)
    with tempfile.TemporaryDirectory(prefix='pnfsurf_raster_check_') as tmp:
        image=Path(tmp)/'view.png';Image.new('RGB',(32,32),(128,128,128)).save(image)
        camera=Camera(0,np.eye(3),np.zeros(3),1.,1.,32,32,str(image),'view',0)
        for _ in range(3):
            output=render(camera,model,pipe,torch.zeros(3,device='cuda'),return_projective=True)
            for key in ('render','plane_depth','depth_normal','projective_tensor'):
                if not torch.isfinite(output[key]).all():raise RuntimeError('Nonfinite raster output: '+key)
            if not output['visibility_filter'].any():raise RuntimeError('No visible synthetic Gaussians')
            loss=(output['render']-.4).square().mean()+.001*output['plane_depth'].square().mean()
            loss.backward()
            if model._xyz.grad is None or not torch.isfinite(model._xyz.grad).all():
                raise RuntimeError('Rasterizer backward failed')
            model.optimizer.step();model.optimizer.zero_grad(set_to_none=True)
        probe=unpack_symmetric(torch.randn(64,6,device='cuda'))
        _,diag=render_observation(camera,model,pipe,probe_field=probe,backend='replay')
        if diag['field_error']>=3e-5:raise RuntimeError('Actual renderer/replay parity failed')
    return dict(passed=True,optimizer_steps=3,gaussians=64,renderer_replay_max_error=diag['field_error'])
