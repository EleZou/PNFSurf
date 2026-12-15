"""Portable release checks: flags, manifests, math, serialization and mesh IO."""
import json
import ast
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from plyfile import PlyData, PlyElement

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'scripts'))


def toy_checkpoint(iteration):
    n=2
    state=(0,torch.zeros(n,3),torch.zeros(n,3),torch.zeros(n,1,3),torch.zeros(n,15,3),
           torch.zeros(n,3),torch.ones(n,4),torch.zeros(n,1),torch.zeros(n),torch.zeros(n),
           torch.zeros(n,1),torch.zeros(n,1),torch.zeros(n,1),torch.zeros(n,1),{},1.,torch.ones(n))
    return dict(iteration=iteration,gaussians=state,app_model=dict(state_dict={},optimizer={}))


class DistributionTests(unittest.TestCase):
    def test_recipe(self):
        cfg=json.loads((ROOT/'configs/method.json').read_text())
        t=cfg['training'];e=cfg['runtime_environment']
        self.assertEqual(t['pnfsurf_radiance_sigma'],.1)
        self.assertEqual(t['pnfsurf_lambda_img'],.05)
        self.assertEqual(t['pnfsurf_graph_k'],16)
        self.assertEqual(t['pnfsurf_field_update_interval'],1)
        self.assertEqual(t['pnfsurf_start_iter'],15000)
        self.assertEqual(t['densify_until_iter'],15000)
        self.assertEqual(e['PNFSURF_RUN_TOPOLOGY_PROXY'],'0')
        self.assertEqual(e['PNFSURF_RUN_PROXY_RECOVERY'],'0')
        self.assertEqual(e['PNFSURF_RUN_LOWMEM_REFRESH'],'1')
        self.assertFalse(any(k.startswith(('pnfsurf_growth','pnfsurf_plane','pnfsurf_hole','pnfsurf_prune')) for k in t))

    def test_full_and_legacy_field_modes(self):
        from argparse import ArgumentParser
        from arguments import OptimizationParams
        from projective_field import ProjectiveSurfaceField

        parser = ArgumentParser()
        OptimizationParams(parser)
        full = ProjectiveSurfaceField(parser.parse_args(['--pnfsurf']))
        legacy = ProjectiveSurfaceField(parser.parse_args(['--pnfsurf_legacy']))
        self.assertTrue(full.enabled and full.pnfsurf and full.radiance_enabled)
        self.assertTrue(legacy.enabled)
        self.assertFalse(legacy.pnfsurf or legacy.radiance_enabled)
        with self.assertRaises(ValueError):
            ProjectiveSurfaceField(parser.parse_args(['--pnfsurf', '--pnfsurf_legacy']))

    def test_rotation_matrix(self):
        from utils.rotation_utils import quaternion_to_matrix
        torch.manual_seed(4)
        q=torch.randn(71,4,dtype=torch.float64,requires_grad=True)
        rotation=quaternion_to_matrix(q)
        eye=torch.eye(3,dtype=torch.float64).expand(71,3,3)
        torch.testing.assert_close(rotation@rotation.transpose(-1,-2),eye,atol=1e-12,rtol=1e-12)
        torch.testing.assert_close(torch.linalg.det(rotation),torch.ones(71,dtype=torch.float64),atol=1e-12,rtol=1e-12)
        torch.testing.assert_close(quaternion_to_matrix(-q),rotation,atol=0,rtol=0)
        self.assertTrue(torch.autograd.gradcheck(quaternion_to_matrix,(q[:2],)))

    def test_topology_invalidation(self):
        from pnfsurf_topology_state import remove_nonfinite_with_state
        g=SimpleNamespace(get_xyz=torch.zeros(3,3),remove_nonfinite=lambda:1)
        f=SimpleNamespace(_temporal_image_state=object(),prediction_previous=object(),_topology_decision_key=object())
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(remove_nonfinite_with_state(g,f,5,tmp),1)
            self.assertTrue(g._pnfsurf_graph_stale)
            self.assertIsNone(f._temporal_image_state)
            self.assertIsNone(f.prediction_previous)
            self.assertIsNone(f._topology_decision_key)

    def test_chunked_ply(self):
        from gaussian_ply_io import write_gaussian_ply
        n=19;torch.manual_seed(3)
        model=SimpleNamespace(_xyz=torch.randn(n,3),_features_dc=torch.randn(n,1,3),
            _features_rest=torch.randn(n,15,3),_opacity=torch.randn(n,1),
            _scaling=torch.randn(n,3),_rotation=torch.randn(n,4))
        names=['x','y','z','nx','ny','nz']+[f'f_dc_{i}' for i in range(3)]+[f'f_rest_{i}' for i in range(45)]+['opacity']+[f'scale_{i}' for i in range(3)]+[f'rot_{i}' for i in range(4)]
        model.construct_list_of_attributes=lambda:names
        with tempfile.TemporaryDirectory() as tmp:
            a=Path(tmp)/'a.ply';b=Path(tmp)/'b.ply'
            write_gaussian_ply(model,a,chunk_points=1)
            write_gaussian_ply(model,b,chunk_points=7)
            self.assertEqual(a.read_bytes(),b.read_bytes())
            arr=PlyData.read(str(a))['vertex'].data
            np.testing.assert_array_equal(arr['x'],model._xyz[:,0].numpy())
            self.assertEqual(list(arr.dtype.names),names)
            self.assertFalse(list(Path(tmp).glob('*.tmp')))

    def test_resource_budget(self):
        from run import environment
        self.assertEqual(environment()['PATH'].split(':')[0],str(Path(sys.executable).parent))
        from pnf_refresh_memory import workspace_plan,cache_budget_mb,checkpoint_due
        self.assertTrue(workspace_plan(1000000,87)['resource_estimate_not_guaranteed_peak'])
        self.assertEqual(cache_budget_mb(2*2**30,16*2**30,0,1000000,87),0)
        with patch.dict('os.environ',PNFSURF_RUN_RECOVERY_CHECKPOINT_EVERY='1000'):
            self.assertTrue(checkpoint_due(1000,[]))
            self.assertFalse(checkpoint_due(999,[]))

    def test_forced_proxy_disabled(self):
        from pnf_image_temporal import topology_proxy_enabled,adaptive_recovery_enabled
        with patch.dict('os.environ',PNFSURF_RUN_TOPOLOGY_PROXY='1',PNFSURF_RUN_PROXY_RECOVERY='1'):
            self.assertFalse(topology_proxy_enabled())
            self.assertFalse(adaptive_recovery_enabled())

    def test_recovery_retention(self):
        from pnf_refresh_memory import retire_recovery_checkpoints
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for i in (1000,2000,3000,4000):(root/('chkpnt'+str(i)+'.pth')).write_text('checkpoint')
            (root/'unrelated.pth').write_text('do not delete')
            removed=retire_recovery_checkpoints(root,4000,[1000,30000])
            self.assertEqual(removed,['chkpnt2000.pth'])
            self.assertTrue((root/'unrelated.pth').exists())
            self.assertTrue((root/'chkpnt3000.pth').exists())
            self.assertTrue((root/'chkpnt4000.pth').exists())

    def test_scene_metrics_use_repaired_geometry(self):
        from scripts.finalize_scene import assemble_metrics
        render = dict(PSNR=30., SSIM=.9, LPIPS=.1, num_views=1, per_view={'d.png': {}})
        top = dict(render=render, surface=dict(chamfer_distance=5., fscore=81., normal_average=89.))
        row = assemble_metrics('replica/toy', top, ['d'])
        self.assertEqual(row['combined']['CD_cm'], dict(value=5., source='repaired_top100'))
        self.assertEqual(row['combined']['Fscore_percent'], dict(value=81., source='repaired_top100'))
        self.assertEqual(row['combined']['NC_percent'], dict(value=89., source='repaired_top100'))
        self.assertEqual(row['final_mesh'], 'mesh.ply')
        with self.assertRaises(ValueError):
            assemble_metrics('replica/toy', top, ['another_view'])

    def test_nonfinite_metrics_rejected(self):
        from scripts.finalize_scene import assemble_metrics
        report = dict(render=dict(PSNR=float('nan'), SSIM=.9, LPIPS=.1, num_views=1, per_view={'d.png': {}}),
                      surface=dict(chamfer_distance=4., fscore=80., normal_average=90.))
        with self.assertRaises(ValueError):
            assemble_metrics('replica/toy', report, ['d'])

    def test_config_and_plan(self):
        import run
        from scripts.data_checks import load_config
        output,scenes=load_config(ROOT/'configs/scenes.example.json')
        self.assertIsNone(scenes[0]['prior_depth_scale'])
        scenes[0]['prior_depth_scale']=1.
        args=run.train_command(scenes[0],Path('stage with space'),Path('model with space'))
        self.assertNotIn('--start_checkpoint',args)
        self.assertIn('stage with space',args)
        self.assertIn('--method_config',args)
        result=subprocess.run([sys.executable,str(ROOT/'run.py'),'--plan','--config',str(ROOT/'configs/scenes.example.json')],capture_output=True,text=True,check=True)
        self.assertTrue(json.loads(result.stdout)['no_existing_checkpoint_required'])

    def test_bad_config_rejected(self):
        from scripts.data_checks import load_config
        source=json.loads((ROOT/'configs/scenes.example.json').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'config.json'
            source['scenes'][0]['name']='../escape'
            path.write_text(json.dumps(source))
            with self.assertRaises(ValueError):load_config(path)
            source['scenes'][0]['name']='room0'
            source['scenes'][0]['prior_depth_scale']=0
            path.write_text(json.dumps(source))
            with self.assertRaises(ValueError):load_config(path)

    def test_component_filter_backend(self):
        from finalize_mesh_components import postprocess
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);source=folder/'input.ply';output=folder/'output.ply'
            vertices=np.zeros(9,dtype=[('x','f4'),('y','f4'),('z','f4')])
            vertices['x']=[0,1,0,1,3,4,3,6,7];vertices['y']=[0,0,1,1,0,0,1,0,1]
            faces=np.array([(np.array(x,dtype='i4'),) for x in [(0,1,2),(2,1,3),(4,5,6),(6,7,8)]],dtype=[('vertex_indices','i4',(3,))])
            PlyData([PlyElement.describe(vertices,'vertex'),PlyElement.describe(faces,'face')],text=False).write(str(source))
            before=source.read_bytes()
            info=postprocess(source,output)
            self.assertEqual(info['status'],'verified')
            self.assertEqual(info['input_components'],3)
            self.assertEqual(info['retained_components'],3)
            self.assertEqual(source.read_bytes(),before)
            self.assertTrue(output.is_file())

    def test_surface_metrics(self):
        from evaluate_surface_lowmem import metrics
        rng=np.random.RandomState(7);points=rng.rand(100,3);normals=np.zeros_like(points);normals[:,2]=1
        samples=[(points,normals),(points,normals)]
        value=metrics(samples,samples)
        self.assertEqual(value['chamfer_distance'],0)
        self.assertEqual(value['fscore'],100)
        self.assertEqual(value['normal_average'],100)

    def test_checkpoint_checks(self):
        from run import validate_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'checkpoint.pth'
            torch.save(toy_checkpoint(123),p)
            self.assertEqual(validate_checkpoint(p),123)
            torch.save(dict(iteration=30001,gaussians=(),app_model={}),p)
            with self.assertRaises(ValueError):validate_checkpoint(p)

    def test_staging_is_atomic_and_read_only(self):
        from scripts.data_checks import stage_scene
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);source=base/'data';sparse=source/'sparse';sparse.mkdir(parents=True)
            for name in ('images','estimated_depths','estimated_confs'):(source/name).mkdir()
            (sparse/'cameras.txt').write_text('camera input')
            (sparse/'points3D.ply').write_text('original points')
            seed=source/'seed.ply';seed.write_text('seed')
            scene=dict(source=source,seed_ply=seed)
            check=dict(sparse=str(sparse),train_views=['a','b','c'],test_views=['d'])
            stage=base/'owned/input'
            stage_scene(scene,check,stage)
            stage_scene(scene,check,stage)
            self.assertFalse((stage/'sparse/points3D.ply').exists())
            (stage/'sparse/points3D.ply').write_text('generated points')
            self.assertEqual((sparse/'points3D.ply').read_text(),'original points')
            (stage/'split.json').write_text('{}')
            with self.assertRaises(ValueError):stage_scene(scene,check,stage)

    def test_pipeline_and_resume(self):
        import run
        from scripts.data_checks import stage_scene
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);source=base/'data';sparse=source/'sparse';sparse.mkdir(parents=True)
            for name in ('images','estimated_depths','estimated_confs'):(source/name).mkdir()
            (sparse/'cameras.txt').write_text('camera input')
            seed=source/'seed.ply';seed.write_text('seed');alignment=source/'align.npz';alignment.write_text('alignment')
            scene=dict(dataset='replica',name='toy',key='replica/toy',source=source,seed_ply=seed,
                       alignment=alignment,gt_mesh=source/'gt.ply',prior_depth_scale=1.)
            checked=dict(sparse=str(sparse),train_views=['a','b','c'],test_views=['d'])
            out=base/'output';model=out/'replica/toy/model';calls=[]
            render=dict(PSNR=30.,SSIM=.9,LPIPS=.1,num_views=1,per_view={'d.png':{}})
            report=dict(render=render,surface=dict(chamfer_distance=4.,fscore=80.,normal_average=90.))
            def fake_stage(name,argv,state,env,min_free_gib=1):
                calls.append(name)
                if name=='train':
                    torch.save(toy_checkpoint(30000),model/'chkpnt30000.pth')
                    ply=model/'point_cloud/iteration_30000/point_cloud.ply';ply.parent.mkdir(parents=True);ply.write_bytes(b'ply')
                elif name=='render_and_mesh':
                    renders=model/'test/ours_30000/renders';renders.mkdir(parents=True);(renders/'d.png').write_bytes(b'image')
                    self.assertEqual(argv[1], run.INDOOR_BACKEND/'runtime.py')
                    self.assertEqual(argv[argv.index('--num_cluster') + 1], '100')
                    self.assertNotIn('--raw_mesh_only', argv)
                    mesh = model/'mesh'
                    mesh.mkdir()
                    (mesh/'tsdf_fusion.ply').write_bytes(b'raw'*50)
                    (mesh/'tsdf_fusion_repaired.ply').write_bytes(b'repaired'*30)
                elif name=='repaired_metrics':
                    from scripts.finalize_scene import evaluate_branch_model

                    def evaluator(cmd, **kwargs):
                        target = Path(cmd[cmd.index('--surface_mesh')+1])
                        self.assertTrue(target.samefile(model/'mesh/tsdf_fusion_repaired.ply'))
                        self.assertEqual(kwargs['env']['PNFSURF_RUN_INDOOR_CULL_VIEWS'], 'train')
                        aligned = target.with_name('aligned.ply')
                        aligned.write_bytes(b'aligned')
                        aligned.replace(target)
                        if calls.count('repaired_metrics') == 1:
                            raise RuntimeError('interrupted evaluation')
                        run.save(Path(cmd[cmd.index('--output')+1]), report)

                    with patch('subprocess.run', side_effect=evaluator):
                        evaluate_branch_model(model)
                else:raise AssertionError(name)
            with patch('run.run_stage',side_effect=fake_stage):
                with self.assertRaisesRegex(RuntimeError, 'interrupted evaluation'):
                    run.scene_run(scene,checked,out,{},False)
                self.assertFalse((model.parent/'metrics.json').exists())
                result=run.scene_run(scene,checked,out,{},True)
                self.assertEqual(calls,['train','render_and_mesh','repaired_metrics','repaired_metrics'])
                self.assertEqual((model.parent/'mesh.ply').read_bytes(), b'repaired'*30)
                self.assertEqual(result,run.scene_run(scene,checked,out,{},True))
                self.assertEqual(len(calls),4)
                self.assertFalse((model/'mesh/tsdf_fusion.ply').exists())
                self.assertTrue((model.parent/'mesh.ply').exists())
                with self.assertRaises(RuntimeError):run.scene_run(scene,checked,out,{},False)
                alignment.write_text('changed')
                with self.assertRaises(RuntimeError):run.scene_run(scene,checked,out,{},True)

    def test_streaming_tsdf_mixed_dimensions(self):
        # Load only the function: CPU regression must not require CUDA extensions.
        import os
        import cv2
        tree=ast.parse((ROOT/'render.py').read_text())
        function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='render_set')
        calls=[]
        def fake_render(view,*args,**kwargs):
            h,w=view.size
            normal=torch.zeros(3,h,w);normal[2]=1
            return dict(render=torch.full((3,h,w),.5),plane_depth=torch.full((1,h,w),float(h)),
                        rendered_normal=normal)
        o3d=SimpleNamespace(
            io=SimpleNamespace(read_image=lambda path:cv2.imread(path)),
            geometry=SimpleNamespace(Image=lambda x:x,RGBDImage=SimpleNamespace(
                create_from_color_and_depth=lambda color,depth,**kw:(color,depth))),
            camera=SimpleNamespace(PinholeCameraIntrinsic=lambda w,h,*args:(w,h)))
        tv=SimpleNamespace(utils=SimpleNamespace(save_image=lambda *args:None))
        env=dict(torch=torch,np=np,os=os,makedirs=os.makedirs,tqdm=lambda x,**kw:x,
                 cv2=cv2,o3d=o3d,render=fake_render,torchvision=tv)
        exec(compile(ast.Module(body=[function],type_ignores=[]),'render_set','exec'),env)
        views=[]
        for i,(h,w) in enumerate(((6,8),(9,11))):
            views.append(SimpleNamespace(image_name=str(i),size=(h,w),mask=None,R=np.eye(3),T=np.zeros(3),
                Fx=2.,Fy=2.,Cx=w/2,Cy=h/2,get_image=lambda h=h,w=w:(torch.zeros(3,h,w),None)))
        volume=SimpleNamespace(integrate=lambda rgbd,intrinsics,pose:calls.append((rgbd,intrinsics,pose)))
        with tempfile.TemporaryDirectory() as tmp:
            env['render_set'](tmp,'train',30000,views,None,None,None,None,max_depth=15,volume=volume)
        self.assertEqual([c[1] for c in calls],[(8,6),(11,9)])
        np.testing.assert_array_equal(calls[0][0][1],np.full((6,8),6000,dtype=np.uint16))
        np.testing.assert_array_equal(calls[1][0][1],np.full((9,11),9000,dtype=np.uint16))


if __name__=='__main__':
    unittest.main(verbosity=2)
