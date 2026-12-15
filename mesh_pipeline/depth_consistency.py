"""Training-view depth consistency used by the fixed TnT presets."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch

from .floaters import save, sha
from .settings import load

PROFILES = {'weak': {'relative_tolerance': .01, 'minimum_matches': 1},
            'balanced': {'relative_tolerance': .01, 'minimum_matches': 2}}


def neighbors(rows,voxel,count=16):
    poses=np.asarray([r['pose'] for r in rows]);rotations=poses[:,:3,:3]
    centers=-np.einsum('nij,ni->nj',rotations,poses[:,:3,3])
    forward=rotations[:,2,:]
    _,nearest=cKDTree(centers).query(centers,k=min(len(rows),96))
    result=[]
    for i,order in enumerate(nearest):
        selected=[]
        for j in np.atleast_1d(order):
            j=int(j)
            if j==i or np.dot(forward[i],forward[j])<.5:continue
            if np.linalg.norm(centers[i]-centers[j])<=4*voxel:continue
            if any(np.linalg.norm(centers[j]-centers[k])<=4*voxel for k in selected):continue
            selected.append(j)
            if len(selected)==count:break
        result.append(selected)
    return result

def counts_GPU(reference,row,observed,other,voxel,device='cuda'):
    reference=torch.as_tensor(reference,device=device)
    observed=torch.as_tensor(observed,device=device)
    h,w=reference.shape;yy,xx=torch.meshgrid(torch.arange(h,device=device,dtype=torch.float64),
        torch.arange(w,device=device,dtype=torch.float64),indexing='ij')
    z=reference.double()
    camera=torch.stack(((xx-row['cx'])*z/row['fx'],(yy-row['cy'])*z/row['fy'],z),dim=-1)
    pose=torch.as_tensor(row['pose'],dtype=torch.float64,device=device)
    target=torch.as_tensor(other['pose'],dtype=torch.float64,device=device)
    world=(camera-pose[:3,3])@pose[:3,:3]
    cp=world@target[:3,:3].T+target[:3,3]
    safe=cp[...,2].clamp_min(1e-12)
    ix=torch.round(cp[...,0]/safe*other['fx']+other['cx']).long()
    iy=torch.round(cp[...,1]/safe*other['fy']+other['cy']).long()
    valid=(z>0)&(cp[...,2]>0)&(ix>=0)&(ix<observed.shape[1])&(iy>=0)&(iy<observed.shape[0])
    measured=observed[iy.clamp(0,observed.shape[0]-1),ix.clamp(0,observed.shape[1]-1)].double()
    back=torch.stack(((ix-other['cx'])*measured/other['fx'],(iy-other['cy'])*measured/other['fy'],measured),dim=-1)
    back_world=(back-target[:3,3])@target[:3,:3]
    back_camera=back_world@pose[:3,:3].T+pose[:3,3]
    bx=back_camera[...,0]/back_camera[...,2].clamp_min(1e-12)*row['fx']+row['cx']
    by=back_camera[...,1]/back_camera[...,2].clamp_min(1e-12)*row['fy']+row['cy']
    valid=valid&(measured>0)&(back_camera[...,2]>0)&((bx-xx)**2+(by-yy)**2<=4.)
    delta=(measured-cp[...,2]).abs()
    return [valid&(delta<=torch.maximum(torch.full_like(delta,voxel),rel*cp[...,2])) for rel in [.01,.005]]

def prepare(source, destination, status_path, profile):
    profiles = {profile: PROFILES[profile]}
    source=Path(source);destination=Path(destination)
    original=load(source/'complete.json');rows=original['views'];voxel=original['base_extraction']['voxel_size']
    identity=dict(original_metadata_sha256=sha(source/'complete.json'),implementation_sha256=sha(Path(__file__)),
        profiles=profiles,neighbors=16,minimum_camera_separation_voxels=4,
        roundtrip_pixels=2.,absolute_depth_tolerance_voxels=1.,GT_access=False)
    adjacency=neighbors(rows,voxel)
    all_complete=True
    for profile in profiles:
        out=destination/profile;out.mkdir(parents=True,exist_ok=True)
        if not (out/'complete.json').exists():all_complete=False
        if (out/'identity.json').exists() and load(out/'identity.json')!=identity:
            raise ValueError('Multi-view cache identity changed')
        save(out/'identity.json',identity)
    if all_complete:return
    # The native FP32 depths occupy about1.4 GiB on this scene. A bounded LRU
    # avoids retaining unnecessary images on either host or device.
    from functools import lru_cache
    @lru_cache(maxsize=96)
    def depth(index):
        row=rows[index];p=source/row['depth']
        if sha(p)!=row['sha256']:raise ValueError('Original depth changed')
        return torch.from_numpy(np.load(p,allow_pickle=False)).cuda()
    outputs={profile:[] for profile in profiles};totals={profile:0 for profile in profiles}
    valid_total=0
    with torch.inference_mode():
        for i,row in enumerate(rows):
            reference=depth(i);valid_total+=int((reference>0).sum().item())
            hits=[torch.zeros_like(reference,dtype=torch.int16) for _ in range(2)]
            for j in adjacency[i]:
                agreements=counts_GPU(reference,row,depth(j),rows[j],voxel)
                for bucket,agree in zip(hits,agreements):bucket+=agree.to(torch.int16)
            for profile,settings in profiles.items():
                out=destination/profile;path=out/row['depth'];receipt=path.with_suffix('.json')
                if path.exists() and receipt.exists():
                    check=load(receipt)
                    if sha(path)!=check['sha256']:raise ValueError('Prepared consistency depth changed')
                else:
                    bucket=hits[0 if settings['relative_tolerance']==.01 else 1]
                    array=torch.where(bucket>=settings['minimum_matches'],reference,0.).cpu().numpy()
                    with path.with_suffix('.partial').open('wb') as stream:np.save(stream,array,allow_pickle=False)
                    path.with_suffix('.partial').replace(path)
                    check=dict(sha256=sha(path),valid_pixels=int(np.count_nonzero(array)))
                    save(receipt,check)
                image=out/row['image']
                if not image.exists():image.symlink_to(source/row['image'])
                outputs[profile].append(dict(row,sha256=check['sha256']))
                totals[profile]+=check['valid_pixels']
            if i%10==0 or i+1==len(rows):
                save(status_path,dict(state='GPU_multiview_consistency',completed=i+1,total=len(rows),
                    retained_fraction={p:totals[p]/valid_total if valid_total else 0. for p in profiles}))
                print('Multi-view consistency',i+1,'/',len(rows),flush=True)
    for profile in profiles:
        save(destination/profile/'complete.json',dict(original,views=outputs[profile],
            consistency=dict(identity,profile=profile,retained_fraction=totals[profile]/valid_total),
            original_depth_values_preserved=True,GT_access=False))
    depth.cache_clear();torch.cuda.empty_cache()
