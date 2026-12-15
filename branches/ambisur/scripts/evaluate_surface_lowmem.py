#!/usr/bin/env python3
"""Paired, area-weighted surface evaluation of already-aligned PLY meshes."""
import csv
import gc
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree

OUT=Path(tempfile.gettempdir())
N=200000
KEYS=['accuracy','completion','chamfer_distance','precision_ratio','completion_ratio','fscore','normal_average']

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def draws():
    rng=np.random.RandomState(0)
    return [(rng.random_sample(N),rng.random_sample((N,2))) for _ in range(4)]

def sample(path, requests):
    ply=PlyData.read(str(path),mmap='r',known_list_len={'face':{'vertex_indices':3}})
    v=ply['vertex'].data; faces=ply['face'].data['vertex_indices']
    def triangles(ids):
        idx=faces[ids]
        return np.stack([v[k][idx] for k in ('x','y','z')],axis=-1).astype(np.float64)
    with tempfile.TemporaryDirectory(prefix='surface_cdf_',dir=OUT) as tmp:
        cdf=np.memmap(Path(tmp)/'cdf.bin',mode='w+',dtype=np.float64,shape=(len(faces),))
        offset=0.
        for start in range(0,len(faces),100000):
            stop=min(start+100000,len(faces))
            tri=triangles(slice(start,stop))
            area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)*0.5
            assert np.isfinite(area).all()
            acc=np.cumsum(area)+offset
            cdf[start:stop]=acc;offset=float(acc[-1])
        assert offset>0
        samples=[]
        for u,uv0 in requests:
            ids=np.searchsorted(cdf,u*offset,side='right')
            tri=triangles(ids)
            uv=uv0.copy(); mask=uv.sum(axis=1)>1;uv[mask]=1-uv[mask]
            e1,e2=tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]
            points=tri[:,0]+uv[:,0,None]*e1+uv[:,1,None]*e2
            normal=np.cross(e1,e2);length=np.linalg.norm(normal,axis=1)
            assert (length>0).all()
            normal/=length[:,None]
            samples.append((points,normal))
        del cdf
    return samples

def metrics(rec,gt):
    r,g=rec[0][0],gt[0][0]
    d_r=cKDTree(g).query(r)[0];d_g=cKDTree(r).query(g)[0]
    precision=float(np.mean(d_r<0.05));recall=float(np.mean(d_g<0.05))
    rp,rn=rec[1];gp,gn=gt[1]
    # Match evaluator's float32 coordinates for nearest-neighbor normal matching.
    rp=rp.astype(np.float32);gp=gp.astype(np.float32)
    ri=cKDTree(gp).query(rp)[1];gi=cKDTree(rp).query(gp)[1]
    normal=0.5*(np.abs(np.sum(rn*gn[ri],axis=1)).mean()+np.abs(np.sum(gn*rn[gi],axis=1)).mean())
    acc=float(d_r.mean()*100);comp=float(d_g.mean()*100)
    return dict(accuracy=acc,completion=comp,chamfer_distance=(acc+comp)/2,
                precision_ratio=precision*100,completion_ratio=recall*100,
                fscore=200*precision*recall/(precision+recall) if precision+recall else 0.,
                normal_average=float(normal*100))

def dump(path,data):
    tmp=path.with_suffix('.json.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)

