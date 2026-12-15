"""Shared, validated closed-boundary and independent-depth support predicates."""

from functools import lru_cache

import numpy as np

from scipy.spatial import Delaunay

from matplotlib.path import Path as Polygon

def read_compact(path):
    fields=[];active=False
    mapping={'float':'<f4','double':'<f8','uchar':'u1'}
    with path.open('rb') as stream:
        while True:
            raw = stream.readline()
            if not raw:
                raise ValueError('Incomplete PLY header')
            line = raw.decode().strip().split()
            if not line:
                continue
            if line[:2]==['element','vertex']:nv=int(line[2]);active=True
            elif line[:2]==['element','face']:nf=int(line[2]);active=False
            elif active and line[0]=='property':fields.append((line[2],mapping[line[1]]))
            if line==['end_header']:break
        offset=stream.tell()
    vd=np.dtype(fields);fd=np.dtype([('count','u1'),('indices','<i4',(3,))])
    vertices=np.memmap(path,dtype=vd,offset=offset,shape=(nv,),mode='r')
    faces=np.memmap(path,dtype=fd,offset=offset+nv*vd.itemsize,shape=(nf,),mode='r')
    xyz=np.stack([vertices[k] for k in ['x','y','z']],axis=1)
    return vertices,faces,xyz,offset

def boundary_loops(xyz,faces,center,radius):
    # Work only near the main object. Any boundary introduced by this working
    # region is rejected below, so it cannot be mistaken for a true mesh hole.
    near=np.linalg.norm(xyz-center,axis=1)<radius
    selected=[]
    for start in range(0,len(faces),131072):
        ff=faces['indices'][start:start+131072];keep=near[ff].all(1)
        if keep.any():selected.append(np.asarray(ff[keep]))
    if not selected:return []
    ff=np.concatenate(selected);del selected
    oriented=np.concatenate([ff[:,[0,1]],ff[:,[1,2]],ff[:,[2,0]]]);del ff
    low=np.minimum(oriented[:,0],oriented[:,1]).astype(np.uint64)
    high=np.maximum(oriented[:,0],oriented[:,1]).astype(np.uint64)
    keys=(low<<np.uint64(32))|high;del low,high
    order=np.argsort(keys);sorted_keys=keys[order]
    single=np.ones(len(keys),dtype=bool)
    same=sorted_keys[1:]==sorted_keys[:-1];single[1:]&=~same;single[:-1]&=~same
    edges=oriented[order[single]];del oriented,keys,order,sorted_keys,single,same
    outgoing={};incoming={}
    for a,b in edges:
        outgoing.setdefault(int(a),[]).append(int(b));incoming.setdefault(int(b),[]).append(int(a))
    visited=set();loops=[]
    for start in outgoing:
        if start in visited or len(outgoing[start])!=1 or len(incoming.get(start,[]))!=1:continue
        chain=[];current=start
        for _ in range(20000):
            if current in visited:break
            visited.add(current);chain.append(current)
            if len(outgoing.get(current,[]))!=1 or len(incoming.get(current,[]))!=1:break
            current=outgoing[current][0]
            if current==start:
                if len(chain)>=3:
                    ids=np.asarray(chain,dtype=np.int32)
                    if np.linalg.norm(xyz[ids]-center,axis=1).max()<radius*.95:loops.append(ids)
                break
    return loops

def triangulate(ids,xyz,voxel,radius,policy=None):
    policy = policy or {}
    points=xyz[ids].astype(np.float64);center=points.mean(0)
    _,singular,axes=np.linalg.svd(points-center,full_matrices=False)
    if len(singular)<3 or singular[1]<voxel:return None
    residual=np.abs((points-center)@axes[2]);diameter=np.linalg.norm(points.max(0)-points.min(0))
    if (residual.max() > policy.get('max_planarity_error_voxels', 2)*voxel
            or diameter > radius*policy.get('max_hole_diameter_working_radius_factor', .65)):
        return None
    xy=(points-center)@axes[:2].T;polygon=Polygon(np.vstack([xy,xy[:1]]),closed=True)
    try:triangles=Delaunay(xy).simplices
    except Exception:return None
    qq=xy[triangles]
    test=np.concatenate([qq.mean(1),.5*(qq[:,0]+qq[:,1]),.5*(qq[:,1]+qq[:,2]),.5*(qq[:,2]+qq[:,0])])
    keep=polygon.contains_points(test,radius=1e-8).reshape(4,-1).all(0)
    triangles=triangles[keep]
    if not len(triangles):return None
    # Every edge in the measured boundary must be connected exactly once by the
    # patch. Reject unconstrained Delaunay results that cut across concavities.
    local_edges=np.concatenate([triangles[:,[0,1]],triangles[:,[1,2]],triangles[:,[2,0]]])
    counts={}
    for a,b in local_edges:
        key=tuple(sorted((int(a),int(b))));counts[key]=counts.get(key,0)+1
    for i in range(len(ids)):
        if counts.get(tuple(sorted((i,(i+1)%len(ids)))))!=1:return None
    boundary={tuple(sorted((i,(i+1)%len(ids)))) for i in range(len(ids))}
    if any(count>2 or (count==1 and edge not in boundary) for edge,count in counts.items()):return None
    orientation=sum(np.cross(xy[i],xy[(i+1)%len(ids)]) for i in range(len(ids)))
    cross=np.cross(qq[keep,1]-qq[keep,0],qq[keep,2]-qq[keep,0])
    # The patch boundary has opposite winding to the original boundary.
    reverse=np.sign(cross)==np.sign(orientation)
    triangles[reverse]=triangles[reverse][:,[0,2,1]]
    faces=ids[triangles]
    samples=xyz[faces].mean(1)
    if len(samples)>192:samples=samples[np.linspace(0,len(samples)-1,192).astype(int)]
    return faces,samples,dict(boundary_vertices=len(ids),diameter=float(diameter),max_planarity_error=float(residual.max()))

@lru_cache(maxsize=512)
def observed_depth(path):
    if path.endswith('.npy'):
        return np.load(path, mmap_mode='r', allow_pickle=False)
    with np.load(path) as arrays:return arrays['depth']

def supported(samples,cache,rows,voxel):
    hits=np.zeros(len(samples),dtype=np.int16);contradictions=np.zeros_like(hits);cameras=[];positions=[]
    for row in rows:
        camera=row['camera'];R=np.asarray(camera['rotation']);T=-R.T@np.asarray(camera['position'])
        divisor=row.get('resolution_divisor',2)
        cp=samples@R+T;z=cp[:,2];width=round(camera['width']/divisor);height=round(camera['height']/divisor)
        x=np.rint(cp[:,0]/np.maximum(z,.001)*camera['fx']*width/camera['width']+width/2).astype(int)
        y=np.rint(cp[:,1]/np.maximum(z,.001)*camera['fy']*height/camera['height']+height/2).astype(int)
        valid=(z>0)&(x>=0)&(x<width)&(y>=0)&(y<height)
        if valid.sum()<len(samples)*.5:continue
        depth=observed_depth(str(cache/row['file']))
        measured=np.zeros_like(z);measured[valid]=depth[y[valid],x[valid]]
        tolerance=np.maximum(3*voxel,.0015*np.maximum(z,0))
        agree=valid&(measured>0)&(np.abs(measured-z)<tolerance)
        position=np.asarray(camera['position'])
        independent=all(np.linalg.norm(position-previous)>4*voxel for previous in positions)
        if agree.sum()>=max(1,len(samples)*.5) and independent:
            cameras.append(camera['img_name']);positions.append(position)
            hits+=agree.astype(np.int16)
        # An observation behind the candidate contradicts filling visible free
        # space; foreground occlusion is allowed and supplies no support.
        contradictions+=(valid&(measured>z+2*tolerance)).astype(np.int16)
    accepted=(hits>=2).mean()>=.95 and len(cameras)>=3 and (contradictions>2).mean()<.05
    return bool(accepted),dict(supported_fraction=float((hits>=2).mean()),supporting_views=cameras,
        free_space_conflict_fraction=float((contradictions>2).mean()),minimum_independent_support=2)

def supported_batch(proposals,cache,rows,voxel,policy=None):
    """The same per-hole decisions, projecting many small holes in one pass."""
    if not proposals:return []
    policy = policy or {}
    min_per_sample = policy.get('minimum_support_per_sample', 2)
    min_views = policy.get('minimum_supporting_views', 3)
    min_fraction = policy.get('minimum_supported_fraction', .95)
    max_conflicts = policy.get('maximum_free_space_conflict_fraction', .05)
    sizes=np.asarray([len(samples) for samples in proposals],dtype=np.int32)
    samples=np.concatenate(proposals);groups=np.repeat(np.arange(len(sizes)),sizes)
    starts=np.r_[0,np.cumsum(sizes)[:-1]]
    hits=np.zeros(len(samples),np.int16);conflicts=np.zeros_like(hits)
    selected=np.zeros((len(sizes),len(rows)),bool)
    positions=np.asarray([row['camera']['position'] for row in rows])
    near=np.linalg.norm(positions[:,None]-positions[None],axis=-1)<=4*voxel
    for j,row in enumerate(rows):
        camera=row['camera'];R=np.asarray(camera['rotation']);T=-R.T@positions[j]
        divisor=row.get('resolution_divisor',2);width=round(camera['width']/divisor);height=round(camera['height']/divisor)
        cp=samples@R+T;z=cp[:,2]
        x=np.rint(cp[:,0]/np.maximum(z,.001)*camera['fx']*width/camera['width']+width/2).astype(int)
        y=np.rint(cp[:,1]/np.maximum(z,.001)*camera['fy']*height/camera['height']+height/2).astype(int)
        visible=(z>0)&(x>=0)&(x<width)&(y>=0)&(y<height)
        visible_groups=np.add.reduceat(visible.astype(np.int32),starts)>=sizes*.5
        if not visible_groups.any():continue
        depth=observed_depth(str(cache/row['file']))
        measured=np.zeros_like(z);measured[visible]=depth[y[visible],x[visible]]
        if 'max_depth' in row:
            measured[~np.isfinite(measured) | (measured <= 0) | (measured > row['max_depth'])] = 0
        tolerance=np.maximum(3*voxel,.0015*np.maximum(z,0))
        agree=visible&(measured>0)&(np.abs(measured-z)<tolerance)
        enough=np.add.reduceat(agree.astype(np.int32),starts)>=np.maximum(1,sizes*.5)
        independent=~selected[:,near[j]].any(1)
        choose=visible_groups&enough&independent;selected[:,j]=choose
        hits+=(agree&choose[groups]).astype(np.int16)
        conflicts+=(visible&(measured>z+2*tolerance)&visible_groups[groups]).astype(np.int16)
    fractions=np.add.reduceat((hits>=min_per_sample).astype(np.int32),starts)/sizes
    conflict_fractions=np.add.reduceat((conflicts>2).astype(np.int32),starts)/sizes
    results=[]
    for i in range(len(sizes)):
        cameras=[row['camera']['img_name'] for j,row in enumerate(rows) if selected[i,j]]
        ok=fractions[i]>=min_fraction and len(cameras)>=min_views and conflict_fractions[i]<max_conflicts
        results.append((bool(ok),dict(supported_fraction=float(fractions[i]),supporting_views=cameras,
            free_space_conflict_fraction=float(conflict_fractions[i]),minimum_independent_support=min_per_sample)))
    return results
