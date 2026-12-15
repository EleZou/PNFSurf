"""Bridge short surface cracks using original boundary topology and training depths."""
from pathlib import Path
import gc
import json
import os
import shutil

import numpy as np
from scipy.spatial import cKDTree

from .floaters import save,sha
from .holes import read_compact,supported_batch,observed_depth

ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'configs/mesh/outdoor.json'


def edge_keys(edges):
    edges=np.asarray(edges)
    a=np.minimum(edges[:,0],edges[:,1]).astype(np.uint64)
    b=np.maximum(edges[:,0],edges[:,1]).astype(np.uint64)
    return (a<<np.uint64(32))|b


def contains_sorted(keys,query):
    query=np.asarray(query,dtype=np.uint64)
    if not len(keys):return np.zeros(query.shape,bool)
    positions=np.searchsorted(keys,query)
    return (positions<len(keys))&(keys[np.minimum(positions,len(keys)-1)]==query)


def boundary_geometry(xyz,faces,center,radius):
    """Count actual incident faces; never turn the working sphere into a hole."""
    near=np.linalg.norm(xyz-center,axis=1)<radius*.95
    keys=[];oriented=[];owners=[]
    for start in range(0,len(faces),131072):
        ff=np.asarray(faces['indices'][start:start+131072])
        for left,right in [(0,1),(1,2),(2,0)]:
            edges=ff[:,[left,right]]
            keep=near[edges].all(1)
            if not keep.any():continue
            edges=edges[keep]
            oriented.append(edges.copy());keys.append(edge_keys(edges))
            owners.append(np.flatnonzero(keep).astype(np.int64)+start)
    if not keys:return np.empty((0,2),np.int32),np.empty((0,3)),np.empty(0,np.uint64)
    keys=np.concatenate(keys);oriented=np.concatenate(oriented);owners=np.concatenate(owners)
    order=np.argsort(keys);sorted_keys=keys[order]
    single=np.ones(len(keys),bool)
    same=sorted_keys[1:]==sorted_keys[:-1];single[1:]&=~same;single[:-1]&=~same
    selected=order[single]
    edges=oriented[selected]
    triangles=np.asarray(faces['indices'][owners[selected]])
    points=xyz[triangles]
    normal=np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0]).astype(np.float64)
    length=np.linalg.norm(normal,axis=1)
    normal/=np.maximum(length[:,None],1e-30)
    keep=np.isfinite(normal).all(1)&(length>0)
    return edges[keep],normal[keep],sorted_keys


def bridge_proposals(xyz,edges,normals,original_keys,voxel,config):
    """Propose exterior-facing quads between short, opposite directed boundaries."""
    if len(edges)<2:return []
    p=xyz[edges].astype(np.float64)
    vector=p[:,1]-p[:,0];length=np.linalg.norm(vector,axis=1)
    good=(length>voxel*.05)&(length<=config['maximum_boundary_edge_voxels']*voxel)
    ids=np.flatnonzero(good)
    if len(ids)<2:return []
    points=p[ids];mid=points.mean(1);normal=normals[ids]
    tangent=vector[ids]/length[ids,None]
    maximum=config['maximum_gap_voxels']*voxel
    tree=cKDTree(mid)
    candidates=[]
    for start in range(0,len(ids),32768):
        _,neighbors=tree.query(mid[start:start+32768],k=min(8,len(ids)),distance_upper_bound=maximum,workers=4)
        if neighbors.ndim==1:neighbors=neighbors[:,None]
        i=np.repeat(np.arange(start,min(start+32768,len(ids))),neighbors.shape[1])
        j=neighbors.reshape(-1)
        valid=(j<len(ids))&(i<j);i=i[valid];j=j[valid]
        if not len(i):continue
        a,b=points[i,0],points[i,1];c,d=points[j,0],points[j,1]
        # Pairing is a<->d and b<->c because boundary directions must oppose.
        dist1=np.linalg.norm(a-d,axis=1);dist2=np.linalg.norm(b-c,axis=1)
        separation=mid[j]-mid[i]
        interior1=np.cross(normal[i],tangent[i]);interior2=np.cross(normal[j],tangent[j])
        valid=(np.maximum(dist1,dist2)<=maximum)&(np.minimum(dist1,dist2)>voxel*.05)
        valid&=(np.sum(tangent[i]*tangent[j],axis=1)<=-config['minimum_edge_direction_cosine'])
        valid&=(np.sum(normal[i]*normal[j],axis=1)>=config['minimum_surface_normal_cosine'])
        valid&=(np.minimum(length[ids[i]],length[ids[j]])>=.5*np.maximum(length[ids[i]],length[ids[j]]))
        valid&=(np.sum(separation*interior1,axis=1)<-voxel*.025)
        valid&=(np.sum(-separation*interior2,axis=1)<-voxel*.025)
        valid&=(np.abs(np.sum(separation*normal[i],axis=1))<=config['maximum_plane_offset_voxels']*voxel)
        valid&=(np.abs(np.sum(separation*normal[j],axis=1))<=config['maximum_plane_offset_voxels']*voxel)
        for u,v,width in zip(i[valid],j[valid],np.maximum(dist1,dist2)[valid]):
            e1,e2=edges[ids[u]],edges[ids[v]]
            aa,bb,cc,dd=map(int,[e1[0],e1[1],e2[0],e2[1]])
            if len({aa,bb,cc,dd})!=4:continue
            connectors=np.array([[aa,dd],[cc,bb]],np.int32)
            if contains_sorted(original_keys,edge_keys(connectors)).any():continue
            triangles=np.array([[bb,aa,dd],[bb,dd,cc]],np.int32)
            q=xyz[triangles].astype(np.float64)
            cross=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);area=np.linalg.norm(cross,axis=1)
            if (area<voxel*voxel*.01).any():continue
            average=normal[u]+normal[v];average/=np.linalg.norm(average)
            if ((cross@average)/area<config['minimum_surface_normal_cosine']).any():continue
            # Check interior and near-edge samples, not just a single centroid.
            weights=np.array([[1/3,1/3,1/3],[.6,.2,.2],[.2,.6,.2],[.2,.2,.6],
                              [.45,.45,.1],[.1,.45,.45],[.45,.1,.45]])
            samples=np.einsum('wi,tij->twj',weights,q).reshape(-1,3)
            candidates.append(dict(edges=[int(ids[u]),int(ids[v])],triangles=triangles,samples=samples,
                                   connectors=connectors,width=float(width)))
    # Each original boundary edge can be consumed once. Connector checks below
    # allow adjacent quads to share edges with opposite winding, at most twice.
    candidates.sort(key=lambda p:(p['width'],tuple(p['edges'])))
    return candidates


def topology_select(proposals,minimum_pairs=2):
    used=set();connector_usage={};selected=[]
    for proposal in proposals:
        if any(i in used for i in proposal['edges']):continue
        # Connector orientation in the two proposed triangles: a->d and c->b.
        directed=proposal['connectors'];keys=edge_keys(directed)
        valid=True
        for key,(a,b) in zip(keys,directed):
            previous=connector_usage.get(int(key),[])
            if len(previous)>=2 or any(x==int(a) and y==int(b) for x,y in previous):valid=False
        if not valid:continue
        used.update(proposal['edges'])
        for key,(a,b) in zip(keys,directed):connector_usage.setdefault(int(key),[]).append((int(a),int(b)))
        selected.append(proposal)
    # A real seam should continue across neighboring original boundary edges;
    # isolated nearest-neighbor quads are too ambiguous to accept by default.
    adjacency={};parent=list(range(len(selected)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,p in enumerate(selected):
        for key in edge_keys(p['connectors']):
            if int(key) in adjacency:
                a,b=find(i),find(adjacency[int(key)]);parent[a]=b
            adjacency[int(key)]=i
    counts={}
    for i in range(len(selected)):counts[find(i)]=counts.get(find(i),0)+1
    return [p for i,p in enumerate(selected) if counts[find(i)]>=minimum_pairs]


def append_exact(source,output,patches):
    with source.open('rb') as stream:
        header=b''
        while not header.endswith(b'end_header\n'):
            line=stream.readline()
            if not line:raise ValueError('Incomplete mesh header')
            header+=line
    if not len(patches):
        try:os.link(source,output)
        except OSError:shutil.copyfile(source,output)
        return
    lines=header.decode().splitlines()
    index=next(i for i,line in enumerate(lines) if line.startswith('element face '))
    original=int(lines[index].split()[2]);lines[index]='element face '+str(original+len(patches))
    new_header=('\n'.join(lines)+'\n').encode()
    temporary=output.with_suffix('.partial.ply')
    with source.open('rb') as src,temporary.open('wb') as dst:
        src.seek(len(header));dst.write(new_header);shutil.copyfileobj(src,dst,8*1024**2)
        dtype=np.dtype([('count','u1'),('indices','<i4',(3,))]);block=np.empty(len(patches),dtype)
        block['count']=3;block['indices']=patches;block.tofile(dst);dst.flush();os.fsync(dst.fileno())
    temporary.replace(output)
    # Verify exact original vertex+face prefix; the only new records are faces.
    first=__import__('hashlib').sha256();second=__import__('hashlib').sha256()
    with source.open('rb') as a,output.open('rb') as b:
        a.seek(len(header));b.seek(len(new_header))
        for chunk in iter(lambda:a.read(8*1024**2),b''):
            first.update(chunk);second.update(b.read(len(chunk)))
    if first.digest()!=second.digest():raise ValueError('Gap repair moved original mesh records')


def repair_file(source,output,cache,views,voxel,center,radius,report_path,progress=None,support_policy=None):
    source,output,cache=Path(source),Path(output),Path(cache)
    config=json.loads(CONFIG.read_text())['gap_completion']
    identity=dict(source_sha256=sha(source),policy_sha256=sha(CONFIG),implementation_sha256=sha(Path(__file__)),
                  support_implementation_sha256=sha(Path(__file__).with_name('holes.py')),
                  voxel=float(voxel),center=np.asarray(center).tolist(),radius=float(radius))
    if support_policy is not None:
        identity['support_policy'] = support_policy
    if source.resolve()==output.resolve():raise ValueError('Gap repair requires a separate output')
    if output.exists():
        old=json.loads(Path(report_path).read_text())
        if old['identity']!=identity or sha(output)!=old['output_sha256']:raise ValueError('Gap repair output changed')
        return old
    if progress:progress(dict(phase='detect_surface_gaps'))
    vertices,faces,xyz,_=read_compact(source)
    edges,normals,keys=boundary_geometry(xyz,faces,np.asarray(center),radius)
    candidates=bridge_proposals(xyz,edges,normals,keys,voxel,config) if config['enabled'] else []
    del keys,normals;gc.collect()
    valid=[];trials=[]
    for start in range(0,len(candidates),256):
        batch=candidates[start:start+256]
        observations=supported_batch([p['samples'] for p in batch],cache,views,voxel,support_policy)
        for p,(accepted,evidence) in zip(batch,observations):
            trials.append(dict(boundary_edges=p['edges'],width=p['width'],depth_supported=accepted,**evidence))
            if accepted:valid.append(p)
        if progress:progress(dict(phase='validate_surface_gap_support',tested=len(trials),proposals=len(candidates)))
    observed_depth.cache_clear()
    selected=topology_select(valid,config['minimum_neighboring_edge_pairs'])
    patches=np.concatenate([p['triangles'] for p in selected]) if selected else np.empty((0,3),np.int32)
    append_exact(source,output,patches)
    result=dict(identity=identity,output=str(output),output_sha256=sha(output),
                boundary_edges=len(edges),proposed_edge_pairs=len(candidates),depth_supported_pairs=len(valid),
                accepted_edge_pairs=len(selected),added_triangles=len(patches),trials=trials,
                original_vertices_moved=False,original_faces_removed=False,GT_access=False,
                limitation='short locally coplanar gaps with independently observed training depth support')
    save(report_path,result)
    return result
