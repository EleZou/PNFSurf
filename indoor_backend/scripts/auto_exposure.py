"""Decide scene exposure from shared COLMAP landmarks in training RGB only."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.initialization_io import read_model,save,sha
from scripts.initialization import choose_split

POLICY=dict(version='training_landmark_exposure_v1',max_landmarks=6000,max_image_dimension=1024,
    min_observations_per_view=30,min_covered_fraction=.6,min_connected_views=4,
    exposure_spread_stops=.25,validation_relative_improvement=.10,
    validation_absolute_improvement_stops=.02,robust_iterations=5,
    insufficient_evidence='disabled',selection_seed=42)


def fit_offsets(views,points,values,nviews,npoints):
    """Robust additive log2-linear-luminance model: point brightness + view EV."""
    from scipy.sparse import coo_matrix,vstack,csr_matrix
    from scipy.sparse.linalg import lsqr
    count=len(values);rows=np.arange(count)
    matrix=coo_matrix((np.ones(2*count),(np.r_[rows,rows],np.r_[views,nviews+points])),
                      shape=(count,nviews+npoints)).tocsr()
    # A single global gauge fixes the otherwise arbitrary exposure zero point.
    gauge=csr_matrix((np.ones(nviews)/max(nviews,1),(np.zeros(nviews,dtype=int),np.arange(nviews))),
                     shape=(1,nviews+npoints))
    weights=np.ones(count)
    solution=np.zeros(nviews+npoints)
    for _ in range(POLICY['robust_iterations']):
        scale=np.sqrt(weights)
        weighted=matrix.multiply(scale[:,None])
        system=vstack([weighted,gauge],format='csr')
        solution=lsqr(system,np.r_[values*scale,0.],atol=1e-7,btol=1e-7,iter_lim=300)[0]
        residual=values-matrix@solution
        spread=max(.03,1.4826*np.median(np.abs(residual-np.median(residual))))
        weights=np.minimum(1.,1.5*spread/np.maximum(np.abs(residual),1e-8))
    offsets=solution[:nviews]
    offsets-=np.median(offsets)
    return offsets


def centered_residual(values,points):
    result=values.copy()
    for point in np.unique(points):
        selected=points==point
        result[selected]-=np.median(values[selected])
    return float(np.median(np.abs(result)))


def decide(views,points,values,names):
    """Fit on 80% of landmarks, validate on disjoint landmarks (all train views)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    views=np.asarray(views,dtype=np.int64);points=np.asarray(points,dtype=np.int64)
    values=np.asarray(values,dtype=np.float64);nviews=len(names)
    counts=np.bincount(views,minlength=nviews)
    covered=counts>=POLICY['min_observations_per_view']
    keep=covered[views]
    views,points,values=views[keep],points[keep],values[keep]
    result=dict(enabled=False,reason='insufficient_matched_training_observations',training_views=nviews,
        covered_views=int(covered.sum()),covered_fraction=float(covered.mean()) if nviews else 0.,
        matched_observations=len(values),landmarks=int(len(np.unique(points))),policy=POLICY)
    if len(values)==0:return result
    _,points=np.unique(points,return_inverse=True)
    npoints=int(points.max()+1)
    edges=coo_matrix((np.ones(len(views)),(views,nviews+points)),shape=(nviews+npoints,nviews+npoints))
    _,labels=connected_components(edges+edges.T,directed=False)
    sizes=np.bincount(labels[:nviews],weights=covered.astype(int))
    largest=int(np.argmax(sizes))
    connected=covered & (labels[:nviews]==largest)
    selected=connected[views];views,points,values=views[selected],points[selected],values[selected]
    result.update(connected_views=int(connected.sum()),connected_fraction=float(connected.mean()))
    if connected.sum()<POLICY['min_connected_views'] or connected.mean()<POLICY['min_covered_fraction']:
        return result
    _,points=np.unique(points,return_inverse=True);npoints=int(points.max()+1)
    rng=np.random.RandomState(POLICY['selection_seed'])
    order=rng.permutation(npoints);validation_points=order[:max(1,npoints//5)]
    validation=np.isin(points,validation_points);training=~validation
    if len(np.unique(views[training]))<int(connected.sum()):return result
    offsets=fit_offsets(views[training],points[training],values[training],nviews,npoints)
    before=centered_residual(values[validation],points[validation])
    after=centered_residual(values[validation]-offsets[views[validation]],points[validation])
    spread=float(np.percentile(offsets[connected],90)-np.percentile(offsets[connected],10))
    absolute=before-after;relative=absolute/max(before,1e-8)
    enabled=spread>=POLICY['exposure_spread_stops'] and relative>=POLICY['validation_relative_improvement'] \
        and absolute>=POLICY['validation_absolute_improvement_stops']
    result.update(enabled=bool(enabled),reason='consistent_view_exposure_variation' if enabled else 'weak_or_inconsistent_exposure_evidence',
        spread_p90_p10_stops=spread,validation_landmarks=len(validation_points),
        validation_error_before_stops=before,validation_error_after_stops=after,
        validation_relative_improvement=float(relative),validation_absolute_improvement_stops=float(absolute),
        fitted_view_offsets_stops={names[i]:float(offsets[i]) for i in range(nviews) if connected[i]},
        learned_offsets_used_as_training_initialization=False)
    return result


def analyze_scene(source,split_mode='input',output=None):
    from PIL import Image
    source=Path(source).resolve()
    cameras,images,landmarks=read_model(source)
    split=choose_split(images,source,split_mode)
    names=split['train'];view_id={name:i for i,name in enumerate(names)}
    by_id={image.id:image for image in images.values() if Path(image.name).stem in view_id}
    files={str(Path('images')/image.name):sha(source/'images'/image.name) for image in by_id.values()}
    sparse=source/'sparse'
    if (sparse/'0').exists():sparse=sparse/'0'
    for path in sorted(sparse.glob('*')):
        if path.suffix in ['.bin','.txt']:files[str(path.relative_to(source))]=sha(path)
    identity=dict(policy=POLICY,implementation_sha256=sha(Path(__file__)),training_views=names,input_sha256=files)
    if output is not None and Path(output).exists():
        old=json.loads(Path(output).read_text())
        if old.get('identity')==identity:return old
    eligible=[]
    for point in landmarks:
        track=np.asarray(point['track'])
        if not np.isfinite(point['error']) or point['error']>2:continue
        track=track[np.isin(track[:,0],list(by_id))]
        if len(track)>=3:eligible.append((point['id'],track))
    eligible.sort(key=lambda item:item[0])
    if len(eligible)>POLICY['max_landmarks']:
        rng=np.random.RandomState(POLICY['selection_seed'])
        eligible=[eligible[i] for i in sorted(rng.choice(len(eligible),POLICY['max_landmarks'],replace=False))]
    samples={key:[] for key in by_id}
    for point_index,(_,track) in enumerate(eligible):
        for image_id,keypoint in track:
            image=by_id[int(image_id)]
            if 0<=keypoint<len(image.xys):samples[int(image_id)].append((point_index,*image.xys[keypoint]))
    observation_views=[];observation_points=[];observation_values=[]
    for image_id,requests in samples.items():
        if not requests:continue
        image=by_id[image_id]
        with Image.open(source/'images'/image.name) as frame:
            width,height=frame.size
            frame=frame.convert('RGB');frame.thumbnail((POLICY['max_image_dimension'],)*2,Image.Resampling.BILINEAR)
            pixels=np.asarray(frame,dtype=np.float32)/255.
        height_small,width_small=pixels.shape[:2]
        requests=np.asarray(requests);xy=requests[:,1:]
        x=np.rint((xy[:,0]+.5)*width_small/width-.5).astype(int)
        y=np.rint((xy[:,1]+.5)*height_small/height-.5).astype(int)
        valid=(x>=1)&(x<width_small-1)&(y>=1)&(y<height_small-1)
        x=x.clip(1,width_small-2);y=y.clip(1,height_small-2)
        patch=np.stack([pixels[y+dy,x+dx] for dy in [-1,0,1] for dx in [-1,0,1]],axis=1)
        rgb=np.median(patch,axis=1)
        valid &= (rgb.min(axis=1)>.025)&(rgb.max(axis=1)<.96)
        linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
        luminance=linear@np.array([.2126,.7152,.0722])
        observation_views.extend([view_id[Path(image.name).stem]]*int(valid.sum()))
        observation_points.extend(requests[valid,0].astype(int).tolist())
        observation_values.extend(np.log2(luminance[valid].clip(1e-5)).tolist())
    # A landmark must have >=3 usable unsaturated training observations.
    counts=np.bincount(observation_points,minlength=len(eligible))
    valid=counts[np.asarray(observation_points,dtype=int)]>=3
    result=decide(np.asarray(observation_views)[valid],np.asarray(observation_points)[valid],
                  np.asarray(observation_values)[valid],names)
    report=dict(identity=identity,source=str(source),analyzed_at=datetime.now(timezone.utc).isoformat(),
        test_images_read=False,GT_used=False,decision=result,enabled=result['enabled'])
    if output is not None:save(output,report)
    print('[Exposure auto]',source.name,'ON' if report['enabled'] else 'OFF',result['reason'],flush=True)
    return report


def resolve_training_exposure(dataset,opt):
    """Direct train.py calls also obey the project-wide automatic default."""
    mode=getattr(opt,'exposure_policy','auto')
    if mode not in ['auto','on','off']:raise ValueError('exposure_policy must be auto, on or off')
    output=Path(dataset.model_path)/'exposure_decision.json'
    if mode=='auto':
        report=analyze_scene(dataset.source_path,'input' if dataset.eval else 'all',output)
        opt.exposure_compensation=report['enabled']
    else:
        opt.exposure_compensation=mode=='on'
        save(output,dict(mode=mode,enabled=opt.exposure_compensation,source='resolved scene recipe'))
    return opt.exposure_compensation


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--split',choices=['input','all','holdout'],default='input')
    args=parser.parse_args();analyze_scene(args.source,args.split,args.output)
