#!/usr/bin/env python3
import argparse
import gc
import json
from pathlib import Path
import statistics
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.spatial import cKDTree
import torch
from pnf_knn_gpu import exact_knn,extension


def save(path,value):
    t=path.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(path)


def reference(points):
    tree=cKDTree(points,leafsize=64,compact_nodes=False,balanced_tree=False)
    d,i=tree.query(points,k=17,workers=16)
    return i[:,1:],d[:,1:].astype(np.float32)


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True);torch.set_num_threads(8)
    extension();result=dict(passed=False,cases=[],real=[]);save(a.output,result)
    rng=np.random.RandomState(57)
    for n in (18,31,257,4097,20001):
        for variant in ('random','plane','duplicates','line'):
            points=rng.normal(size=(n,3)).astype(np.float32)
            if variant=='plane':points[:,2]=0
            if variant=='duplicates':points[::11]=points[0]
            if variant=='line':points[:,1:]=0
            expected,dist=reference(points);xyz=torch.from_numpy(points).cuda();diag={}
            out,d=exact_knn(xyz,diagnostics=diag)
            np.testing.assert_array_equal(out.cpu().numpy(),expected)
            np.testing.assert_array_equal(d.cpu().numpy(),dist)
            result['cases'].append(dict(n=n,variant=variant,identical=True,**diag));save(a.output,result)
    # Explicit non-default stream test with producer dependency.
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):out,d=exact_knn(xyz)
    stream.synchronize();np.testing.assert_array_equal(out.cpu().numpy(),expected)
    if a.checkpoint:
        payload=torch.load(a.checkpoint,map_location='cpu');points=payload['gaussians'][1].detach().float().numpy().copy()
        del payload;gc.collect();xyz=torch.from_numpy(points).cuda()
        started=time.perf_counter();expected,dist=reference(points);result['cpu_seconds']=time.perf_counter()-started
        for leaf in (4,8,16,32):
            exact_knn(xyz,leafsize=leaf);torch.cuda.synchronize()
            for _ in range(2):
                diag={};torch.cuda.reset_peak_memory_stats();base=torch.cuda.memory_allocated()
                torch.cuda.synchronize();started=time.perf_counter();out,d=exact_knn(xyz,leafsize=leaf,diagnostics=diag);torch.cuda.synchronize()
                elapsed=time.perf_counter()-started
                np.testing.assert_array_equal(out.cpu().numpy(),expected);np.testing.assert_array_equal(d.cpu().numpy(),dist)
                row=dict(seconds=elapsed,peak_extra_mib=(torch.cuda.max_memory_allocated()-base)/2**20,identical=True,**diag)
                result['real'].append(row);save(a.output,result);print(row,flush=True)
    result['passed']=True;save(a.output,result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
