#!/usr/bin/env python3
"""Compare exact view-batched kernels, mixed dimensions, modes and streams."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from pnf_rendering import ReplayView,FrozenRenderingObjective,unpack_symmetric
from pnf_render_batch import quadratic
from test_pnf_image_gpu import synthetic_view


def run():
    view,_,_,_=synthetic_view()
    # Use a smaller view with the same valid prefix and exact tile list. This
    # is an arbitrary frozen linear operator, compared against original replay.
    w,h=13,11;p=w*h
    small=ReplayView((view.xy,view.conic,view.ranges[:2],view.ids,view.last[:p]),
        view.alpha[:p],view.valid[:p],view.target[:p],view.omega[:p],view.n,w,h,'small')
    views=[view,small,view,small,view]
    obj=FrozenRenderingObjective(views,view.n,torch.device('cuda'),normalization=7.,
                                 metadata={'evaluation_backend':'fused_cuda_warp'})
    field=unpack_symmetric(torch.randn(view.n,6,device='cuda'))
    rg,re=obj.gradient_energy(field)
    records=[]
    for batch in (1,2,4,8,16):
        for gradient,collect in ((True,True),(True,False),(False,True)):
            for stream_test in (False,True):
                stream=torch.cuda.Stream() if stream_test else torch.cuda.current_stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    g,e=quadratic(obj,field,gradient,collect,batch)
                torch.cuda.current_stream().wait_stream(stream)
                if gradient:torch.testing.assert_close(g,rg,atol=3e-6,rtol=3e-5)
                else:assert g is None
                if collect:torch.testing.assert_close(e,re,atol=3e-6,rtol=3e-6)
                else:assert e is None
                records.append(dict(batch=batch,gradient=gradient,collect=collect,
                    nondefault_stream=stream_test,max_gradient_error=float((g-rg).abs().max()) if gradient else None,
                    energy_error=float((e-re).abs()) if collect else None))
    for v in views:v.valid.zero_();v.omega.zero_()
    g,e=quadratic(obj,field);assert g.count_nonzero()==0 and e==0
    return dict(passed=True,records=records,mixed_dimensions=True,empty_support=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();torch.set_num_threads(8)
    result=run();args.output.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS batch replay: %d cases, mixed dimensions, streams and empty support'%len(result['records']),flush=True)
