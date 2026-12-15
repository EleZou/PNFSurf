#!/usr/bin/env python3
"""Native DA3 initialization with measured memory and full-key query partitioning."""
import json
import os
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent/'branches/ambisur/third_party/depth_anything_3/src')]
from scripts.initialization_io import save, sha


def main():
    import torch
    from depth_anything_3.api import DepthAnything3
    from initialize import parser
    from scripts.initialization import prepare
    from suite.bounded_attention import install
    args = parser().parse_args()
    counters = install()
    original = DepthAnything3.inference
    result = args.output/'.initialization/adapter_result.json'
    class HeadroomError(RuntimeError):
        pass
    def infer(self, images, *positional, **kwargs):
        torch.cuda.empty_cache()
        free,total = torch.cuda.mem_get_info()
        other = max(0,total-free-torch.cuda.memory_reserved())
        torch.cuda.reset_peak_memory_stats()
        started=time.monotonic()
        prediction = original(self,images,*positional,**kwargs)
        torch.cuda.synchronize()
        headroom=(total-other-torch.cuda.max_memory_reserved())/2**30
        with (args.output/'.initialization/memory.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(views=len(images),seconds=time.monotonic()-started,
                headroom_GiB=headroom,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                attention=counters))+'\n')
        if headroom < 1.:
            raise HeadroomError(f'DA3 block leaves only {headroom:.3f} GiB')
        return prediction
    DepthAnything3.inference=infer
    try:
        metadata=prepare(args)
    except (torch.OutOfMemoryError,HeadroomError) as exc:
        save(result,dict(state='memory_limit',error=str(exc)))
        raise
    save(result,dict(state='complete',chunk_size=args.chunk_size,seed_sha256=metadata['seed_sha256'],
        attention_adapter_sha256=sha(ROOT/'suite/bounded_attention.py')))

if __name__ == '__main__':
    main()
