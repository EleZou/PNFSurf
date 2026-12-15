"""Read memory after real operations; no training/solver settings are changed."""
import json
from pathlib import Path


def record_memory(model_path,iteration,phase):
    import torch
    from pnfsurf_host_resources import memory_snapshot
    torch.cuda.synchronize()
    free,total=torch.cuda.mem_get_info()
    row=dict(iteration=iteration,phase=phase,allocated_GiB=torch.cuda.memory_allocated()/2**30,
        reserved_GiB=torch.cuda.memory_reserved()/2**30,peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
        driver_free_GiB=free/2**30,device_GiB=total/2**30,host=memory_snapshot())
    with (Path(model_path)/'gpu_memory_diagnostic.jsonl').open('a') as stream:
        stream.write(json.dumps(row)+'\n')
    print('[GPU memory diagnostic]',json.dumps(row),flush=True)
