"""Event-only allocator reclamation; original birth safety limits unchanged."""
import os
import torch


def enabled():return os.environ.get('PNFSURF_RUN_MEMORY_RECLAIM','0')=='1'


def needs_reclaim(free,reserved,allocated,minimum):
    return free<minimum and reserved-allocated>=256*2**20


@torch.no_grad()
def birth_memory(device,minimum):
    free,total=torch.cuda.mem_get_info(device)
    allocated=torch.cuda.memory_allocated(device);reserved=torch.cuda.memory_reserved(device)
    report=dict(driver_free_before_mib=free/2**20,allocated_mib=allocated/2**20,
        reserved_before_mib=reserved/2**20,reclaimed=False,minimum_free_mib=minimum/2**20)
    if enabled() and needs_reclaim(free,reserved,allocated,minimum):
        # Do not treat reserved-allocated as free space. Actually release what
        # the allocator can release and ask the driver again. Active tensors,
        # split-block fragments and the original future-workspace guards stay.
        with torch.cuda.device(device):
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
        free,total=torch.cuda.mem_get_info(device)
        report['reclaimed']=True
    report.update(driver_free_after_mib=free/2**20,
                  reserved_after_mib=torch.cuda.memory_reserved(device)/2**20)
    return free,total,report
