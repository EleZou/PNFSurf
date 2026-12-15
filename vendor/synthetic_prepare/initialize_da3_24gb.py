#!/usr/bin/env python3
"""Use DA3's native independent-frame decoder chunking on 24 GB GPUs."""
import functools
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "branches/ambisur"
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(SOURCE / "third_party/depth_anything_3/src"))


def patch_decoder_chunks():
    from depth_anything_3.model.dualdpt import DualDPT
    from depth_anything_3.model.dpt import DPT
    for cls in [DualDPT, DPT]:
        cls.forward = functools.partialmethod(cls.forward, chunk_size=2)


if __name__ == "__main__":
    patch_decoder_chunks()
    import initialize
    initialize.main()
