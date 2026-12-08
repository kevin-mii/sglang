#!/usr/bin/env python3
"""Does the parallel_safetensors `auto` probe classify a cold file as hot?

Replicates page_cache_is_hot() from kevin-mii/sglang parallel-safetensors-diffusion
(mincore sample, then 4 x 16 MiB buffered preads spread over the slab, hot if
>= 5 GB/s) on files evicted with fadvise(DONTNEED), and on warm files.
usage: probe_check.py FILE...
"""
import os
import sys
import time

import pagecache

N, B, THRESH = 4, 16 << 20, 5e9


def probe(path):
    size = os.path.getsize(path)
    stride = size // N
    fd = os.open(path, os.O_RDONLY)
    t = time.perf_counter()
    for i in range(N):
        os.pread(fd, B, i * stride)
    dt = time.perf_counter() - t
    os.close(fd)
    return N * B / dt


for state in ("cold", "warm"):
    for f in sys.argv[1:]:
        if state == "cold":
            pagecache.evict(f)
        else:
            with open(f, "rb") as h:
                while h.read(256 << 20):
                    pass
        r, s = pagecache.resident_bytes(f)
        rate = probe(f)
        print(f"{state} {os.path.basename(f)} resident={r/s:.2f} probe={rate/1e9:.2f} GB/s "
              f"-> {'HOT (buffered)' if rate >= THRESH else 'cold (O_DIRECT)'}")
        if state == "cold":
            pagecache.evict(f)
