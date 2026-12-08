#!/usr/bin/env python3
"""Where does the warm DiT load time go? fp32 shard -> bf16 on GPU, per path.

Paths, all on one 4.9 GB fp32 shard (page cache warm unless --cold):
  mmap_to       safe_open(cpu) tensor .to('cuda', bf16)  (what main's loader does)
  mmap_to_f32   .to('cuda') then cast on GPU
  safe_cuda     safe_open(device='cuda') then cast on GPU
  pinned_odirect  O_DIRECT preadv into pinned host buffers, async H2D, cast on GPU
usage: h2d_bench.py [--cold] SHARD [SHARD...]
"""
import argparse
import json
import mmap
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from safetensors import safe_open

import pagecache


def sync():
    torch.cuda.synchronize()


def mmap_to(path, cast_on_gpu):
    out = {}
    with safe_open(path, "pt", device="cpu") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            if cast_on_gpu:
                out[k] = t.to("cuda").to(torch.bfloat16)
            else:
                out[k] = t.to(device="cuda", dtype=torch.bfloat16)
    sync()
    return out


def safe_cuda(path):
    out = {}
    with safe_open(path, "pt", device="cuda") as f:
        for k in f.keys():
            out[k] = f.get_tensor(k).to(torch.bfloat16)
    sync()
    return out


def pinned_odirect(path, threads=16, piece=64 << 20):
    """Read the whole file with O_DIRECT into pinned pieces, upload, then slice
    tensors out of one device buffer and cast to bf16."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    base = 8 + n
    size = os.path.getsize(path)
    dev = torch.empty(size, dtype=torch.uint8, device="cuda")
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    pieces = [(o, min(piece, size - o)) for o in range(0, size, piece)]
    streams = [torch.cuda.Stream() for _ in range(threads)]
    pins = [torch.empty(piece, dtype=torch.uint8).pin_memory() for _ in range(threads)]

    def work(i):
        j = i % threads
        o, ln = pieces[i]
        buf = pins[j]
        m = (ln + 4095) & ~4095
        mv = memoryview(buf.numpy())[:m]
        got = os.preadv(fd, [mv], o)
        assert got >= ln, (got, ln)
        s = streams[j]
        with torch.cuda.stream(s):
            dev[o:o + ln].copy_(buf[:ln], non_blocking=True)
        s.synchronize()  # buffer reuse

    # each thread j handles pieces j, j+threads, ... sequentially so buffers are not shared
    def lane(j):
        for i in range(j, len(pieces), threads):
            work(i)

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(lane, range(threads)))
    os.close(fd)
    out = {}
    dt = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}
    for k, meta in header.items():
        if k == "__metadata__":
            continue
        b, e = meta["data_offsets"]
        t = dev[base + b: base + e].view(dt[meta["dtype"]]).view(meta["shape"])
        out[k] = t.to(torch.bfloat16)
    del dev
    sync()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cold", action="store_true")
    ap.add_argument("--paths", nargs="+",
                    default=["mmap_to", "mmap_to_f32", "safe_cuda", "pinned_odirect"])
    ap.add_argument("shards", nargs="+")
    a = ap.parse_args()
    torch.empty(1, device="cuda")
    total = sum(os.path.getsize(s) for s in a.shards)
    fns = {"mmap_to": lambda p: mmap_to(p, False), "mmap_to_f32": lambda p: mmap_to(p, True),
           "safe_cuda": safe_cuda, "pinned_odirect": pinned_odirect}
    for name in a.paths:
        for rep in range(2):
            if a.cold:
                for s in a.shards:
                    pagecache.evict(s)
            else:
                for s in a.shards:  # warm the page cache
                    with open(s, "rb") as f:
                        while f.read(256 << 20):
                            pass
            t = time.perf_counter()
            for s in a.shards:
                out = fns[name](s)
                del out
            dt = time.perf_counter() - t
            torch.cuda.empty_cache()
            print(f"{name:15s} {'cold' if a.cold else 'warm'} rep={rep} {total/1e9:.1f}GB "
                  f"{dt:.2f}s {total/1e9/dt:.2f} GB/s", flush=True)


if __name__ == "__main__":
    main()
