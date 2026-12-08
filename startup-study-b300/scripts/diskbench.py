#!/usr/bin/env python3
"""Raw read throughput: buffered vs O_DIRECT at N threads.

Reads every file in a list once, split into fixed-size chunks handed to a
thread pool (pread / preadv into page-aligned buffers). Files are evicted
with posix_fadvise(DONTNEED) before each run.

usage: diskbench.py --threads 1 16 64 --chunk-mb 16 FILE...
"""
import argparse
import mmap
import os
import time
from concurrent.futures import ThreadPoolExecutor

import pagecache


def run(files, threads, chunk, direct):
    for f in files:
        pagecache.evict(f)
    jobs = []
    total = 0
    for f in files:
        sz = os.path.getsize(f)
        total += sz
        for off in range(0, sz, chunk):
            jobs.append((f, off, min(chunk, sz - off)))
    flags = os.O_RDONLY | (os.O_DIRECT if direct else 0)
    fds = {f: os.open(f, flags) for f in files}
    bufs = {}

    def work(job):
        f, off, n = job
        import threading
        tid = threading.get_ident()
        b = bufs.get(tid)
        if b is None:
            b = mmap.mmap(-1, chunk)  # page aligned
            bufs[tid] = b
        if direct:
            # O_DIRECT needs aligned length; round up, short read at EOF is fine
            m = (n + 4095) & ~4095
            got = os.preadv(fds[f], [memoryview(b)[:m]], off)
        else:
            got = os.preadv(fds[f], [memoryview(b)[:n]], off)
        return min(got, n)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(threads) as ex:
        got = sum(ex.map(work, jobs))
    dt = time.perf_counter() - t0
    for fd in fds.values():
        os.close(fd)
    assert got == total, (got, total)
    return total / dt / 1e9, dt, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 16, 64])
    ap.add_argument("--chunk-mb", type=int, default=16)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    chunk = a.chunk_mb << 20
    print(f"files={len(a.files)} chunk={a.chunk_mb}MiB")
    for t in a.threads:
        for direct in (False, True):
            for r in range(a.reps):
                gbs, dt, tot = run(a.files, t, chunk, direct)
                print(f"threads={t:3d} mode={'odirect ' if direct else 'buffered'} rep={r} "
                      f"{tot/1e9:.1f}GB in {dt:.2f}s = {gbs:.2f} GB/s", flush=True)


if __name__ == "__main__":
    main()
