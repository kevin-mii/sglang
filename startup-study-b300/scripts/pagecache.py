#!/usr/bin/env python3
"""Evict files from the page cache and report residency.

drop_caches is read-only in this container, so eviction uses
posix_fadvise(POSIX_FADV_DONTNEED) on every file under the given paths
(after fsync). Residency is measured with mincore() on an mmap of each file.

usage: pagecache.py evict|resident PATH [PATH...]
"""
import ctypes
import mmap
import os
import sys

libc = ctypes.CDLL("libc.so.6", use_errno=True)
PAGE = os.sysconf("SC_PAGE_SIZE")


def iter_files(paths):
    for p in paths:
        p = os.path.realpath(p)
        if os.path.isfile(p):
            yield p
            continue
        for root, _, files in os.walk(p, followlinks=True):
            for f in files:
                fp = os.path.realpath(os.path.join(root, f))
                if os.path.isfile(fp):
                    yield fp


def evict(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def resident_bytes(path):
    size = os.path.getsize(path)
    if size == 0:
        return 0, 0
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    fd = os.open(path, os.O_RDONLY)
    try:
        base = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if base in (None, ctypes.c_void_p(-1).value):
            raise OSError(ctypes.get_errno(), "mmap")
        npages = (size + PAGE - 1) // PAGE
        vec = (ctypes.c_ubyte * npages)()
        rc = libc.mincore(base, size, vec)
        libc.munmap(base, size)
        if rc != 0:
            raise OSError(ctypes.get_errno(), "mincore")
        n = sum(b & 1 for b in bytes(vec))
    finally:
        os.close(fd)
    return min(n * PAGE, size), size


def main():
    cmd, paths = sys.argv[1], sys.argv[2:]
    files = list(iter_files(paths))
    if cmd == "evict":
        for f in files:
            evict(f)
    tot_r = tot = 0
    for f in files:
        r, s = resident_bytes(f)
        tot_r += r
        tot += s
    print(f"{cmd}: files={len(files)} size={tot/1e9:.2f}GB resident={tot_r/1e9:.2f}GB ({100*tot_r/max(tot,1):.1f}%)")


if __name__ == "__main__":
    main()
