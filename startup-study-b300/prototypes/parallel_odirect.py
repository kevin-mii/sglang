"""PROTOTYPE (startup study): sgl-project/sglang#55966's parallel O_DIRECT reader as a
diffusion WeightReader for device-bound (--direct-gpu-weight-loading) loads.
Enable with SGLANG_DIFFUSION_PARALLEL_ODIRECT_READER=1. Single process, no load group.

Original docstring: Rank-sharded safetensors loading with parallel O_DIRECT reads (--load-format parallel_safetensors).

Every rank of the load group reads a 1/N slab of each checkpoint file with a pool of
threads issuing os.preadv into pinned buffers, copies each chunk to its GPU as soon as it
lands, then the slabs are all-gathered in place over the device fabric (xGMI / NVLink),
so the node reads the checkpoint from disk once. Tensors are yielded as views into the
staged file on the GPU.
"""

import ctypes
import functools
import json
import logging
import mmap
import os
import queue
import struct
import threading
import time
from collections.abc import Callable, Generator
from typing import Literal

import torch
import torch.distributed as dist


from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

DirectIoMode = Literal["auto", "always", "never"]

DEFAULT_NUM_THREADS = 16
READ_CHUNK_BYTES = 64 << 20
DIRECT_IO_ALIGN = 4096
# A file this resident by mincore is read through the page cache.
HOT_RESIDENT_FRACTION = 0.9
MINCORE_SAMPLES = 64
PROBE_READ_COUNT = 4
PROBE_READ_BYTES = 16 << 20
# Buffered reads of a cold file cap near 3-6 GB/s; a cached file reads far faster.
PROBE_HOT_BYTES_PER_S = 5e9
# Left free for the weight loaders' own temporaries while the staging buffers live.
STAGING_HEADROOM_BYTES = 4 << 30

SAFETENSORS_DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "F8_E8M0": torch.float8_e8m0fnu,
}


def round_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


def plan_rank_reads(
    file_size: int, world_size: int, rank: int, num_threads: int
) -> tuple[int, list[tuple[int, int]]]:
    """Return the slab size and this rank's (offset, length) reads of a file.

    Slabs and reads start on DIRECT_IO_ALIGN boundaries; the slabs of all ranks
    tile [0, file_size) without gaps or overlap, and slab * world_size >= file_size.
    """
    slab_bytes = round_up(-(-file_size // world_size), DIRECT_IO_ALIGN)
    slab_start = rank * slab_bytes
    slab_end = min(file_size, slab_start + slab_bytes)
    if slab_end <= slab_start:
        return slab_bytes, []
    piece_bytes = max(
        round_up(-(-(slab_end - slab_start) // num_threads), DIRECT_IO_ALIGN),
        READ_CHUNK_BYTES,
    )
    reads = [
        (offset, min(piece_bytes, slab_end - offset))
        for offset in range(slab_start, slab_end, piece_bytes)
    ]
    return slab_bytes, reads


@functools.cache
def _libc() -> ctypes.CDLL:
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_long,
    ]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    return libc


def _resident_fraction(path: str, file_size: int) -> float:
    """Fraction of sampled pages of the file that mincore reports cached."""
    libc = _libc()
    fd = os.open(path, os.O_RDONLY)
    try:
        address = libc.mmap(None, file_size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
    finally:
        os.close(fd)
    if address == ctypes.c_void_p(-1).value:
        return 0.0
    try:
        span_pages = 64
        span_bytes = span_pages * mmap.PAGESIZE
        residency = (ctypes.c_ubyte * span_pages)()
        resident_pages = sampled_pages = 0
        step = max(file_size // MINCORE_SAMPLES, span_bytes)
        for offset in range(0, max(file_size - span_bytes, 1), step):
            offset -= offset % mmap.PAGESIZE
            if libc.mincore(ctypes.c_void_p(address + offset), span_bytes, residency):
                return 0.0
            resident_pages += sum(page & 1 for page in residency)
            sampled_pages += span_pages
        return resident_pages / max(sampled_pages, 1)
    finally:
        libc.munmap(address, file_size)


def page_cache_is_hot(path: str, slab_begin: int, slab_end: int) -> bool:
    """Whether buffered reads of this rank's slab will beat O_DIRECT.

    mincore can report nothing resident under some cgroup setups while the file is
    cached, so a miss is confirmed with a few timed buffered reads of the slab. They
    stay inside the slab because a peer's probe would otherwise cache them first.
    """
    file_size = os.path.getsize(path)
    slab_end = min(slab_end, file_size)
    if slab_end - slab_begin < PROBE_READ_COUNT * PROBE_READ_BYTES:
        return True
    if _resident_fraction(path, file_size) >= HOT_RESIDENT_FRACTION:
        return True
    stride = (slab_end - slab_begin) // PROBE_READ_COUNT
    fd = os.open(path, os.O_RDONLY)
    try:
        start = time.perf_counter()
        for index in range(PROBE_READ_COUNT):
            os.pread(fd, PROBE_READ_BYTES, slab_begin + index * stride)
        elapsed = time.perf_counter() - start
    finally:
        os.close(fd)
    return PROBE_READ_COUNT * PROBE_READ_BYTES / elapsed >= PROBE_HOT_BYTES_PER_S


def open_for_read(path: str, use_direct_io: bool) -> tuple[int, bool]:
    """Open the file, with O_DIRECT when asked and supported (tmpfs rejects it)."""
    if use_direct_io:
        try:
            return os.open(path, os.O_RDONLY | os.O_DIRECT), True
        except OSError:
            logger.info("O_DIRECT unsupported for %s; using buffered reads", path)
    return os.open(path, os.O_RDONLY), False


class ShardReader:
    """Thread pool reading byte ranges of a file into a GPU buffer via pinned staging.

    Each thread owns one pinned chunk and one stream: it waits for its previous
    H2D copy, reads the next chunk, and enqueues the copy, so reads and H2D overlap.
    """

    def __init__(self, device: torch.device, num_threads: int):
        self.device = device
        self.pending_reads: queue.SimpleQueue = queue.SimpleQueue()
        self.errors: list[BaseException] = []
        self.threads = [
            threading.Thread(target=self.read_loop, daemon=True)
            for _ in range(num_threads)
        ]
        for thread in self.threads:
            thread.start()

    def read_loop(self) -> None:
        torch.cuda.set_device(self.device)
        stream = torch.cuda.Stream(device=self.device)
        copy_done = torch.cuda.Event()
        copy_done.record(stream)
        padded = torch.empty(
            READ_CHUNK_BYTES + DIRECT_IO_ALIGN, dtype=torch.uint8, pin_memory=True
        )
        # O_DIRECT needs an aligned destination address.
        align_offset = -padded.data_ptr() % DIRECT_IO_ALIGN
        staging = padded[align_offset : align_offset + READ_CHUNK_BYTES]
        staging_view = memoryview(staging.numpy())
        while (request := self.pending_reads.get()) is not None:
            fd, is_direct, offset, length, destination, buffer_free, on_done = request
            try:
                stream.wait_event(buffer_free)
                position = 0
                while position < length:
                    chunk_bytes = min(READ_CHUNK_BYTES, length - position)
                    request_bytes = (
                        round_up(chunk_bytes, DIRECT_IO_ALIGN)
                        if is_direct
                        else chunk_bytes
                    )
                    copy_done.synchronize()
                    # an aligned O_DIRECT read running past EOF returns the bytes up to it
                    read_bytes = os.preadv(
                        fd, [staging_view[:request_bytes]], offset + position
                    )
                    if read_bytes < chunk_bytes:
                        raise OSError(
                            f"short read at byte {offset + position}: "
                            f"{read_bytes} < {chunk_bytes}"
                        )
                    with torch.cuda.stream(stream):
                        destination[position : position + chunk_bytes].copy_(
                            staging[:chunk_bytes], non_blocking=True
                        )
                    copy_done.record(stream)
                    position += chunk_bytes
                copy_done.synchronize()
            except BaseException as error:  # re-raised by the consumer
                self.errors.append(error)
            finally:
                # Drop the view now: a live view would read as a retained buffer.
                del destination, request
                on_done()

    def submit(
        self,
        fd: int,
        is_direct: bool,
        offset: int,
        length: int,
        destination: torch.Tensor,
        buffer_free: torch.cuda.Event,
        on_done: Callable[[], None],
    ) -> None:
        self.pending_reads.put(
            (fd, is_direct, offset, length, destination, buffer_free, on_done)
        )

    def close(self) -> None:
        for _ in self.threads:
            self.pending_reads.put(None)
        for thread in self.threads:
            thread.join()


class PendingFile:
    """A file being read into a staging buffer; wait() blocks until all reads land."""

    def __init__(self, path: str, buffer_index: int, slab_bytes: int, fd: int):
        self.path = path
        self.buffer_index = buffer_index
        self.slab_bytes = slab_bytes
        self.fd = fd
        self.remaining = 0
        self.condition = threading.Condition()

    def add_read(self) -> None:
        with self.condition:
            self.remaining += 1

    def finish_read(self) -> None:
        with self.condition:
            self.remaining -= 1
            self.condition.notify_all()

    def wait(self) -> None:
        with self.condition:
            while self.remaining:
                self.condition.wait()
        os.close(self.fd)


def storage_use_count(tensor: torch.Tensor) -> int:
    return torch._C._storage_Use_Count(tensor.untyped_storage()._cdata)


def agree_on_buffer_count(
    buffer_bytes: int, device: torch.device, group: dist.ProcessGroup | None
) -> int:
    """How many whole-file staging buffers every rank of the group can afford."""
    free_bytes = torch.cuda.mem_get_info(device)[0] - STAGING_HEADROOM_BYTES
    buffer_count = min(2, max(0, free_bytes // max(buffer_bytes, 1)))
    if group is not None:
        agreed = torch.tensor([buffer_count], device=device)
        dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=group)
        buffer_count = int(agreed.item())
    return buffer_count


def agree_on_read_success(
    error: BaseException | None,
    path: str,
    device: torch.device,
    group: dist.ProcessGroup | None,
) -> None:
    """Raise on every rank of the group if any rank failed to read its slab.

    A rank that raised alone would leave its peers waiting for it in the all-gather.
    """
    if group is not None:
        world_size = dist.get_world_size(group)
        # the lowest failing rank, or world_size when every rank read its slab
        failed_rank = torch.tensor(
            [world_size if error is None else dist.get_rank(group)], device=device
        )
        dist.all_reduce(failed_rank, op=dist.ReduceOp.MIN, group=group)
        if error is None and failed_rank.item() < world_size:
            raise RuntimeError(
                f"parallel_safetensors: rank {failed_rank.item()} failed to read "
                f"its slab while loading {path}; that rank raises the error"
            )
    if error is not None:
        raise error


def read_safetensors_header(path: str) -> tuple[int, dict[str, dict]]:
    with open(path, "rb") as file:
        (header_bytes,) = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(header_bytes))
    header.pop("__metadata__", None)
    return 8 + header_bytes, header


def _staged_weights(
    hf_weights_files: list[str],
    group: dist.ProcessGroup | None,
    num_threads: int,
    direct_io: DirectIoMode,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    device = torch.device("cuda", torch.cuda.current_device())
    world_size = dist.get_world_size(group) if group is not None else 1
    rank = dist.get_rank(group) if group is not None else 0
    largest_file = max(os.path.getsize(path) for path in hf_weights_files)
    buffer_bytes = plan_rank_reads(largest_file, world_size, 0, num_threads)[0]
    buffer_bytes *= world_size
    buffer_count = agree_on_buffer_count(buffer_bytes, device, group)
    if buffer_count == 0:
        logger.warning(
            "parallel_safetensors needs %.1f GB of free GPU memory to stage the "
            "largest checkpoint file; using the default safetensors loader",
            (buffer_bytes + STAGING_HEADROOM_BYTES) / 1e9,
        )
        raise _NoRoom()

    buffers = [
        torch.empty(buffer_bytes, dtype=torch.uint8, device=device)
        for _ in range(buffer_count)
    ]
    unreferenced_use_count = storage_use_count(buffers[0])
    buffer_free = [torch.cuda.Event() for _ in buffers]
    for event in buffer_free:
        event.record()
    reader = ShardReader(device, num_threads)
    start = time.perf_counter()
    direct_files = replaced_buffers = 0

    def start_file(file_index: int) -> PendingFile | None:
        try:
            return submit_file_reads(file_index)
        except Exception as error:  # raised once the load group has agreed on it
            reader.errors.append(error)
            return None

    def submit_file_reads(file_index: int) -> PendingFile:
        nonlocal direct_files, replaced_buffers
        path = hf_weights_files[file_index]
        buffer_index = file_index % buffer_count
        if storage_use_count(buffers[buffer_index]) != unreferenced_use_count:
            # a weight loader kept a view of this buffer, so leave the buffer to it
            buffers[buffer_index] = torch.empty_like(buffers[buffer_index])
            buffer_free[buffer_index].record()
            replaced_buffers += 1
        file_size = os.path.getsize(path)
        slab_bytes, reads = plan_rank_reads(file_size, world_size, rank, num_threads)
        if direct_io == "auto":
            use_direct_io = not page_cache_is_hot(
                path, rank * slab_bytes, (rank + 1) * slab_bytes
            )
        else:
            use_direct_io = direct_io == "always"
        fd, is_direct = open_for_read(path, use_direct_io)
        direct_files += is_direct
        pending = PendingFile(path, buffer_index, slab_bytes, fd)
        buffer = buffers[buffer_index]
        for offset, length in reads:
            pending.add_read()
            reader.submit(
                fd,
                is_direct,
                offset,
                length,
                buffer[offset : offset + length],
                buffer_free[buffer_index],
                pending.finish_read,
            )
        return pending

    try:
        upcoming = start_file(0)
        for file_index in range(len(hf_weights_files)):
            current = upcoming
            if current is not None:
                current.wait()
            agree_on_read_success(
                reader.errors[0] if reader.errors else None,
                hf_weights_files[file_index],
                device,
                group,
            )
            buffer = buffers[current.buffer_index]
            if group is not None:
                gathered = buffer[: current.slab_bytes * world_size]
                rank_slab = gathered[
                    rank * current.slab_bytes : (rank + 1) * current.slab_bytes
                ]
                dist.all_gather_into_tensor(gathered, rank_slab, group=group)
                del gathered, rank_slab
            has_next = file_index + 1 < len(hf_weights_files)
            data_start, header = read_safetensors_header(current.path)
            last_index = len(header) - 1
            for tensor_index, (name, entry) in enumerate(header.items()):
                begin, end = entry["data_offsets"]
                dtype = SAFETENSORS_DTYPES[entry["dtype"]]
                raw = buffer[data_start + begin : data_start + end]
                # the loader holds the last tensor until it asks for the next one, by
                # which time a single buffer is being refilled
                if (data_start + begin) % dtype.itemsize or (
                    buffer_count == 1 and tensor_index == last_index
                ):
                    raw = raw.clone()
                weight = raw.view(dtype).view(entry["shape"])
                del raw
                yield name, weight
                del weight
                # by now the loader has dropped the previous file's last tensor
                if buffer_count > 1 and tensor_index == 0 and has_next:
                    upcoming = start_file(file_index + 1)
            buffer_free[current.buffer_index].record()
            del buffer
            if has_next and (buffer_count == 1 or not header):
                upcoming = start_file(file_index + 1)
    finally:
        reader.close()
        torch.cuda.current_stream().synchronize()
    elapsed = time.perf_counter() - start
    total_bytes = sum(os.path.getsize(path) for path in hf_weights_files)
    logger.info(
        "parallel_safetensors: %.1f GB in %.1fs (%.1f GB/s per node), %d/%d files "
        "with O_DIRECT, %d staging buffers, %d replaced for retained views",
        total_bytes / 1e9,
        elapsed,
        total_bytes / 1e9 / elapsed,
        direct_files,
        len(hf_weights_files),
        buffer_count,
        replaced_buffers,
    )


class _NoRoom(Exception):
    pass


class ParallelODirectReader:
    name = "parallel_odirect"
    supports_key_filter = True
    retains_file_mapping = False

    @classmethod
    def is_available(cls) -> bool:
        return torch.cuda.is_available()

    def iter_weights(self, files, *, device, to_cpu, key_filter=None,
                     clone_tensors=True, show_progress=True):
        num_threads = int(os.environ.get("SGLANG_DIFFUSION_PARALLEL_ODIRECT_THREADS", DEFAULT_NUM_THREADS))
        direct_io = os.environ.get("SGLANG_DIFFUSION_PARALLEL_ODIRECT_MODE", "auto")
        try:
            for name, tensor in _staged_weights(sorted(files), None, num_threads, direct_io):
                if key_filter is not None and not key_filter(name):
                    continue
                yield name, tensor
        except _NoRoom:
            from sglang.multimodal_gen.runtime.loader.weight_readers.safetensors_mmap import SafetensorsMmapReader
            yield from SafetensorsMmapReader().iter_weights(
                files, device=device, to_cpu=to_cpu, key_filter=key_filter,
                clone_tensors=clone_tensors, show_progress=show_progress)
