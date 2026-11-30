#!/usr/bin/env python3
"""Measure synchronous direct file I/O for separate K and V regions."""
import argparse
import csv
import mmap
import os
import random
import statistics
import tempfile
import time
from pathlib import Path

TOKEN_BYTES = 4096  # One of K or V, Qwen3-0.6B F32, one layer.
REGION_BYTES = 128 * 1024**2
SIZES = (4, 8, 16, 32, 64, 128, 256, 512)


def measure(fd, buffer, tokens, pattern, operation, repeat):
    size = tokens * TOKEN_BYTES
    offsets = list(range(0, REGION_BYTES, size))
    if pattern == 'random':
        random.Random(20261120 + repeat).shuffle(offsets)
    transfer = os.preadv if operation == 'read' else os.pwritev
    request = [buffer[:size]]
    latencies = []
    start = time.perf_counter_ns()
    for offset in offsets:
        before = time.perf_counter_ns()
        for base in (0, REGION_BYTES):  # One K syscall and one V syscall.
            if transfer(fd, request, base + offset) != size:
                raise OSError('short KV I/O')
        latencies.append((time.perf_counter_ns() - before) / 1000)
    elapsed = (time.perf_counter_ns() - start) / 1e9
    p95 = sorted(latencies)[(95 * len(latencies) + 99) // 100 - 1]
    return dict(operation=operation, pattern=pattern, tokens=tokens, repeat=repeat,
                kib_per_syscall=size // 1024, requests=len(offsets),
                mib_s=round(2 * REGION_BYTES / 1024**2 / elapsed, 2),
                p50_us=round(statistics.median(latencies), 2), p95_us=round(p95, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.csv.resolve().parent) as directory:
        path = Path(directory) / 'kv.bin'
        # Physically write data before measuring. Avoid sparse files and zero patterns.
        with path.open('wb') as file:
            for _ in range(256):
                file.write(os.urandom(1024**2))
            file.flush()
            os.fsync(file.fileno())
        fd = os.open(path, os.O_RDWR | os.O_DIRECT)
        try:
            with mmap.mmap(-1, max(SIZES) * TOKEN_BYTES) as memory:
                memory[:] = os.urandom(len(memory))
                with memoryview(memory) as buffer, args.csv.open('x', newline='') as output:
                    writer = None
                    for repeat in range(3):
                        for operation in ('read', 'write'):
                            for pattern in ('sequential', 'random'):
                                for tokens in (SIZES if repeat != 1 else reversed(SIZES)):
                                    row = measure(fd, buffer, tokens, pattern, operation, repeat)
                                    if writer is None:
                                        writer = csv.DictWriter(output, fieldnames=row)
                                        writer.writeheader()
                                    writer.writerow(row)
                                    output.flush()
                                print(repeat, operation, pattern, flush=True)
                    os.fsync(fd)
        finally:
            os.close(fd)


if __name__ == '__main__':
    main()
