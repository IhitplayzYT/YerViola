"""Monte Carlo workload shared by CPU and CUDA workers """

from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from typing import Any

MASK = 2**32 - 1
RADIUS_SQUARED = 2**48
MIX_MULTIPLIERS = (0x7FEB352D, 0x846CA68B)

def _mix(value):
    value = ((value ^ (value >> 16)) * MIX_MULTIPLIERS[0]) & MASK
    value = ((value ^ (value >> 15)) * MIX_MULTIPLIERS[1]) & MASK
    return value ^ (value >> 16)


def python_hits(start: int, count: int, seed: int) -> int:
    hits = 0
    for index in range(start, start + count):
        x,y = _mix((2 * index + seed) & MASK) >> 8,_mix((2 * index + seed + 1) & MASK) >> 8
        hits += (x * x + y * y <= RADIUS_SQUARED)
    return hits

# Vectorised based on the parallel backend 'xp' provided
def array_hits(xp: Any, start: int, count: int, seed: int) -> int:
    idxs = xp.arange(start, start + count, dtype=xp.uint64)
    x,y = _mix((2 * idxs + seed) & MASK) >> 8,_mix((2 * idxs + seed + 1) & MASK) >> 8
    return int(xp.count_nonzero(x * x + y * y <= RADIUS_SQUARED))

# Batch processing
def batches(samples: int, batch_size: int) -> Iterator[tuple[int, int]]:
    for start in range(0, samples, batch_size): yield start, min(batch_size, samples - start)

def _process_hits(args: tuple[int, int, int]) -> int: return python_hits(*args)

def cpu_estimate(samples: int, seed: int, batch_size: int, backend: str, cpus: int = 1) -> float:
    if backend == "multiprocess" and cpus > 1:
        parts = batches(samples, max(batch_size, (samples + cpus * 4 - 1) // (cpus * 4)))
        with ProcessPoolExecutor(max_workers=min(cpus, samples)) as workers: hits = sum(workers.map(_process_hits, ((start, count, seed) for start, count in parts)))
        return 4.0 * hits / samples
    numpy = None
    if backend in {"numpy", "auto"}:
        try: import numpy
        except ImportError:
            if backend == "numpy": raise
    hits = python_hits(0, samples, seed) if numpy is None else sum(array_hits(numpy, start, count, seed) for start, count in batches(samples, batch_size))
    return 4.0 * hits / samples

# A batching engine that adapts batch_size based on workload
def run_adaptive_batches(samples: int, batch_size: int, evaluate: Callable[[int, int], int], *,memory_error: type[Exception] | tuple[type[Exception], ...], recover: Callable[[], None],completed: int = 0, hits: int = 0,checkpoint: Callable[[int, int], None] | None = None) -> int:
    while completed < samples:
        take = min(batch_size, samples - completed)
        try: batch_hits = evaluate(completed, take)
        except memory_error:
            if take == 1: raise
        else:
            completed += take
            hits += batch_hits
            if checkpoint is not None: checkpoint(completed, hits)
            continue
        recover()
        batch_size = max(1, take // 2)
    return hits