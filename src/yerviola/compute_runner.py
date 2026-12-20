"""Isolated numeric workload process for CPU backends and a single CUDA device."""

import hashlib
import json
import sys
from pathlib import Path

from .accelerators import MIB
from .device import write_card
from .domain import MonteCarlo
from .numerics import array_hits, cpu_estimate, run_adaptive_batches

CUDA_OVERHEAD = 128 * MIB

def checkpoint_digest(values: dict) -> str:
    bytes = json.dumps(values, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(bytes).hexdigest()

class Checkpoint:
    def __init__(self, path: Path, params: MonteCarlo):
        self.path = path
        self.identity = {"version": 1, "samples": params.samples, "seed": params.seed}
        self.completed = self.hits = 0
        if path.exists():
            with path.open(encoding="utf-8") as f: state = json.loads(f.read(4097))
            receipt = state.pop("sha256", None)
            completed, hits = state.pop("completed", None), state.pop("hits", None)
            if (state != self.identity or type(completed) is not int or type(hits) is not int or not 0 <= hits <= completed <= params.samples or receipt != checkpoint_digest({**state, "completed": completed, "hits": hits})): raise ValueError("Invalid workload checkpoint")
            self.completed, self.hits = completed, hits

    def save(self, completed: int, hits: int) -> None:
        if completed != self.identity["samples"] and completed - self.completed < 65_536: return
        state = {**self.identity, "completed": completed, "hits": hits}
        write_card(self.path, {**state, "sha256": checkpoint_digest(state)})
        self.completed, self.hits = completed, hits

def cuda_probe() -> dict:
    try:
        import cupy
        return {"ready":  cupy.cuda.runtime.getDeviceCount() == 1 and array_hits(cupy, 0, 32, 0) >= 0}
    except (ImportError, OSError, RuntimeError, ValueError): return {"ready": False}

def cuda_estimate(params: MonteCarlo, vram_bytes: int, checkpoint_path: Path) -> dict:
    try: import cupy
    except (ImportError, OSError): return {"error": "CuPy or the CUDA runtime is unavailable", "failure_kind": "gpu_unavailable"}
    try:
        if cupy.cuda.runtime.getDeviceCount() != 1: return {"error": "Multiple CUDA GPUs unable to bind", "failure_kind": "gpu_unavailable"}
        free_bytes, _ = cupy.cuda.runtime.memGetInfo()
    except cupy.cuda.runtime.CUDARuntimeError: return {"error": "GPU didnt respond to CuPy", "failure_kind": "gpu_unavailable"}
    budget = min(vram_bytes, free_bytes) - CUDA_OVERHEAD
    if budget <= 0: return {"error": "GPU has insufficient memory after CUDA context reserve", "failure_kind": "gpu_oom"}
    pool = cupy.get_default_memory_pool()
    pool.set_limit(size=budget)
    ckpt = Checkpoint(checkpoint_path, params)

    def count(start: int, amount: int) -> int:
        try: return array_hits(cupy, start, amount, params.seed)
        except cupy.cuda.runtime.CUDARuntimeError as exc:
            if exc.status == 2: raise MemoryError from exc # cudaErrorMemoryAllocation                
            raise
    try: hits = run_adaptive_batches(params.samples, params.batch_size, count,memory_error=(cupy.cuda.memory.OutOfMemoryError, MemoryError),recover=pool.free_all_blocks, completed=ckpt.completed,hits=ckpt.hits, checkpoint=ckpt.save)
    except (cupy.cuda.memory.OutOfMemoryError, MemoryError): return {"error": "GPU OOM after reducing to 1 sample", "failure_kind": "gpu_oom"}
    except cupy.cuda.runtime.CUDARuntimeError: return {"error": "CUDA failed to complete workload", "failure_kind": "gpu_unavailable"}
    return {"value": 4.0 * hits / params.samples}

def run(request: dict) -> dict:
    if request["mode"] == "probe": return cuda_probe()
    params = MonteCarlo.model_validate(request["parameters"])
    if request["mode"] == "cuda": return cuda_estimate(params, request["gpu_vram_bytes"], Path(request["checkpoint"]))
    batch_size = min(params.batch_size, max(1, request["ram_bytes"] // 128))
    try: return {"value": cpu_estimate(params.samples, params.seed, batch_size, params.cpu_backend, request["cpu_cores"])}
    except (ImportError, OSError): return {"error": "Requested CPU execution backend is unavailable", "failure_kind": "permanent"}

if __name__ == "__main__": print(json.dumps(run(json.load(sys.stdin)), allow_nan=False))
