""" CPU/CUDA workload launcher """
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from .accelerators import Accelerator, nvidia_inventory, visible_cuda_devices
from .domain import Assignment, GpuSnapshot, Report
from .supervisor import run_json_child

def _command(python: str) -> list[str]: return [python, "-m", "yerviola.compute_runner"]

@dataclass(frozen=True)
class CudaRuntime:
    python: str
    vram_cap: int
    reserve_bytes: int
    ready_devices: frozenset[str]
    runtime: str = "cupy"

    @classmethod
    def probe(cls, python: str, *, vram_cap: int, reserve_bytes: int) -> "CudaRuntime":
        if vram_cap <= 0 or reserve_bytes < 0: raise ValueError("CUDA capacity and reserve > 0")
        ready = set()
        for device in cls.visible_devices():
            try: res = run_json_child(_command(python), {"mode": "probe"}, timeout=30,environment={"CUDA_VISIBLE_DEVICES": device.uuid})
            except (OSError, ValueError, subprocess.SubprocessError): continue
            if isinstance(res, dict) and res.get("ready") is True: ready.add(device.uuid)
        return cls(python, vram_cap, reserve_bytes, frozenset(ready))

    @classmethod
    def probe_torch(cls, python: str, *, vram_cap: int, reserve_bytes: int) -> "CudaRuntime":
        if vram_cap <= 0 or reserve_bytes < 0: raise ValueError("CUDA capacity and reserve > 0")
        devices = cls.visible_devices()
        ready = set()
        if devices:
            try: res = run_json_child(_command(python), {"mode": "torch-probe"}, timeout=60,environment={"CUDA_VISIBLE_DEVICES": ",".join(device.uuid for device in devices)})
            except (OSError, ValueError, subprocess.SubprocessError): res = {}
            indexes = res.get("ready_devices") if isinstance(res, dict) else None
            if isinstance(indexes, list):
                ready_indexes = {index for index in indexes if type(index) is int and 0 <= index < len(devices)}
                ready.update(device.uuid for index, device in enumerate(devices) if index in ready_indexes)
        return cls(python, vram_cap, reserve_bytes, frozenset(ready), runtime="torch")

    @staticmethod
    def visible_devices() -> list[Accelerator]: return visible_cuda_devices(nvidia_inventory(), os.environ.get("CUDA_VISIBLE_DEVICES"))

    def snapshots(self) -> list[GpuSnapshot]:
        snapshots = []
        for gpu in self.visible_devices():
            if gpu.uuid not in self.ready_devices: continue
            fields = asdict(gpu)
            fields.pop("supports_exclusive")
            alloc = min(self.vram_cap, max(0, gpu.free_bytes - self.reserve_bytes))
            snapshots.append(GpuSnapshot(**fields, allocatable_bytes=alloc, runtimes=[self.runtime]))
        return snapshots

def run_numeric(assignment: Assignment, cuda: CudaRuntime | None, state_dir: Path | None,should_cancel: Callable[[], bool] | None, *, worker_lock: int | None = None,log_sink: Callable[[bytes], None] | None = None) -> Report:
    spec = assignment.task
    resources = spec.resources
    engine = assignment.engine or "native"
    if engine == "native" and resources.gpu_vram_bytes and spec.cpu_fallback is not None: resources = spec.cpu_fallback
    request = {"mode": engine, "parameters": spec.parameters, **resources.model_dump()}
    python = sys.executable
    env = {"CUDA_VISIBLE_DEVICES": "", "OPENBLAS_NUM_THREADS": "1"}
    if engine == "cuda":
        if cuda is None or state_dir is None: return Report(fence=assignment.fence, error="CUDA worker runtime is disabled", failure_kind="gpu_unavailable")
        snapshot = next((gpu for gpu in cuda.snapshots() if gpu.uuid == assignment.gpu_uuid), None)
        if snapshot is None or snapshot.allocatable_bytes < resources.gpu_vram_bytes: return Report(fence=assignment.fence, error="CUDA device is not ready",failure_kind="gpu_unavailable")
        ckpt = state_dir / "cuda-checkpoints"
        ckpt.mkdir(mode=0o700, parents=True, exist_ok=True)
        request["checkpoint"] = str(ckpt / f"{assignment.attempt_id}.json")
        python = cuda.python
        env["CUDA_VISIBLE_DEVICES"] = snapshot.uuid
    res = run_json_child(_command(python), request, timeout=spec.timeout_seconds, should_cancel=should_cancel,environment=env, worker_lock=worker_lock, log_sink=log_sink, measure_peak_ram=True)
    return Report.model_validate({"fence": assignment.fence, **res})