"""Advertise ready model fingerprints and supervise embedding assignments."""

import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .compute_driver import CudaRuntime
from .domain import Assignment, Report
from .storage import dataset_uri
from .supervisor import run_json_child


@dataclass(frozen=True)
class EmbeddingRuntime:
    python: str
    model_dir: Path
    revision: str
    staging_root: str
    cuda: CudaRuntime

    @classmethod
    def probe(cls, *, python: str, model_dir: Path, vram_cap: int, reserve_bytes: int,enable_cuda: bool) -> "EmbeddingRuntime":
        root = os.environ.get("YERVIOLA_STAGING_ROOT")
        if not root:raise ValueError("Configure the staging root before embedding execution")
        cmd = [python, "-m", "yerviola.embedding_job"]
        path = str(model_dir.resolve())
        res = run_json_child(cmd, {"probe": True, "model_dir": path, "device": "cpu"}, timeout=60,environment={"CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"})
        if not isinstance(res, dict): raise ValueError("Embedding model probe returned an invalid response")
        revision = res.get("model_revision")
        if not isinstance(revision, str): raise ValueError(f"Embedding model task failed: {res.get('error', 'no fingerprint')}")
        if len(revision) != 64 or any(character not in "0123456789abcdef" for character in revision): raise ValueError("Embedding model probe returned an invalid revision")
        ready = set()
        if enable_cuda:
            for device in CudaRuntime.visible_devices():
                try: result = run_json_child(cmd, {"probe": True, "model_dir": path, "device": "cuda","vram_budget": min(vram_cap, max(0, device.free_bytes - reserve_bytes))},timeout=60, environment={"CUDA_VISIBLE_DEVICES": device.uuid, "HF_HUB_OFFLINE": "1"})
                except (OSError, ValueError, subprocess.SubprocessError): continue
                if isinstance(result, dict) and result.get("model_revision") == revision: ready.add(device.uuid)
        return cls(python, model_dir.resolve(), revision, dataset_uri(root),CudaRuntime(python, vram_cap, reserve_bytes, frozenset(ready), runtime="torch"))

    def execute(self, assignment: Assignment, workspace: Path, should_cancel: Callable[[], bool] | None,worker_lock: int | None, cache_bytes: int = 0,log_sink: Callable[[bytes], None] | None = None) -> Report:
        task = assignment.task
        if self.revision != task.parameters["model_revision"]: return Report(fence=assignment.fence, error="Embedding model is unavailable", failure_kind="permanent")
        dev = "cuda" if assignment.engine == "cuda" else "cpu"
        resources = task.resources
        visible = ""
        if dev == "cuda":
            live = next((item for item in self.cuda.snapshots() if item.uuid == assignment.gpu_uuid), None)
            if live is None or live.allocatable_bytes < resources.gpu_vram_bytes: return Report(fence=assignment.fence, error="GPU is not ready",failure_kind="gpu_unavailable")
            visible = live.uuid
        elif resources.gpu_vram_bytes and task.cpu_fallback is not None: resources = task.cpu_fallback
        res = run_json_child([self.python, "-m", "yerviola.embedding_job"],{**task.parameters, "job_id": str(assignment.job_id), "attempt_id": str(assignment.attempt_id),"model_dir": str(self.model_dir), "workspace": str(workspace), "device": dev,"vram_budget": resources.gpu_vram_bytes, "disk_bytes": resources.disk_bytes,"cpu_cores": resources.cpu_cores, "input_manifest": assignment.input_manifest,"staging_root": self.staging_root, "cache_bytes": cache_bytes},timeout=task.timeout_seconds, should_cancel=should_cancel, worker_lock=worker_lock,log_sink=log_sink,measure_peak_ram=True,environment={"CUDA_VISIBLE_DEVICES": visible, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
        return Report.model_validate({"fence": assignment.fence, **res})