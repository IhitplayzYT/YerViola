""" Host and network metrics """
import json
import math
import os
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from .accelerators import nvidia_inventory, visible_cuda_devices
from .compute_runner import cuda_estimate
from .domain import MonteCarlo

def _upper_quantile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(quantile * len(ordered)) - 1)]

def benchmark_storage(dir: Path, size_mib: int = 64) -> dict:
    """Measure write/read throughput"""
    dir = Path(dir)
    if dir.is_symlink() or not dir.is_dir(): raise ValueError("Storage benchmark path must be a dir")
    if not 1 <= size_mib <= 512: raise ValueError("Storage benchmark size must be in [1,512] MiB")
    tot_bytes = size_mib * 1024 * 1024
    if shutil.disk_usage(dir).free < tot_bytes * 2 + 64 * 1024 * 1024: raise ValueError("Storage benchmark requires twice its test size plus 64 MiB free")
    fd, fname = tempfile.mkstemp(prefix=".yerviola-storage-benchmark-", dir=dir)
    path = Path(fname)
    write_st = time.perf_counter()
    try:
        with os.fdopen(fd, "wb") as stream:
            rem = tot_bytes
            while rem:
                block = os.urandom(min(1024 * 1024, rem))
                stream.write(block)
                rem -= len(block)
            stream.flush()
            os.fsync(stream.fileno())
        write_seconds = time.perf_counter() - write_st
        read_bytes = 0
        read_st = time.perf_counter()
        with path.open("rb") as stream:
            while block := stream.read(1024 * 1024): read_bytes += len(block)
        read_seconds = time.perf_counter() - read_st
        if read_bytes != tot_bytes: raise ValueError("Storage benchmark read an incomplete test file")
        return {"directory": str(dir.resolve()), "bytes": tot_bytes,"write_seconds": write_seconds, "write_bytes_per_second": tot_bytes / max(write_seconds, 1e-9),"read_seconds": read_seconds, "read_bytes_per_second": read_bytes / max(read_seconds, 1e-9),"read_may_include_page_cache": True}
    finally:
        try: path.unlink(missing_ok=True)
        except OSError: pass

def benchmark_network(target: str, *, seconds: int = 10, parallel: int = 1,iperf3_bin: str | Path | None = None) -> dict:
    """Run a TCP benchmark using iperf3 server"""
    if (not target or len(target) > 255 or target.startswith("-") or any(character.isspace() or ord(character) < 32 for character in target)): raise ValueError("Network benchmark target must be hostname or IP")
    if not 1 <= seconds <= 30: raise ValueError("Network benchmark duration must be in [1,30] seconds")
    if not 1 <= parallel <= 4: raise ValueError("Network benchmark parallel streams must be in [1,4]")
    bin = str(iperf3_bin) if iperf3_bin else shutil.which("iperf3")
    if not bin: raise ValueError("iperf3 is required for network benchmarks")
    cmd = [bin, "--client", target, "--time", str(seconds), "--parallel", str(parallel), "--json"]
    environment = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LC_ALL": "C"}
    try: result = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace",timeout=seconds + 15, env=environment, check=False)
    except subprocess.TimeoutExpired as exc: raise ValueError("iperf3 benchmark timed out") from exc
    if result.returncode: raise ValueError(f"iperf3 failed ({result.returncode}): {result.stderr[-1000:].strip()}")
    if len(result.stdout) > 1_000_000: raise ValueError("iperf3 output exceeded 1 MB")
    try:
        payload = json.loads(result.stdout)
        summary = payload["end"].get("sum_received") or payload["end"]["sum_sent"]
        throughput = float(summary["bits_per_second"])
        transferred = int(summary["bytes"])
        elapsed = float(summary["seconds"])
    except (AttributeError, KeyError, TypeError, ValueError, json.JSONDecodeError, OverflowError) as exc: raise ValueError("iperf3 returned invalid JSON") from exc
    if (not math.isfinite(throughput) or throughput < 0 or transferred < 0 or not math.isfinite(elapsed) or elapsed <= 0): raise ValueError("iperf3 returned out of range data")
    return {"target": target, "protocol": "tcp", "seconds_requested": seconds, "parallel_streams": parallel,"transferred_bytes": transferred, "elapsed_seconds": elapsed,"bits_per_second": throughput, "bytes_per_second": throughput / 8}

def benchmark_cuda(*, samples: int = 1_000_000, repetitions: int = 3, batch_size: int = 65_536,vram_bytes: int = 2 * 1024**3, gpu_uuid: str | None = None) -> dict:
    """Measure CUDA Monte Carlo workload on single GPU"""
    if not 1 <= samples <= 20_000_000: raise ValueError("Benchmark samples must be in [1,20,000,000]")
    if not 2 <= repetitions <= 10: raise ValueError("Benchmark repetitions must be in [2,10]")
    if not 1 <= batch_size <= 1_048_576: raise ValueError("Benchmark batch size must be in [1,1,048,576]")
    if not 256 * 1024**2 <= vram_bytes <= 64 * 1024**3: raise ValueError("Benchmark VRAM budget must be in [256 MiB,64 GiB]")
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible_cuda_devices(nvidia_inventory(), mask)
    if gpu_uuid:
        matches = [device for device in devices if device.uuid.startswith(gpu_uuid)]
        if len(matches) != 1: raise ValueError("Select only 1 GPU UUID")
        device = matches[0]
    elif len(devices) == 1: device = devices[0]
    elif not devices: raise ValueError("No NVIDIA GPU is visible")
    else: raise ValueError("Multiple GPUs are visible, select 1 with --gpu-uuid")
    os.environ["CUDA_VISIBLE_DEVICES"] = device.uuid
    elapsed= []
    results= []
    try:
        with tempfile.TemporaryDirectory(prefix="yerviola-cuda-benchmark-") as dir:
            root = Path(dir)
            warmup = cuda_estimate(MonteCarlo(samples=min(samples, 10_000), seed=413, batch_size=min(batch_size, 10_000)),vram_bytes, root / "warmup.json")
            if "value" not in warmup: raise ValueError(warmup.get("error", "CUDA benchmark warmup failed"))
            for i in range(repetitions):
                ckpt = root / f"run-{i}.json"
                started = time.perf_counter()
                result = cuda_estimate(MonteCarlo(samples=samples, seed=413, batch_size=batch_size), vram_bytes, ckpt)
                elapsed.append(time.perf_counter() - started)
                if "value" not in result: raise ValueError(result.get("error", "CUDA benchmark failed"))
                results.append(float(result["value"]))
                ckpt.unlink(missing_ok=True)
    finally:
        if mask is None: os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else: os.environ["CUDA_VISIBLE_DEVICES"] = mask
    if any(value != results[0] for value in results): raise ValueError("CUDA benchmark runs produced diff results")
    return {"gpu_uuid": device.uuid, "gpu_model": device.model, "free_vram_bytes_at_start": device.free_bytes,"samples": samples,"repetitions": repetitions, "batch_size": batch_size, "vram_budget_bytes": vram_bytes,"estimate": results[0], "median_seconds": statistics.median(elapsed),"p95_seconds": _upper_quantile(elapsed, 0.95), "max_seconds": max(elapsed),"runs_seconds": elapsed}
