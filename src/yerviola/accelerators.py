""" Read NVIDIA Telemetry """
import csv
import math
import re
import shutil
import subprocess
from dataclasses import dataclass
from .supervisor import workload_environment

MIB = 1024**2
# mig is for a partitioned GPU we need ts for proper scheduling of tasks
NVML_COLUMNS = ("uuid", "name", "memory.total", "memory.free", "utilization.gpu","temperature.gpu", "power.draw", "mig.mode.current")
GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")

@dataclass(frozen=True)
class Accelerator:
    uuid: str
    model: str
    total_bytes: int
    free_bytes: int
    utilization_pct: int | None
    temperature_c: int | None
    power_w: float | None
    supports_exclusive: bool

def _measurement(value: str, numeric_type, maximum: float):
    try: number = numeric_type(value)
    except (ValueError, OverflowError): return None
    try: finite_number = math.isfinite(number)
    except OverflowError: finite_number = False
    return number if finite_number and 0 <= number <= maximum else None


def parse_nvidia_smi(output: str) -> list[Accelerator]:
    devices = {}
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if len(row) != len(NVML_COLUMNS): continue
        id, model, total, free, usage, temp, power, mig_mode = [value.strip() for value in row]
        # Assuming there are no more then 2^30 bytes GPU memoery
        total = _measurement(total, int, 2**30) 
        free = _measurement(free, int, 2**30)
        if not GPU_UUID.fullmatch(id) or not model or not total or free is None or free > total: continue
        id = f"GPU-{id[4:].lower()}"
        devices[id] = Accelerator(id, model[:128], total * MIB, free * MIB, _measurement(usage, int, 100),_measurement(temp, int, 150), _measurement(power, float, 100_000),mig_mode.lower() in {"disabled", "n/a", "[n/a]", "[not supported]", "not supported"},)
        # Assuming a max rigg of 32 GPUs per device
    return sorted(devices.values(), key=lambda device: device.uuid)[:32]

def nvidia_inventory() -> list[Accelerator]:
    binary = shutil.which("nvidia-smi")
    if not binary: return []
    try: result = subprocess.run([binary, f"--query-gpu={','.join(NVML_COLUMNS)}", "--format=csv,noheader,nounits"],capture_output=True, check=True, timeout=3,env=workload_environment({"LC_ALL": "C"}), text=True, errors="replace")
    except (OSError, subprocess.SubprocessError): return []
    return parse_nvidia_smi(result.stdout[:32_768])


def visible_cuda_devices(devices: list[Accelerator], mask: str | None) -> list[Accelerator]:
    eligible = [device for device in devices if device.supports_exclusive]
    if mask is None: return eligible
    allowed = set()
    for id in mask.split(","):
        if not id.startswith("GPU-"): return []
        matches = [device.uuid for device in devices if device.uuid.startswith(id)]
        if len(matches) != 1: return []
        allowed.add(matches[0])
    return [device for device in eligible if device.uuid in allowed]
