""" Spark partition estimates and helpers """
import math
from collections.abc import Mapping

DEFAULT_SHUFFLE_PARTITIONS = 32
DEFAULT_TARGET_PARTITION_BYTES = 64*1024*1024 # 64 Mb
MAX_SHUFFLE_PARTITIONS = 2_000
DEFAULT_BROADCAST_LIMIT_BYTES = 10*1024*1024 # 10 Mb
MAX_MANIFEST_FILES = 10_000
MAX_INT64 = 2**63 - 1

# A estgimate heuristic for temp files size accomodation
def estimate_shuffle_bytes(input_bytes: int, expansion: float = 2.0) -> int:
    _validate_expansion(expansion)
    if type(input_bytes) is not int or not 0 <= input_bytes <= MAX_INT64: raise ValueError("input_bytes must be > 0")
    estimate = math.ceil(input_bytes * float(expansion))
    if estimate > MAX_INT64: raise ValueError("shuffle size estimate exceed the 64 bit limit")
    return estimate

# Measure workload imbalance
def detect_skew(file_sizes: list[int], *, thresh: float = 4.0) -> dict:
    _validate_sizes(file_sizes)
    if isinstance(thresh, bool) or not isinstance(thresh, (int, float)) or not math.isfinite(thresh) or thresh < 1 or thresh > 100: raise ValueError("skew thresh must be in [1,100]")
    avg = (sum(file_sizes) / len(file_sizes)) if file_sizes else None
    maxim = max(file_sizes) if file_sizes else None
    ratio = maxim / avg if avg else None
    return {"file_count": len(file_sizes), "average_file_bytes": avg,"max_file_bytes": maxim, "ratio": ratio,"skewed": ratio is not None and ratio >= thresh}

def detect_small_files(file_sizes: list[int], *, target_partition_bytes: int = DEFAULT_TARGET_PARTITION_BYTES, minimum_count: int = 128) -> dict:
    """Use heuristic of high freq of small files as a compaction"""
    _validate_sizes(file_sizes)
    if type(target_partition_bytes) is not int or target_partition_bytes < 1: raise ValueError("target_partition_bytes > 0")
    if type(minimum_count) is not int or minimum_count < 1: raise ValueError("minimum_count > 0")
    thresh = max(1, target_partition_bytes // 4)
    small_cnt = sum(size < thresh for size in file_sizes) 
    return {"file_count": len(file_sizes), "small_file_count": small_cnt,"small_file_bytes_threshold": thresh,"compaction_hint": len(file_sizes) >= minimum_count and (small_cnt / len(file_sizes) if file_sizes else 0.0) >= 0.8} # is the ratio of small to total is 0.8 or more it is a heuristc for compaction

# Allow op if we use less then limit
def choose_broadcast_strategy(build_side_bytes: int | None, *,limit_bytes: int = DEFAULT_BROADCAST_LIMIT_BYTES) -> dict:
    if type(limit_bytes) is not int or limit_bytes < 0: raise ValueError("limit_bytes >= 0")
    if build_side_bytes is None: return {"broadcast": False, "reason": "build_side_size_unknown", "limit_bytes": limit_bytes}
    if type(build_side_bytes) is not int or not 0 <= build_side_bytes <= MAX_INT64: raise ValueError("build_side_bytes must be 64 bit and > 0")
    allowed = build_side_bytes <= limit_bytes
    return {"broadcast": allowed,"reason": "within_limit" if allowed else "over_limit","build_side_bytes": build_side_bytes, "limit_bytes": limit_bytes}

# Returns budgets for executors
def recommend_executor_config(available_cores: int, available_memory_bytes: int, *,driver_memory_mib: int = 768, reserve_fraction: float = 0.2) -> dict:
    if type(available_cores) is not int or available_cores < 1: raise ValueError("available_cores > 0")
    if type(available_memory_bytes) is not int or available_memory_bytes < 1: raise ValueError("available_memory_bytes > 0")
    if type(driver_memory_mib) is not int or driver_memory_mib < 128: raise ValueError("driver_memory_mib >= 128") # due to datanodes blocks being 128 mib in size
    if isinstance(reserve_fraction, bool) or not isinstance(reserve_fraction, (int, float)) or not math.isfinite(reserve_fraction) or not 0.1 <= reserve_fraction <= 0.5: raise ValueError("reserve_fraction must be in [0.1,0.5]")
    executor_cores = min(4, available_cores)
    executor_cnt = math.ceil(available_cores / executor_cores)
    budget_mib = math.floor(available_memory_bytes * (1 - float(reserve_fraction)) / 1024**2)
    per_exec = (budget_mib - driver_memory_mib) // executor_cnt
    if per_exec < 256: raise ValueError("Available memory cannot cover drivers, host reserve and per executor 256 MiB limit")
    return {"executor_count": executor_cnt, "executor_cores": executor_cores, "total_executor_cores": min(available_cores, executor_cnt * executor_cores), "executor_memory_mib": per_exec, "driver_memory_mib": driver_memory_mib, "usable_host_memory_mib": budget_mib}

def _validate_sizes(file_sizes: list[int]) -> None: 
    if not isinstance(file_sizes, list) or len(file_sizes) > MAX_MANIFEST_FILES or any(type(size) is not int or not 0 <= size <= MAX_INT64 for size in file_sizes): raise ValueError(f"file_sizes must contain atmost {MAX_MANIFEST_FILES} 64 bit sizes")

def _validate_expansion(expansion: float) -> None:
    if isinstance(expansion, bool) or not isinstance(expansion, (int, float)) or not math.isfinite(expansion) or expansion < 1 or expansion > 10: raise ValueError("expansion must be between 1 and 10")

def plan_spark_partitions(input: Mapping | None, executor_cores: int, *,target_partition_bytes: int = DEFAULT_TARGET_PARTITION_BYTES,shuffle_expansion: float = 2.0) -> dict:
    """Estimate a bounded shuffle partition count and flag obvious file skew.
    When input size is unknown, preserve the configured 32-partition baseline.
    This is a planning hint, not a replacement for AQE or measured Spark metrics.
    """
    if type(executor_cores) is not int or executor_cores < 1: raise ValueError("executor_cores must be a positive integer")
    if type(target_partition_bytes) is not int or target_partition_bytes < 1: raise ValueError("target_partition_bytes must be a positive integer")
    _validate_expansion(shuffle_expansion)
    meta = input.get("metadata") if isinstance(input, Mapping) else None
    sz = meta.get("size_bytes") if isinstance(meta, Mapping) else None
    if type(sz) is not int or sz < 0: return {"shuffle_partitions": DEFAULT_SHUFFLE_PARTITIONS, "sz": None,"estimated_shuffle_bytes": None,"file_count": None, "average_file_bytes": None, "file_skew_ratio": None,"diagnostics": ["input_size_unknown"]}
    raw_files = input.get("files", []) if isinstance(input, Mapping) else []
    file_sizes = [item["size"] for item in raw_files if isinstance(item, Mapping) and type(item.get("size")) is int and item["size"] >= 0]
    estimated_shuffle = estimate_shuffle_bytes(sz, shuffle_expansion)
    estimated = math.ceil(estimated_shuffle / target_partition_bytes)
    parts = min(MAX_SHUFFLE_PARTITIONS,max(DEFAULT_SHUFFLE_PARTITIONS, executor_cores * 2, estimated))
    skew_report = detect_skew(file_sizes)
    small_files = detect_small_files(file_sizes, target_partition_bytes=target_partition_bytes)
    metrics = []
    if file_sizes and sum(file_sizes) != sz: metrics.append("manifest_size_mismatch")
    if skew_report["skewed"]: metrics.append("input_file_size_skew")
    if small_files["compaction_hint"]: metrics.append("many_small_files")
    return {"shuffle_partitions": parts, "input_bytes": sz,"estimated_shuffle_bytes": estimated_shuffle,"file_count": len(file_sizes), "average_file_bytes": skew_report["average_file_bytes"],"file_skew_ratio": skew_report["ratio"], "diagnostics": metrics}