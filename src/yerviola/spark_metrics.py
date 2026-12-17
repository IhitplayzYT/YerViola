""" Spark event logs and aggregate execution metrics """

import json
from itertools import chain
from urllib.parse import urlsplit

from .storage import dataset_backend, dataset_uri

MAX_EVENT_LOG_BYTES = 512 * 1024 * 1024 # 512 Mb
MAX_EVENT_LINE_BYTES = 2 * 1024 * 1024 # 2 Mb

def parse_event_log(chunks) -> dict[str, int]:
    metrics = {
        "spark_tasks": 0,
        "spark_stages": 0,
        "spark_executor_count": 0,
        "spark_executor_run_time_ms": 0,
        "spark_shuffle_read_bytes": 0,
        "spark_shuffle_write_bytes": 0,
        "spark_memory_bytes_spilled": 0,
        "spark_disk_bytes_spilled": 0
    }
    stages = set()
    executors = set()
    pending = bytearray()
    tot_bytes = 0

    def consume(line: bytes) -> None:
        if not line.strip(): return
        event = json.loads(line)
        kind = event.get("Event")
        if kind == "SparkListenerExecutorAdded":
            exec_id = event.get("Executor ID")
            if isinstance(exec_id, str): executors.add(exec_id)
        elif kind == "SparkListenerStageCompleted":
            info = event.get("Stage Info") or {}
            stage, attempt = info.get("Stage ID"), info.get("Stage Attempt ID", 0)
            if type(stage) is int and type(attempt) is int: stages.add((stage, attempt))
        elif kind == "SparkListenerTaskEnd":
            reason = event.get("Task End Reason") or {}
            success = reason.get("Reason") == "Success" if isinstance(reason, dict) else reason == "Success"
            if not success: return
            task = event.get("Task Metrics") or {}
            if not isinstance(task, dict): return
            metrics["spark_tasks"] += 1
            metrics["spark_executor_run_time_ms"] += relu(task.get("Executor Run Time"))
            metrics["spark_memory_bytes_spilled"] += relu(task.get("Memory Bytes Spilled"))
            metrics["spark_disk_bytes_spilled"] += relu(task.get("Disk Bytes Spilled"))
            shuffle_read = task.get("Shuffle Read Metrics") or {}
            shuffle_write = task.get("Shuffle Write Metrics") or {}
            if isinstance(shuffle_read, dict): metrics["spark_shuffle_read_bytes"] += (relu(shuffle_read.get("Remote Bytes Read")) + relu(shuffle_read.get("Local Bytes Read")))
            if isinstance(shuffle_write, dict): metrics["spark_shuffle_write_bytes"] += relu(shuffle_write.get("Shuffle Bytes Written"))

    for chunk in chunks:
        tot_bytes += len(chunk)
        if tot_bytes > MAX_EVENT_LOG_BYTES: raise ValueError("Spark event log exceeds size limit")
        pending.extend(chunk)
        while (ed := pending.find(b"\n")) >= 0:
            if ed > MAX_EVENT_LINE_BYTES: raise ValueError("Spark event log contains oversized record")
            consume(bytes(pending[:ed]))
            del pending[:ed + 1]
        if len(pending) > MAX_EVENT_LINE_BYTES: raise ValueError("Spark event log contains oversized record")
    if pending: consume(bytes(pending))
    metrics["spark_stages"] = len(stages)
    metrics["spark_executor_count"] = len(executors)
    return metrics

def relu(value) -> int: return value if type(value) is int and value >= 0 else 0

def read_application_metrics(dir: str, application_id: str) -> dict[str, int] | None:
    """Return application's metrics, unavailable event logs remain optional telemetry."""
    dir = dataset_uri(dir)
    storage = dataset_backend(dir)
    v2_dir = dataset_uri(f"{dir}/eventlog_v2_{application_id}")
    if storage.exists(v2_dir): candidates = [uri for uri in storage.paths(v2_dir) if (name := urlsplit(uri).path.rsplit("/", 1)[-1]).startswith("events_") and application_id in name]
    else: candidates = [ uri for suffix in ("", ".inprogress") if storage.exists(uri := dataset_uri(f"{dir}/{application_id}{suffix}")) ]
    if not candidates: return None
    return parse_event_log(chain.from_iterable(storage.chunks(uri) for uri in sorted(candidates)))