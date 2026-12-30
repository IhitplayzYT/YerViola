""" Track workload processes and handle process groups """
import json
import math
import os
import re
import selectors
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from typing import BinaryIO

APPLICATION = re.compile(rb"(?:^|\n)YERVIOLA_SPARK_APPLICATION_ID=((?:app|local)-[0-9-]+)\r?\n")
NUMBER = re.compile(rb"(?:^|\n)YERVIOLA_SPARK_VALUE=([0-9.eE+-]+)\r?\n")
CLUSTER_SECRETS = {"YERVIOLA_ADMIN_TOKEN", "YERVIOLA_DEVICE_TOKEN", "YERVIOLA_DATABASE_URL","YERVIOLA_USER_TOKENS"}
SENSITIVE_YERVIOLA_ENV = re.compile(r"(?:^|_)(?:TOKEN|PASSWORD|SECRET|CREDENTIALS?|API_KEY|DATABASE_URL|TLS_KEY|PRIVATE_KEY)(?:_|$)")
MAX_CHILD_RESPONSE_BYTES = 65_536 + 1_024

class DriverCancelled(Exception): pass

def workload_environment(overrides: dict[str, str] | None = None) -> dict[str, str]: return {k: v for k, v in  {**os.environ, **(overrides or {})}.items() if k not in CLUSTER_SECRETS and not (k.startswith("YERVIOLA_") and SENSITIVE_YERVIOLA_ENV.search(k))}

def _stop_group(process: subprocess.Popen, grace: float) -> None:
    try: os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError: return
    try: process.wait(timeout=grace)
    except subprocess.TimeoutExpired: pass
    try: os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError: pass


def add_autokill(parent_pid: int) -> None:
    """Group guard kill entire workload group if this proc exits"""
    if not sys.platform.startswith("linux"): return
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGUSR1, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
        os._exit(127)
    if os.getppid() != parent_pid: os.kill(os.getpid(), signal.SIGUSR1)

def _supervise(command: list[str], *, consume: Callable[[bytes], None], timeout: float,should_cancel: Callable[[], bool] | None, poll_interval: float = 5,termination_grace: float = 5, stdin: BinaryIO | None = None, environment: dict[str, str] | None = None,worker_lock: int | None = None, log_sink: Callable[[bytes], None] | None = None,measure_peak_ram: bool = False, monitor: Callable[[], None] | None = None, monitor_interval: float = 1) -> dict | None:
    """ Multiplexed progress of workloads with regular monitor callbacks"""
    deadline = time.monotonic() + timeout
    next_check = time.monotonic()
    if monitor is not None: monitor()
    pass_fds = [worker_lock] if worker_lock is not None else []
    peak_read_fd = peak_write_fd = None
    child_env = environment
    if measure_peak_ram:
        peak_read_fd, peak_write_fd = os.pipe()
        pass_fds.append(peak_write_fd)
        child_env = {**(environment or {}), "YERVIOLA_METRICS_FD": str(peak_write_fd)}
    ppid = os.getpid()
    cmd = [sys.executable, "-m", "yerviola.process_guard",str(worker_lock if worker_lock is not None else -1), *command]
    try: process_context = subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=stdin, start_new_session=True, pass_fds=tuple(pass_fds),stderr=subprocess.PIPE,env=workload_environment(child_env),preexec_fn=(lambda: add_autokill(ppid))if sys.platform.startswith("linux") else None)
    except BaseException:
        for fd in (peak_read_fd, peak_write_fd):
            if fd is not None: os.close(fd)
        raise
    try:
        with process_context as proc:
            if peak_write_fd is not None:
                os.close(peak_write_fd)
                peak_write_fd = None
            try:
                with selectors.DefaultSelector() as epoll:
                    epoll.register(proc.stdout, selectors.EVENT_READ, "stdout")
                    epoll.register(proc.stderr, selectors.EVENT_READ, "stderr")
                    next_monitor = time.monotonic() + monitor_interval
                    while proc.poll() is None or epoll.get_map():
                        now = time.monotonic()
                        if now >= deadline: raise TimeoutError("Workload exceeded runtime limit")
                        if monitor is not None and now >= next_monitor:
                            monitor()
                            next_monitor = time.monotonic() + monitor_interval
                        if should_cancel and now >= next_check:
                            if should_cancel(): raise DriverCancelled("Workload cancelled by controller")
                            next_check = time.monotonic() + poll_interval
                        if not epoll.get_map():
                            time.sleep(min(0.1, deadline - now))
                            continue
                        # Write to log
                        for k, _ in epoll.select(timeout=min(0.25, deadline - now)):
                            chunk = os.read(k.fd, 64 * 1024)
                            if chunk:
                                if k.data == "stderr":
                                    if log_sink is not None: log_sink(chunk)
                                else: consume(chunk)
                            else: epoll.unregister(k.fd)
            except BaseException:
                _stop_group(proc, termination_grace)
                raise
            if proc.returncode: raise subprocess.CalledProcessError(proc.returncode, command)
    except BaseException:
        if peak_read_fd is not None: os.close(peak_read_fd)
        raise
    if peak_read_fd is not None:
        try:
            measure = os.read(peak_read_fd, 512)
            metrics = json.loads(measure)
            if isinstance(metrics, dict) and all(type(metrics.get(key)) is int and metrics[key] >= 0 for key in ("peak_ram_bytes", "disk_read_operations", "disk_write_operations")) and isinstance(metrics.get("cpu_seconds"), (int, float)) and math.isfinite(metrics["cpu_seconds"]) and metrics["cpu_seconds"] >= 0: return metrics
        finally: os.close(peak_read_fd)
    return None

def run_command(command: list[str], *, timeout: float, should_cancel: Callable[[], bool] | None,environment: dict[str, str], worker_lock: int | None = None,log_sink: Callable[[bytes], None] | None = None,monitor: Callable[[], None] | None = None,monitor_interval: float = 1) -> dict:
    if not isinstance(monitor_interval, (int, float)) or not math.isfinite(monitor_interval) or monitor_interval <= 0: raise ValueError("Workload monitor interval must be a positive")
    if not command or any(not isinstance(value, str) or not value or "\0" in value for value in command): raise ValueError("Workload command must be a non empty")
    def consume(chunk: bytes) -> None:
        if log_sink is not None: log_sink(chunk)
    st = time.monotonic()
    metrics = _supervise(command, consume=consume, timeout=timeout, should_cancel=should_cancel,environment=environment, worker_lock=worker_lock, log_sink=log_sink,measure_peak_ram=True, monitor=monitor,monitor_interval=monitor_interval) or {}
    metrics["duration_seconds"] = max(0.0, time.monotonic() - st)
    return metrics

def run_driver(command: list[str], *, timeout: float, should_cancel: Callable[[], bool] | None = None,poll_interval: float = 5, termination_grace: float = 5, worker_lock: int | None = None,log_sink: Callable[[bytes], None] | None = None) -> str: return _spark_markers(command, markers=(APPLICATION,), timeout=timeout, should_cancel=should_cancel,poll_interval=poll_interval, termination_grace=termination_grace, worker_lock=worker_lock,log_sink=log_sink)[0]

def run_spark_scalar(command: list[str], *, timeout: float, should_cancel: Callable[[], bool] | None = None,worker_lock: int | None = None, log_sink: Callable[[bytes], None] | None = None) -> tuple[str, float]:
    id, res = _spark_markers(command, markers=(APPLICATION, NUMBER), timeout=timeout,should_cancel=should_cancel, worker_lock=worker_lock, log_sink=log_sink)
    return id, float(res)

def _spark_markers(command: list[str], *, markers: tuple[re.Pattern, ...], timeout: float,should_cancel: Callable[[], bool] | None, poll_interval: float = 5, termination_grace: float = 5,worker_lock: int | None = None,log_sink: Callable[[bytes], None] | None = None) -> list[str]:
    values = {}
    recent = b""
    def consume(chunk: bytes) -> None:
        nonlocal recent
        if log_sink: log_sink(chunk)
        recent = (recent + chunk)[-128 * 1024:] # 128kb
        for marker in markers:
            if marker not in values and (match := marker.search(recent)): values[marker] = match.group(1).decode("ascii")
    _supervise(command, consume=consume, timeout=timeout, should_cancel=should_cancel,poll_interval=poll_interval, termination_grace=termination_grace, worker_lock=worker_lock,log_sink=log_sink)
    if len(values) != len(markers): raise ValueError("Spark reported unexpected workload markers")
    return [values[marker] for marker in markers]

def run_json_child(command: list[str], request: dict, *, timeout: float, should_cancel: Callable[[], bool] | None = None,environment: dict[str, str] | None = None, worker_lock: int | None = None,log_sink: Callable[[bytes], None] | None = None, measure_peak_ram: bool = False) -> dict:
    response = bytearray()
    def consume(chunk: bytes) -> None:
        if len(response) + len(chunk) > MAX_CHILD_RESPONSE_BYTES: raise ValueError("Workload output exceeded report limit")
        response.extend(chunk)
    with tempfile.TemporaryFile() as payload:
        payload.write(json.dumps(request).encode())
        payload.seek(0)
        child_metrics = _supervise(command, consume=consume, timeout=timeout, should_cancel=should_cancel, stdin=payload,environment=environment, worker_lock=worker_lock, log_sink=log_sink,measure_peak_ram=measure_peak_ram)
    res = json.loads(response)
    if not isinstance(res, dict): raise ValueError("Workload response must be a JSON object")
    if measure_peak_ram and child_metrics is not None:
        metrics = res.get("execution_metrics")
        metrics = dict(metrics) if isinstance(metrics, dict) else {}
        metrics.update(child_metrics)
        res["execution_metrics"] = metrics
    return res