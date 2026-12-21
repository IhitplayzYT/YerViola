"""In process HTTP request metrics for Prometheus"""
from collections import defaultdict
from threading import Lock

class HttpMetrics:
    """Keep counters and duration histograms keyed only by registered route templates."""
    BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
    METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"})

    def __init__(self) -> None:
        self._lock = Lock()
        self._requests= defaultdict(int)
        self._duration_count = defaultdict(int)
        self._duration_sum = defaultdict(float)
        self._duration_buckets = defaultdict(int)

    def observe(self, method: str, route: str, status: int, duration_seconds: float) -> None:
        method = method if method in self.METHODS else "OTHER"
        key = (method, route, status)
        with self._lock:
            self._requests[key] += 1
            self._duration_count[key] += 1
            self._duration_sum[key] += max(0.0, duration_seconds)
            for bucket in self.BUCKETS:
                if duration_seconds <= bucket: self._duration_buckets[(*key, bucket)] += 1

    @staticmethod
    def _label(value: str) -> str: return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")

    @staticmethod
    def _gauge(lines: list[str], name: str, help_text: str, samples: list[tuple[str, int | float]]) -> None:
        lines.extend((f"# HELP {name} {help_text}", f"# TYPE {name} gauge"))
        lines.extend(f"{name}{{{labels}}} {value}" if labels else f"{name} {value}" for labels, value in samples)

    def render(self, lifecycle: dict[str, int], devices: list[dict] | None = None, gpu_reservations: list[dict] | None = None) -> str:
        lines = ["# HELP yerviola_http_requests_total HTTP requests served by route.","# TYPE yerviola_http_requests_total counter"]
        with self._lock:
            reqs = dict(self._requests)
            counts = dict(self._duration_count)
            sums = dict(self._duration_sum)
            buckets = dict(self._duration_buckets)
        for (method, route, status), value in sorted(reqs.items()):
            labels = (f'method="{self._label(method)}",route="{self._label(route)}",' f'status="{status}"')
            lines.append(f"yerviola_http_requests_total{{{labels}}} {value}")
        lines.extend(("# HELP yerviola_http_request_duration_seconds HTTP request duration in seconds.","# TYPE yerviola_http_request_duration_seconds histogram"))
        keys = sorted(counts)
        for method, route, status in keys:
            base = (f'method="{self._label(method)}",route="{self._label(route)}",'f'status="{status}"')
            for bucket in self.BUCKETS:
                value = buckets.get((method, route, status, bucket), 0)
                lines.append(f'yerviola_http_request_duration_seconds_bucket{{{base},le="{bucket:g}"}} {value}')
            lines.append(f'yerviola_http_request_duration_seconds_bucket{{{base},le="+Inf"}} {counts[(method, route, status)]}')
            lines.append(f"yerviola_http_request_duration_seconds_sum{{{base}}} {sums[(method, route, status)]:.9g}")
            lines.append(f"yerviola_http_request_duration_seconds_count{{{base}}} {counts[(method, route, status)]}")
        devices = devices or []
        capacities = {"yerviola_node_cpu_cores": [],"yerviola_node_ram_bytes": [],"yerviola_node_disk_bytes": [],"yerviola_node_heartbeat_age_seconds": [],"yerviola_node_heartbeat_known": [],"yerviola_node_eligible_for_new_task": [],"yerviola_node_drained": []}
        descs = {"yerviola_node_cpu_cores": "Last reported CPU core capacity by device; this is not free capacity.","yerviola_node_ram_bytes": "Last reported RAM capacity by device; this is not free capacity.","yerviola_node_disk_bytes": "Last reported workspace disk capacity by device; this is not free capacity.","yerviola_node_heartbeat_age_seconds": "Age of the most recent device heartbeat in seconds.","yerviola_node_heartbeat_known": "Whether the device has reported a heartbeat.","yerviola_node_eligible_for_new_task": "Whether current health, drain and attempt state permit a new task.","yerviola_node_drained": "Whether the device is administratively drained."}
        gpu_values= {name: [] for name in ("yerviola_gpu_total_bytes", "yerviola_gpu_free_bytes","yerviola_gpu_allocatable_bytes", "yerviola_gpu_utilization_percent","yerviola_gpu_temperature_celsius", "yerviola_gpu_reserved_bytes")}
        gpu_descs = {"yerviola_gpu_total_bytes": "Last reported total GPU memory by device and GPU UUID.","yerviola_gpu_free_bytes": "Last reported free GPU memory by device and GPU UUID.","yerviola_gpu_allocatable_bytes": "Last reported schedulable GPU memory by device and GPU UUID.","yerviola_gpu_utilization_percent": "Last reported GPU utilization percent when available.","yerviola_gpu_temperature_celsius": "Last reported GPU temperature in Celsius when available.","yerviola_gpu_reserved_bytes": "Memory reserved by a running YerViola GPU attempt.",}
        reservations = {entry["gpu_uuid"]: entry["reserved_vram_bytes"] for entry in (gpu_reservations or [])}
        for device in devices:
            device_id = self._label(device["device_id"])
            node_labels = f'device_id="{device_id}"'
            capacities["yerviola_node_heartbeat_known"].append((node_labels, int(device.get("heartbeat_at") is not None)))
            age = device.get("heartbeat_age_seconds")
            if age is not None: capacities["yerviola_node_heartbeat_age_seconds"].append((node_labels, age))
            capacities["yerviola_node_eligible_for_new_task"].append((node_labels, int(bool(device.get("eligible_for_new_task")))))
            capacities["yerviola_node_drained"].append((node_labels, int(bool(device.get("drained")))))
            capacity = device.get("capacity") or {}
            for field, metric in (("cpu_cores", "yerviola_node_cpu_cores"),("ram_bytes", "yerviola_node_ram_bytes"),("disk_bytes", "yerviola_node_disk_bytes")):
                if capacity.get(field) is not None: capacities[metric].append((node_labels, capacity[field]))
            for gpu in capacity.get("gpus", []):
                labels = f'{node_labels},gpu_uuid="{self._label(gpu["uuid"])}"'
                for field, metric in (("total_bytes", "yerviola_gpu_total_bytes"),("free_bytes", "yerviola_gpu_free_bytes"),("allocatable_bytes", "yerviola_gpu_allocatable_bytes"),("utilization_pct", "yerviola_gpu_utilization_percent"),("temperature_c", "yerviola_gpu_temperature_celsius")):
                    if gpu.get(field) is not None: gpu_values[metric].append((labels, gpu[field]))
                gpu_values["yerviola_gpu_reserved_bytes"].append((labels, reservations.get(gpu["uuid"], 0)))
        for name, samples in capacities.items():self._gauge(lines, name, descs[name], samples)
        for name, samples in gpu_values.items(): self._gauge(lines, name, gpu_descs[name], samples)
        lines.extend(("# HELP yerviola_jobs Jobs by lifecycle state.", "# TYPE yerviola_jobs gauge"))
        lines.extend(f'yerviola_jobs{{state="{name.removeprefix("jobs_")}"}} {value}' for name, value in lifecycle.items() if name.startswith("jobs_"))
        for name, value in lifecycle.items():
            if not name.startswith("jobs_"): lines.extend((f"# HELP yerviola_{name} Current {name.replace('_', ' ')}.", f"# TYPE yerviola_{name} gauge", f"yerviola_{name} {value}"))
        return "\n".join(lines) + "\n"