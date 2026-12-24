"""Controller and worker contracts"""
import hashlib
import hmac
import importlib.util
import json
import math
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from importlib import import_module
from typing import Annotated, Literal
from uuid import UUID
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, JsonValue, StringConstraints, model_validator

from .storage import dataset_uri
from .workloads import (DATASET_OPERATIONS, DOCUMENT_EMBED, DOCUMENT_PREPARE, DOCUMENT_SUMMARY,EMBEDDING_FINALIZE, SPARK_DATASET_OPERATIONS, UPSTREAM_OPERATIONS)
from .device_card import CardCapability, derive_card_capabilities

Identifier = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")]
ScalarList = Annotated[list[FiniteFloat], Field(min_length=1, max_length=1024)]
DatasetFormat = Literal["jsonl", "parquet", "delta", "csv"]
Engine = Literal["native", "spark", "cuda", "databricks"]
GpuUuid = Annotated[str, StringConstraints(pattern=r"^GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$")]
CUDA_NUMERICS_CAPABILITY = "cuda_monte_carlo_pi"
CUDA_EMBEDDING_CAPABILITY = "cuda_embeddings"
SPARK_NUMERICS_CAPABILITY = "spark_monte_carlo_pi"
MONTE_CARLO = "monte_carlo_pi"
SparkApplicationId = Annotated[str, StringConstraints(pattern=r"^(?:app|local)-[0-9-]+$")]
ModelRevision = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
MAX_DEVICE_CARD_BYTES = 64_000

# Reject highly nested jsons
def json_nesting_exceeds(value: JsonValue, limit: int = 64) -> bool:
    pending = [(value, 1)]
    while pending:
        current, depth = pending.pop()
        if depth > limit: return True
        if isinstance(current, dict): pending.extend((item, depth + 1) for item in current.values())
        elif isinstance(current, list): pending.extend((item, depth + 1) for item in current)
    return False
# Base contract for classes
class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")

class SumNumbers(Contract):
    numbers: ScalarList | None = None
    column: Identifier | None = None

    @model_validator(mode="after")
    def validate_source(self) -> "SumNumbers":
        if (self.numbers is None) == (self.column is None): raise ValueError("sum_numbers requires exactly one of numbers or column")
        return self

# Monete Carlo PI estimation
class MonteCarlo(Contract):
    samples: int = Field(ge=1, le=20_000_000)
    seed: int = Field(default=0, ge=0, lt=2**32)
    batch_size: int = Field(default=65_536, ge=1, le=1_048_576)
    cpu_backend: Literal["auto", "python", "numpy", "multiprocess"] = "auto"

# Spark Aggrgrate op
class SparkAggregate(Contract):
    source: Annotated[str, StringConstraints(min_length=1, max_length=1024)] | None = None
    output_format: Literal["parquet", "delta"] = "parquet"

# Spark Doc interface for chunking
class SparkDocuments(SparkAggregate):
    output_format: Literal["parquet", "delta"] = "delta"
    chunk_words: int = Field(default=120, ge=1, le=2048)
    overlap_words: int = Field(default=20, ge=0)

    @model_validator(mode="after")
    def validate_overlap(self) -> "SparkDocuments":
        if self.overlap_words >= self.chunk_words: raise ValueError("overlap_words < chunk_words")
        return self

# Spark doc summary
class SparkDocumentSummary(SparkAggregate):
    output_format: Literal["parquet", "delta"] = "delta"
    input_format: Literal["parquet", "delta"] | None = None

# Embedding op
class EmbeddingParameters(SparkDocumentSummary):
    output_format: Literal["parquet"] = "parquet"
    model_revision: ModelRevision
    max_tokens: int = Field(default=256, ge=1, le=512)
    batch_rows: int = Field(default=32, ge=1, le=256)
    batch_tokens: int = Field(default=8192, ge=1, le=131_072)

    @model_validator(mode="after")
    def validate_tokens(self) -> "EmbeddingParameters":
        if self.batch_tokens < self.max_tokens: raise ValueError("batch_tokens must fit max sequence len")
        return self

class EmbeddingPublishParameters(SparkDocumentSummary):
    output_format: Literal["delta"] = "delta"

class DatasetRef(Contract):
    dataset: Identifier
    version: int = Field(ge=1)

class TaskOutputRef(Contract):
    from_task: Identifier

# Resource contrcat
class ResourceRequest(Contract):
    cpu_cores: int = Field(default=1, ge=1)
    ram_bytes: int = Field(default=32 * 1024 * 1024, ge=1)
    disk_bytes: int = Field(default=0, ge=0)
    gpu_vram_bytes: int = Field(default=0, ge=0, lt=2**63)

# GPU details
class GpuSnapshot(Contract):
    uuid: GpuUuid
    model: str = Field(min_length=1, max_length=128)
    total_bytes: int = Field(gt=0, lt=2**63)
    free_bytes: int = Field(ge=0, lt=2**63)
    allocatable_bytes: int = Field(ge=0, lt=2**63)
    utilization_pct: int | None = Field(default=None, ge=0, le=100)
    temperature_c: int | None = Field(default=None, ge=0, le=150)
    power_w: FiniteFloat | None = Field(default=None, ge=0)
    runtimes: list[Literal["torch", "cupy"]] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_memory(self) -> "GpuSnapshot":
        if not self.allocatable_bytes <= self.free_bytes <= self.total_bytes: raise ValueError("GPU mem capacity exceeds free/total capacity")
        return self

# Capacity of compute and memory
class Capacity(Contract):
    cpu_cores: int = Field(ge=0)
    ram_bytes: int = Field(ge=0)
    disk_bytes: int = Field(ge=0)
    temperature_c: int | None = Field(default=None, ge=0, le=150)
    gpus: list[GpuSnapshot] = Field(default_factory=list, max_length=32)

    @model_validator(mode="after")
    def unique_gpus(self) -> "Capacity":
        if len({gpu.uuid for gpu in self.gpus}) != len(self.gpus): raise ValueError("GPU UUIDs must be unique")
        return self

    def fits(self, resources: ResourceRequest) -> bool: return ( resources.cpu_cores <= self.cpu_cores and resources.ram_bytes <= self.ram_bytes and resources.disk_bytes <= self.disk_bytes and (not resources.gpu_vram_bytes or any(gpu.allocatable_bytes >= resources.gpu_vram_bytes for gpu in self.gpus)))

# Task
class TaskSpec(Contract):
    id: Identifier
    operation: Identifier
    engine: Literal["auto", "native", "spark", "cuda", "databricks"] = "auto"
    dependencies: list[Identifier] = Field(default_factory=list, max_length=100)
    inputs: list[DatasetRef | TaskOutputRef] = Field(default_factory=list, max_length=16)
    output_dataset: Identifier | None = None
    resources: ResourceRequest = Field(default_factory=ResourceRequest)
    cpu_fallback: ResourceRequest | None = None
    estimated_cost_usd: FiniteFloat | None = Field(default=None, gt=0)
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    remote_input: dict[str, JsonValue] | None = Field(default=None, exclude=True)
    max_attempts: int = Field(default=3, ge=1, le=10)
    timeout_seconds: int = Field(default=3600, ge=1, le=86_400)

# Job(List of tasks)
class JobSpec(Contract):
    name: Identifier
    priority: int = Field(default=5, ge=0, le=10)
    deadline_seconds: int | None = Field(default=None, ge=1, le=604_800)
    tasks: list[TaskSpec] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def validate_dag(self) -> "JobSpec":
        graph = {task.id: task.dependencies for task in self.tasks}
        operations_by_task = {task.id: task.operation for task in self.tasks}
        if len(graph) != len(self.tasks): raise ValueError("Duplicate task IDs")
        for task in self.tasks:
            if task.remote_input is not None: raise ValueError("remote_input is resolved by controller ONLY")
            if task.engine == "databricks":
                if task.operation not in {"sum_numbers", DOCUMENT_SUMMARY}: raise ValueError("Databricks task operation is not supported")
                if task.estimated_cost_usd is None: raise ValueError("Databricks tasks estimated_cost_usd > 0")
                if task.resources.gpu_vram_bytes or task.cpu_fallback is not None: raise ValueError("Databricks tasks can't reserve local GPU resources")
            elif task.estimated_cost_usd is not None: raise ValueError("estimated_cost_usd is only valid for Databricks tasks")
            if len(set(task.dependencies)) != len(task.dependencies): raise ValueError(f"Duplicate dependencies for {task.id}")
            if set(task.dependencies).difference(graph): raise ValueError(f"Unknown dependencies for {task.id}")
            expects_cuda = task.engine == "cuda" or task.resources.gpu_vram_bytes > 0
            operation = OPERATIONS.get(task.operation)
            supports_cuda = task.operation in {MONTE_CARLO, DOCUMENT_EMBED} or (operation is not None and operation.cuda_runtime is not None)
            if expects_cuda and (not supports_cuda or task.engine not in {"auto", "cuda"} or task.resources.gpu_vram_bytes == 0): raise ValueError("CUDA requires a supported op and GPU VRAM > 0")
            if task.cpu_fallback is not None and (not expects_cuda or task.cpu_fallback.gpu_vram_bytes): raise ValueError("CPU fallback requires CUDA request and a CPU resource profile")
            if task.operation in DATASET_OPERATIONS:
                if task.operation in SPARK_DATASET_OPERATIONS and task.engine not in {"auto", "spark"} and not (task.engine == "databricks" and task.operation == DOCUMENT_SUMMARY): raise ValueError(f"{task.operation} requires Spark")
                if task.engine == "databricks":
                    parameters = dataset_parameters(task.operation, task.parameters)
                    if (task.operation != DOCUMENT_SUMMARY or task.output_dataset is None or len(task.inputs) != 1
                            or not isinstance(task.inputs[0], DatasetRef) or parameters.source is not None
                            or parameters.output_format != "parquet"):
                        raise ValueError("Databricks document summary requires one pinned catalog input, a catalog output, and Parquet output")
                if task.operation == DOCUMENT_EMBED:
                    if task.engine == "spark": raise ValueError("Embedding execution requires native/CUDA worker")
                    if not task.resources.disk_bytes or (task.cpu_fallback and not task.cpu_fallback.disk_bytes): raise ValueError("Embedding profiles must reserve disk capacity")
                parameters = dataset_parameters(task.operation, task.parameters)
                if (parameters.source is not None) + len(task.inputs) != 1: raise ValueError(f"{task.operation} requires source URI or pinned dataset version")
                if parameters.source:
                    dataset_uri(parameters.source)
                    if task.operation in {DOCUMENT_EMBED, EMBEDDING_FINALIZE}: raise ValueError("Embedding jobs require a catalog input")
                    if hasattr(parameters, "input_format") and parameters.input_format is None: raise ValueError("Specify input_format when reading document URI directly")
                elif getattr(parameters, "input_format", None) is not None: raise ValueError("Th catalog supplies input_format when input is already pinned")
                if any(isinstance(reference, TaskOutputRef) for reference in task.inputs):
                    producer = task.inputs[0].from_task
                    if ( producer not in task.dependencies or operations_by_task.get(producer) not in UPSTREAM_OPERATIONS.get(task.operation, ())): raise ValueError(f"{task.operation} requires a compatible declared task dependency")
            elif task.operation == "sum_numbers" and task.engine == "databricks" and task.inputs:
                if task.output_dataset is not None or len(task.inputs) != 1 or not isinstance(task.inputs[0], DatasetRef): raise ValueError("Remote dataset sum requires catalog dataset and no dataset output")
                parameters = SumNumbers.model_validate(task.parameters)
                if parameters.numbers is not None or parameters.column is None: raise ValueError("Remote dataset sum requires numeric column and no inline numbers")
            else:
                if task.engine == "spark" and task.operation != MONTE_CARLO: raise ValueError(f"{task.operation} does not support Spark")
                if task.output_dataset: raise ValueError(f"{task.operation} does not publish catalog outputs")
                if task.inputs:
                    operation = OPERATIONS.get(task.operation)
                    if ( operation is None or task.operation == "sum_numbers" or any(not isinstance(reference, TaskOutputRef) for reference in task.inputs) or "inputs" not in operation.parameters.model_fields or "inputs" in task.parameters): raise ValueError(f"{task.operation} does not accept task-result inputs")
                    if any(reference.from_task not in task.dependencies for reference in task.inputs): raise ValueError("Task-result inputs must name their dependencies")
                    for reference in task.inputs:
                        producer_operation = operations_by_task[reference.from_task]
                        producer = next(item for item in self.tasks if item.id == reference.from_task)
                        if producer_operation in DATASET_OPERATIONS or producer.engine == "databricks": raise ValueError("Task-result inputs require a scalar or producer")
                if task.operation == MONTE_CARLO: MonteCarlo.model_validate(task.parameters)
                else:
                    operation = OPERATIONS.get(task.operation)
                    has_injected_inputs = operation is not None and "inputs" in operation.parameters.model_fields
                    if has_injected_inputs and "inputs" in task.parameters: raise ValueError("Plugin inputs are controller resolved and not set in params")
                    parameters = validate_parameters(task, inject_inputs=has_injected_inputs)
                    if task.operation == "sum_numbers" and parameters.numbers is None: raise ValueError("Column sum requires a Databricks dataset")
        try: tuple(TopologicalSorter(graph).static_order())
        except CycleError as exc: raise ValueError("Task dependencies contain a cycle") from exc
        return self

# For building pipeline workflows
class PipelineRegistration(Contract):
    name: Identifier
    spec: JobSpec

def dataset_parameters(operation: str, parameters: dict) -> SparkAggregate:
    contract = {DOCUMENT_PREPARE: SparkDocuments, DOCUMENT_SUMMARY: SparkDocumentSummary,DOCUMENT_EMBED: EmbeddingParameters, EMBEDDING_FINALIZE: EmbeddingPublishParameters}.get(operation, SparkAggregate)
    return contract.model_validate(parameters)

@dataclass(frozen=True)
class Operation:
    parameters: type[Contract]
    compute: Callable[[Contract], object]
    runtime: str | None = None
    cuda_runtime: Literal["torch", "cupy"] | None = None

def sum_numbers(parameters: SumNumbers) -> float:
    if parameters.numbers is None: raise ValueError("Column sum requires a Databricks dataset input")
    return math.fsum(parameters.numbers)

BUILTIN_OPERATIONS = {"sum_numbers": Operation(SumNumbers, sum_numbers)}
OPERATIONS = BUILTIN_OPERATIONS.copy()
def load_operations() -> None:
    configured = os.environ.get("YERVIOLA_OPERATION_PLUGINS", "")
    registered = BUILTIN_OPERATIONS.copy()
    for module_name in filter(None, (value.strip() for value in configured.split(","))):
        if not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", module_name): raise ValueError(f"Invalid workload plugin module name {module_name!r}")
        for name, operation in import_module(module_name).YERVIOLA_OPERATIONS.items():
            if (not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}", name) or name in registered or name in DATASET_OPERATIONS or name in {MONTE_CARLO, CUDA_NUMERICS_CAPABILITY, SPARK_NUMERICS_CAPABILITY, CUDA_EMBEDDING_CAPABILITY}): raise ValueError(f"Invalid or duplicate operation name {name!r}")
            if (not isinstance(operation, Operation) or not isinstance(operation.parameters, type) or not issubclass(operation.parameters, Contract)): raise ValueError(f"Invalid workload plugin contract for {name!r}")
            if not callable(operation.compute): raise ValueError(f"Invalid workload implementation for {name!r}")
            if operation.runtime is not None and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", operation.runtime): raise ValueError(f"Invalid optional runtime name for {name!r}")
            if operation.cuda_runtime is not None and operation.runtime != operation.cuda_runtime: raise ValueError(f"CUDA runtime for {name!r} must match its optional runtime")
            registered[name] = operation
    OPERATIONS.clear()
    OPERATIONS.update(registered)

def available_operations() -> set[str]:
    available = set()
    for name, operation in OPERATIONS.items():
        if operation.runtime is None:
            available.add(name)
            continue
        try:
            if importlib.util.find_spec(operation.runtime) is not None: available.add(name)
        except (ImportError, ValueError): continue
    return available

def validate_parameters(task: TaskSpec, *, inject_inputs: bool = False) -> Contract:
    operation = OPERATIONS.get(task.operation)
    if operation is None: raise ValueError(f"Unsupported operation {task.operation}")
    values = dict(task.parameters)
    if inject_inputs: values["inputs"] = []
    return operation.parameters.model_validate(values)

# Device card
class Card(Contract):
    schema_version: Literal[1]
    device_id: UUID
    facts: dict[str, JsonValue]
    capabilities: list[CardCapability] = Field(default_factory=list, max_length=16)
    profile: dict[str, JsonValue]
    profile_source: Literal["probes", "llm"]

    @model_validator(mode="after")
    def require_linux(self) -> "Card":
        operating_system = self.facts.get("os")
        if not isinstance(operating_system, dict) or operating_system.get("family") != "linux": raise ValueError("A Linux device card is required")
        if len(set(self.capabilities)) != len(self.capabilities): raise ValueError("DeviceCard capabilities must be unique")
        if self.capabilities != derive_card_capabilities(self.facts): raise ValueError("Device Card capabilities must match observed facts")
        if self.profile.keys() != {"description", "tags"}: raise ValueError("Device Card profile must contain only description and tags")
        description, tags = self.profile["description"], self.profile["tags"]
        if not isinstance(description, str) or len(description) > 240 or not description.isprintable(): raise ValueError("Device Card description is invalid")
        if not isinstance(tags, list) or len(tags) > 8 or any(not isinstance(tag, str) or len(tag) > 32 or not tag.isprintable() for tag in tags): raise ValueError("Device Card tags are invalid")
        if len(self.model_dump_json().encode("utf-8")) > MAX_DEVICE_CARD_BYTES: raise ValueError("Device Card exceeds its 64 KB limit")
        return self

class Node(Contract):
    device_id: UUID
    card: Card
    card_revision: int = Field(ge=1)
    drained: bool
    deregistered_at: FiniteFloat | None = None
    status: Literal["enrolled", "drained", "deregistered"]

    @model_validator(mode="after")
    def consistent_identity_and_status(self) -> "Node":
        if self.card.device_id != self.device_id: raise ValueError("Node identity must match its Device Card")
        expected = "deregistered" if self.deregistered_at is not None else "drained" if self.drained else "enrolled"
        if self.status != expected: raise ValueError("Node status does not match its lifecycle fields")
        return self

class ResourceSnapshot(Contract):
    device_id: UUID
    observed_at: FiniteFloat = Field(gt=0)
    heartbeat_at: FiniteFloat | None = None
    heartbeat_age_seconds: FiniteFloat | None = Field(default=None, ge=0)
    heartbeat_state: Literal["healthy", "degraded", "unreachable"]
    heartbeat_stale: bool
    capacity: Capacity | None = None
    operations: list[Identifier] = Field(max_length=100)
    embedding_models: list[ModelRevision] = Field(default_factory=list, max_length=32)
    cached_blob_count: int = Field(default=0, ge=0, le=512)
    storage_bandwidth_bytes_per_second: int | None = Field(default=None, gt=0, le=100_000_000_000)

    @model_validator(mode="after")
    def consistent_freshness(self) -> "ResourceSnapshot":
        if self.heartbeat_stale != (self.heartbeat_state != "healthy"): raise ValueError("Heartbeat stale flag must agree with its health state")
        if (self.heartbeat_at is None) != (self.heartbeat_age_seconds is None): raise ValueError("Heartbeat time and age must either both be present or both be absent")
        return self

class ResourceInventoryDevice(ResourceSnapshot):
    drained: bool
    active_attempt_id: UUID | None = None
    eligible_for_new_task: bool

    @model_validator(mode="after")
    def eligibility_requires_live_capacity(self) -> "ResourceInventoryDevice":
        if self.eligible_for_new_task and ( self.capacity is None or self.heartbeat_state != "healthy" or self.drained or self.active_attempt_id is not None): raise ValueError("A node without fresh capacity and an available slot cannot be eligible")
        return self

class Enrollment(Contract):
    card: Card

# What each ndoe reports to controller
class Heartbeat(Contract):
    capacity: Capacity
    operations: list[Identifier] = Field(max_length=100)
    embedding_models: list[ModelRevision] = Field(default_factory=list, max_length=32)
    cached_blobs: list[ModelRevision] = Field(default_factory=list, max_length=512)
    storage_bandwidth_bytes_per_second: int | None = Field(default=None, gt=0, le=100_000_000_000)

class EdgeEvent(Contract):
    event_id: UUID
    payload: dict[str, JsonValue]
    payload_sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")] | None = None

    @model_validator(mode="after")
    def verify_payload_digest(self) -> "EdgeEvent":
        canonical = json.dumps(self.payload, ensure_ascii=False, sort_keys=True,separators=(",", ":"), allow_nan=False).encode("utf-8")
        expected = hashlib.sha256(canonical).hexdigest()
        if self.payload_sha256 is None: self.payload_sha256 = expected
        elif not hmac.compare_digest(self.payload_sha256, expected): raise ValueError("Edge event payload checksum does not match its payload")
        return self

    @model_validator(mode="after")
    def enforce_payload_limit(self) -> "EdgeEvent":
        if len(self.model_dump_json().encode()) > 4096: raise ValueError("Edge event exceeds 4 KiB")
        return self

class EdgeBatch(Contract):
    events: list[EdgeEvent] = Field(min_length=1, max_length=32)

    @model_validator(mode="after")
    def unique_ids(self) -> "EdgeBatch":
        if len({event.event_id for event in self.events}) != len(self.events): raise ValueError("Edge batch contains duplicate event IDs")
        return self

class Assignment(Contract):
    attempt_id: UUID
    job_id: UUID
    task: TaskSpec
    fence: int
    engine: Engine | None = None
    gpu_uuid: GpuUuid | None = None
    input_manifest: dict[str, JsonValue] | None = None
    resolved_inputs: list[JsonValue] = Field(default_factory=list, max_length=16)
    job_deadline_unix_ms: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def bounded_resolved_inputs(self) -> "Assignment":
        encoded = json.dumps(self.resolved_inputs, allow_nan=False, separators=(",", ":"))
        if len(encoded.encode()) > 65_536 or json_nesting_exceeds(self.resolved_inputs): raise ValueError("Resolved task inputs exceed their size or nesting limit")
        return self

# Spark related artifacts
class SparkArtifact(Contract):
    uri: Annotated[str, StringConstraints(min_length=1, max_length=1024)]
    application_id: Annotated[str, StringConstraints(pattern=r"^(?:(?:app|local)-[0-9-]+|embed-[a-f0-9-]{36})$")]

class ExecutionMetrics(Contract):
    transfer_bytes: int | None = Field(default=None, ge=0)
    cache_hit_bytes: int | None = Field(default=None, ge=0)
    rows: int | None = Field(default=None, ge=0)
    peak_ram_bytes: int | None = Field(default=None, ge=0)
    peak_vram_bytes: int | None = Field(default=None, ge=0)
    duration_seconds: FiniteFloat | None = Field(default=None, ge=0, le=86_400)
    spark_tasks: int | None = Field(default=None, ge=0)
    spark_stages: int | None = Field(default=None, ge=0)
    spark_executor_count: int | None = Field(default=None, ge=0)
    spark_executor_run_time_ms: int | None = Field(default=None, ge=0)
    spark_shuffle_read_bytes: int | None = Field(default=None, ge=0)
    spark_shuffle_write_bytes: int | None = Field(default=None, ge=0)
    spark_memory_bytes_spilled: int | None = Field(default=None, ge=0)
    spark_disk_bytes_spilled: int | None = Field(default=None, ge=0)

class RemoteDatasetArtifact(Contract):
    uri: Annotated[str, StringConstraints(min_length=1, max_length=1024)]
    manifest_sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]

class Report(Contract):
    fence: int
    value: FiniteFloat | None = None
    output: JsonValue | None = None
    artifact: SparkArtifact | None = None
    remote_artifact: RemoteDatasetArtifact | None = None
    error: Annotated[str, StringConstraints(min_length=1, max_length=240)] | None = None
    failure_kind: Literal["transient", "gpu_oom", "gpu_unavailable", "worker_lost", "cancelled", "permanent", "capability", "corruption","deadline_exceeded"] | None = None
    application_id: SparkApplicationId | None = None
    execution_metrics: ExecutionMetrics | None = None
    logs: Annotated[str, StringConstraints(max_length=16_384)] | None = None

    @model_validator(mode="after")
    def one_result(self) -> "Report":
        output_present = "output" in self.model_fields_set
        if sum(field is not None for field in (self.value, self.artifact, self.remote_artifact, self.error)) + output_present != 1: raise ValueError("Provide exactly one of value, output, artifact, remote_artifact or error")
        if output_present:
            if self.output is None: raise ValueError("Plugin output cannot be null")
            if json_nesting_exceeds(self.output): raise ValueError("Plugin output exceeds the 64 level nesting limit of JSONs")
            try: output_size = len(json.dumps(self.output, allow_nan=False, separators=(",", ":")).encode())
            except (TypeError, ValueError, OverflowError, RecursionError) as exc: raise ValueError("Plugin output must be finite JSON") from exc
            if output_size > 65_536: raise ValueError("Plugin output exceeds 64 KiB")
        if self.failure_kind is not None and self.error is None: raise ValueError("Failure kind requires an error result")
        if self.application_id is not None and self.value is None: raise ValueError("A scalar application ID requires a numeric result")
        return self

# Job status
class JobEvent(Contract):
    id: int = Field(gt=0)
    type: Literal["job.status", "task.status", "attempt.status", "publication.status", "remote_run.status"]
    created_at: FiniteFloat = Field(gt=0)
    task_id: Identifier | None = None
    status: Literal["submitting", "queued", "running", "cancelling", "retrying", "succeeded", "failed", "cancelled", "publishing", "pending","published", "rejected"]
    data: dict[str, JsonValue]

# Collection of JobEvents
class JobEventPage(Contract):
    events: list[JobEvent] = Field(max_length=500)
    status: Literal["queued", "running", "retrying", "succeeded", "failed", "cancelled"]
    event_floor: int = Field(ge=0)
    latest_sequence: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_event_window(self) -> "JobEventPage":
        if self.event_floor > self.latest_sequence: raise ValueError("Event floor cannot exceed the latest sequence")
        sequences = [event.id for event in self.events]
        if sequences != sorted(set(sequences)): raise ValueError("Event page sequences must be strictly increasing")
        if any(sequence <= self.event_floor or sequence > self.latest_sequence for sequence in sequences): raise ValueError("Event page contains a sequence outside its retained window")
        return self

JobStatus = Literal["queued", "running", "retrying", "succeeded", "failed", "cancelled"]
TaskStatus = Literal["queued", "running", "publishing", "succeeded", "failed", "cancelled"]

class TaskFailure(Contract):
    error: Annotated[str, StringConstraints(min_length=1, max_length=240)]
    kind: Literal["transient", "gpu_oom", "gpu_unavailable", "worker_lost", "cancelled", "permanent", "capability", "corruption","deadline_exceeded"] | None = None

# Retries and idempotency
class AttemptTiming(Contract):
    claimed_at: FiniteFloat | None = None
    reported_at: FiniteFloat | None = None
    finished_at: FiniteFloat | None = None
    elapsed_seconds: FiniteFloat | None = Field(default=None, ge=0)
    timing_source: Literal["worker", "claim_to_report"] | None = None
    submit_to_claim_seconds: FiniteFloat | None = Field(default=None, ge=0)
    publication_seconds: FiniteFloat | None = Field(default=None, ge=0)

class PublicationResult(Contract):
    status: Literal["pending", "published", "rejected", "cancelled"]
    error: str | None = None

class TaskResult(Contract):
    id: Identifier
    status: TaskStatus
    value: FiniteFloat | None = None
    output: JsonValue | None = None
    attempts: int = Field(ge=0)
    attempt_id: UUID | None = None
    retry_at: FiniteFloat | None = None
    retry_delay_seconds: FiniteFloat | None = Field(default=None, ge=0)
    decision_id: UUID | None = None
    engine: Annotated[str, StringConstraints(min_length=1, max_length=64)] | None = None
    gpu_uuid: GpuUuid | None = None
    failure: TaskFailure | None = None
    application_id: Annotated[str, StringConstraints(min_length=1, max_length=128)] | None = None
    metrics: ExecutionMetrics | None = None
    timing: AttemptTiming | None = None
    publication: PublicationResult | None = None
    dataset_version: dict[str, JsonValue] | None = None
    artifact: SparkArtifact | None = None
    remote_artifact: RemoteDatasetArtifact | None = None

class JobDetail(Contract):
    job_id: UUID
    name: Identifier
    status: JobStatus
    deadline_at: FiniteFloat | None = None
    deadline_seconds_remaining: FiniteFloat | None = Field(default=None, ge=0)
    retry_of: UUID | None = None
    tasks: list[TaskResult] = Field(max_length=100)

class AttemptHistoryRecord(Contract):
    attempt_id: UUID
    status: Literal["succeeded", "failed", "cancelled"]
    policy: Literal["p0", "p1", "p2", "p3"]
    features: dict[str, JsonValue] | None = None
    p3_shadow: dict[str, JsonValue] | None = None
    timing: AttemptTiming
    metrics: ExecutionMetrics | None = None
    failure_kind: Literal["transient", "gpu_oom", "gpu_unavailable", "worker_lost", "cancelled", "permanent", "capability", "corruption","deadline_exceeded"] | None = None

# Reserve GPU resources
class GpuReservation(Contract):
    gpu_uuid: GpuUuid
    attempt_id: UUID
    device_id: Identifier
    reserved_vram_bytes: int = Field(gt=0, lt=2**63)
    fence: int = Field(ge=1)