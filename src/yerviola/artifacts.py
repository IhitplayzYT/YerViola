"""Verification of Spark outputs and its metadata"""

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from typing import Literal

from pydantic import Field, JsonValue

from .domain import Contract, ModelRevision
from .spark_telemetry import DELTA_LOG, MAX_FILES, METADATA_NAME, PART_FILE
from .storage import HdfsStorage, ReadStorage, hdfs_uri,nread_chunks 
from .workloads import OUTPUT_SCHEMAS, TELEMETRY_AGGREGATE

class ExpectedFile(Contract):
    path: str = Field(min_length=1, max_length=256)
    size: int = Field(ge=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

class SparkOutputMetadata(Contract):
    application_id: str
    source: str
    format: Literal["parquet", "delta"]
    table_schema: dict[str, JsonValue] = Field(alias="schema_json")
    row_count: int = Field(ge=0)
    files: list[ExpectedFile] = Field(max_length=MAX_FILES)
    model_revision: ModelRevision | None = None

@dataclass(frozen=True)
class FileDigest:
    path: str
    size: int
    sha256: str

@dataclass(frozen=True)
class VerifiedOutput:
    metadata: SparkOutputMetadata
    files: tuple[FileDigest, ...]
    def manifest(self) -> dict: return {"manifest_version": 1,"metadata": self.metadata.model_dump(mode="json", by_alias=True, exclude={"files"}, exclude_none=True),"files": [asdict(file) for file in self.files]}
    def sha256(self) -> str: return hashlib.sha256(json.dumps(self.manifest(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def verify_output(uri: str, expected: str, *, source: str, output_format: str, application_id: str,storage: ReadStorage | None = None, operation: str = TELEMETRY_AGGREGATE, model_revision: str | None = None,max_total_bytes: int | None = None) -> VerifiedOutput:
    storage = HdfsStorage() if storage is None else storage
    if uri != expected: raise ValueError("Spark output must use its assigned path")
    if isinstance(storage, HdfsStorage): hdfs_uri(uri)
    prefix = f"{uri}/"
    paths = set()
    for child in storage.paths(uri):
        if not child.startswith(prefix): raise ValueError("Spark output contains path outside its assigned path")
        paths.add(child.removeprefix(prefix))
        if len(paths) > MAX_FILES: raise ValueError("Spark output has too many entries")
    if METADATA_NAME not in paths or (output_format == "parquet" and "_SUCCESS" not in paths): raise ValueError("Spark output is missing workload completion metadata")
    data = nread_chunks(storage.chunks(f"{uri}/{METADATA_NAME}"), 2 * 1024 * 1024)
    metadata = SparkOutputMetadata.model_validate_json(data)
    if (metadata.source, metadata.format, metadata.application_id) != (source, output_format, application_id): raise ValueError("Spark output metadata not match manifest")
    if model_revision is not None and metadata.model_revision != model_revision: raise ValueError("Embedding model params doesn't match amanifest")
    fields = metadata.table_schema.get("fields")
    if metadata.table_schema.get("type") != "struct" or not isinstance(fields, list): raise ValueError("Spark output requires a schema")
    cols = [(field.get("name"), _column_type(field.get("type"))) for field in fields if isinstance(field, dict)]
    if len(cols) != len(fields) or tuple(cols) != OUTPUT_SCHEMAS.get(operation): raise ValueError("Spark output does not match workload schema")
    digests = []
    parts = sorted(path for path in paths if PART_FILE.fullmatch(path))
    if metadata.row_count and not parts: raise ValueError("Spark output reports rows without any Parquet parts")
    if output_format == "delta":
        commits = {path for path in paths if re.fullmatch(r"_delta_log/[0-9]{20}\.json", path)}
        if commits != {DELTA_LOG}: raise ValueError("Published Delta attempts must contain exactly one table transaction")
        parts.append(DELTA_LOG)
    expected_files = {file.path: file for file in metadata.files}
    if len(expected_files) != len(metadata.files) or set(expected_files) != set(parts): raise ValueError("Spark output files don't match manifest")
    tot_size = 0
    for path in parts:
        digest = hashlib.sha256()
        size = 0
        for block in storage.chunks(f"{uri}/{path}"):
            digest.update(block)
            size += len(block)
            tot_size += len(block)
            if max_total_bytes is not None and tot_size > max_total_bytes: raise ValueError("Spark output exceeds byte limit")
        cksm = digest.hexdigest()
        expected_file = expected_files[path]
        if size != expected_file.size or cksm != expected_file.sha256: raise ValueError(f"Spark output checksum or size mismatch: {path}")
        digests.append(FileDigest(path, size, cksm))
    return VerifiedOutput(metadata, tuple(digests))

def operation_for_schema(table_schema: dict) -> str:
    """Get the operation for a provided workload schema"""
    if not isinstance(table_schema, dict): raise ValueError("Spark output requires a schema")
    fields = table_schema.get("fields")
    if table_schema.get("type") != "struct" or not isinstance(fields, list): raise ValueError("Spark output requires a schema")
    cols = []
    for f in fields:
        if not isinstance(f, dict) or not isinstance(f.get("name"), str): raise ValueError("Spark output schema contains invalid col")
        cols.append((f["name"], _column_type(f.get("type"))))
    matches = [op for op, expected in OUTPUT_SCHEMAS.items() if tuple(cols) == expected]
    if len(matches) != 1: raise ValueError("Spark output schema not match supported operation")
    return matches[0]

def _column_type(shape):
    if isinstance(shape, dict) and shape.get("type") == "array": return f"array<{_column_type(shape.get('elementType'))}>"
    return shape
