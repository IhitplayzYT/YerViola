"""Dataset versions, inputs and provenance."""
import time
from typing import Annotated
from uuid import UUID, uuid4
from pydantic import Field, FiniteFloat, JsonValue, model_validator
from sqlalchemy import JSON, BigInteger, Float, ForeignKey, Integer, String, UniqueConstraint, func, select
from sqlalchemy.orm import Mapped, Session, mapped_column
from .domain import Contract, DatasetFormat, DatasetRef, Identifier
from .persistence import Base, Rejected

BIGINT_MAX = 2**63 - 1

class DatasetMetadata(Contract):
    uri: str = Field(min_length=1, max_length=1024)
    format: DatasetFormat
    table_schema: dict[str, JsonValue] | None = Field(default=None, alias="schema_json")
    row_count: int | None = Field(default=None, ge=0, le=BIGINT_MAX)
    size_bytes: int | None = Field(default=None, ge=0, le=BIGINT_MAX)
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] | None = None

class DatasetRegistration(DatasetMetadata):
    """Id to dataset"""
    dataset: Identifier

class DatasetIngestRequest(Contract):
    source_uri: str = Field(min_length=1, max_length=1024)
    format: DatasetFormat
    table_schema: dict[str, JsonValue] | None = Field(default=None, alias="schema")
    row_count: int | None = Field(default=None, ge=0, le=BIGINT_MAX)
    expected_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] | None = None

class DatasetReplicationRequest(Contract):
    """ For dplication across cluster """
    version: int = Field(ge=1)
    destination_uri: str = Field(min_length=1, max_length=1024)

class DatasetValidationRequest(Contract):
    version: int = Field(ge=1)

class DatasetVersion(Contract):
    version_id: UUID
    dataset: Identifier
    version: int = Field(gt=0)
    uri: str = Field(min_length=1, max_length=1024)
    format: DatasetFormat
    table_schema: dict[str, JsonValue] | None = Field(default=None, alias="schema")
    row_count: int | None = Field(default=None, ge=0, le=BIGINT_MAX)
    size_bytes: int | None = Field(default=None, ge=0, le=BIGINT_MAX)
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] | None = None
    manifest_verified: bool
    created_at: FiniteFloat = Field(gt=0)

class DatasetVersionDetail(DatasetVersion):
    manifest: dict[str, JsonValue] | None = None
    locations: list[str] = Field(max_length=256)
    lineage: list[DatasetVersion] = Field(max_length=100)
    producer_task_id: UUID | None = None

    @model_validator(mode="after")
    def manifest_state_matches(self) -> "DatasetVersionDetail":
        if self.manifest_verified != (self.manifest is not None): raise ValueError("Manifest verification state does not match the published manifest")
        if self.uri not in self.locations: raise ValueError("Dataset version locations must include its canonical URI")
        return self

class DatasetRow(Base):
    __tablename__ = "datasets"
    name: Mapped[str] = mapped_column(String(64), primary_key=True)
    deleted_at: Mapped[float | None] = mapped_column(Float)

# SQL table for mjmaingitaining datasets 
class DatasetVersionRow(Base):
    __tablename__ = "dataset_versions" # SQLAlchemy table name
    __table_args__ = (UniqueConstraint("dataset", "version"),)  # SQLAlchemy unique  constrfaint on dataset and version col
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    dataset: Mapped[str] = mapped_column(ForeignKey("datasets.name"), index=True)
    version: Mapped[int] = mapped_column(Integer)
    uri: Mapped[str] = mapped_column(String(1024))
    format: Mapped[str] = mapped_column(String(16))
    schema_json: Mapped[dict | None] = mapped_column(JSON)
    row_count: Mapped[int | None] = mapped_column(BigInteger)
    size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    sha256: Mapped[str | None] = mapped_column(String(64))
    manifest: Mapped[dict | None] = mapped_column(JSON)
    locations_json: Mapped[list] = mapped_column(JSON, default=list)
    producer_task_id: Mapped[str | None] = mapped_column(ForeignKey("tasks.id"), unique=True)
    created_at: Mapped[float] = mapped_column(Float)

class TaskInputRow(Base):
    __tablename__ = "task_inputs"
    task_id: Mapped[str] = mapped_column(ForeignKey("tasks.id"), primary_key=True)
    version_id: Mapped[str] = mapped_column(ForeignKey("dataset_versions.id"), primary_key=True, index=True)

def resolve_version(session: Session, ref: DatasetRef) -> DatasetVersionRow:
    dataset = session.get(DatasetRow, ref.dataset)
    if dataset is None or dataset.deleted_at is not None: raise Rejected(404, "DATASET_MISSING", "Dataset doesn't exist")
    version = session.scalar(select(DatasetVersionRow).where(DatasetVersionRow.dataset == ref.dataset, DatasetVersionRow.version == ref.version))
    if version is None: raise Rejected(404, "DATASET_VERSION_MISSING", f"Dataset version {ref.dataset}/{ref.version} does not exist")
    return version

def add_version(session: Session, dataset: str, metadata: DatasetMetadata, *,producer_task_id: str | None = None, manifest: dict | None = None) -> DatasetVersionRow:
    if session.get(DatasetRow, dataset) is None:
        session.add(DatasetRow(name=dataset))
        session.flush()
    curr = session.scalar(select(func.max(DatasetVersionRow.version)).where(DatasetVersionRow.dataset == dataset)) # get current version number for dataset
    version = DatasetVersionRow(id=str(uuid4()), dataset=dataset, version=(curr or 0) + 1,**metadata.model_dump(by_alias=True), manifest=manifest, locations_json=[metadata.uri],producer_task_id=producer_task_id, created_at=time.time())
    session.add(version)
    return version

def describe_version(version: DatasetVersionRow) -> dict:
    return DatasetVersion(version_id=version.id, dataset=version.dataset, version=version.version, uri=version.uri,format=version.format, schema=version.schema_json, row_count=version.row_count,size_bytes=version.size_bytes, sha256=version.sha256, manifest_verified=version.manifest is not None,created_at=version.created_at,).model_dump(mode="json", by_alias=True)

def version_lineage(session: Session, version: DatasetVersionRow) -> list[dict]:
    if version.producer_task_id is None: return []
    predecessors = session.scalars(select(DatasetVersionRow).join(TaskInputRow, TaskInputRow.version_id == DatasetVersionRow.id,).where(TaskInputRow.task_id == version.producer_task_id).order_by(DatasetVersionRow.dataset, DatasetVersionRow.version))
    return [describe_version(x) for x in predecessors]