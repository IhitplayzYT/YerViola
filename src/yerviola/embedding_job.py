""" Controller assigned embedding execution and artifact tarnsfer """
import json
import sys
from pathlib import Path
from uuid import UUID

from .artifacts import ExpectedFile, verify_output
from .embeddings import TorchEncoder, embed_directory, file_digest, model_digest
from .spark_telemetry import DELTA_LOG, METADATA_NAME, PART_FILE
from .storage import dataset_backend, dataset_uri, under_root
from .transfer import BlobCache, stage_verified, verify_file
from .workloads import DOCUMENT_EMBED, EMBEDDING_COLUMNS

def probe(request: dict) -> dict:
    import pyarrow
    path = Path(request["model_dir"])
    encoder = TorchEncoder(path, device=request["device"], token_limit=32,vram_budget=request.get("vram_budget"), cpu_threads=1)
    vectors = encoder.encode(["YerViola embedding readiness probe"], batch_rows=1, batch_tokens=32)
    return {"model_revision": model_digest(path), "dimension": len(vectors[0]), "arrow": pyarrow.__version__}

def _verified_copy(storage, source: str, expected: ExpectedFile, dest: Path | None) -> None:
    if dest is not None and dest.is_file():
        if verify_file(dest, expected): return
        raise ValueError(f"An existing file at {dest} differs from manifest")
    stage_verified(storage.chunks(f"{source}/{expected.path}"), expected, dest)

def scratch_path(workspace: Path, attempt_id: str) -> Path: return workspace.resolve() / ".yerviola-work" / "embedding-attempts" / str(UUID(attempt_id))

def _upload(storage, destination: str, local_files: list[Path]) -> None:
    storage.mkdir(destination)
    present = set(storage.paths(destination))
    for file in local_files:
        exp = ExpectedFile(path=file.name, size=max(1, file.stat().st_size), sha256=file_digest(file))
        uri = f"{destination}/{file.name}"
        if uri in present:
            if file.stat().st_size: _verified_copy(storage, destination, exp, None)
            continue
        storage.put(file, uri)

def run(request: dict) -> dict:
    staging = dataset_uri(request["staging_root"])
    src = dataset_uri(request["source"])
    if not under_root(src, staging): raise ValueError("Embedding input is outside the root")
    attempt_id = str(UUID(request["attempt_id"]))
    job_id = str(UUID(request["job_id"]))
    output = f"{staging}/{job_id}/{attempt_id}"
    marker = f"embed-{attempt_id}"
    revision = request["model_revision"]
    storage = dataset_backend(staging)
    storage.mkdir(output)
    if f"{output}/{METADATA_NAME}" in set(storage.paths(output)):
        verify_output(output, output, source=src, output_format="parquet", application_id=marker,operation=DOCUMENT_EMBED, storage=storage, model_revision=revision)
        return {"artifact": {"uri": output, "application_id": marker}}
    manifest = request["input_manifest"]
    if manifest.get("manifest_version") != 1: raise ValueError("Unrecognized input manifest")
    expected = [ExpectedFile.model_validate(file) for file in manifest["files"]]
    if len({file.path for file in expected}) != len(expected): raise ValueError("The input manifest has repeated paths")
    downloaded = sum(file.size for file in expected if PART_FILE.fullmatch(file.path))
    disk_budget = request["disk_bytes"] - downloaded
    if disk_budget <= 0: raise ValueError("Reserved memory budget can't fit input parts")
    ws = Path(request["workspace"])
    scratch = scratch_path(ws, attempt_id)
    if scratch.exists() and (scratch.is_symlink() or not (scratch / ".owned").is_file()): raise ValueError("Unrecognized embedding workspace")
    scratch.mkdir(mode=0o700, parents=True, exist_ok=True)
    (scratch / ".owned").write_text(attempt_id)
    inputs, vectors = scratch / "input", scratch / "vectors"
    inputs.mkdir(mode=0o700, parents=True, exist_ok=True)
    cache = BlobCache(ws / ".yerviola-work" / "cache", request["cache_bytes"]) if request.get("cache_bytes") else None
    cache_hit_bytes = 0
    transfer_bytes = 0
    for file in expected:
        if PART_FILE.fullmatch(file.path):
            dest = inputs / file.path
            if cache is not None and not dest.exists():
                hit = cache.materialize(file, dest, lambda: storage.chunks(f"{src}/{file.path}"))
                if hit: cache_hit_bytes += file.size
                else: transfer_bytes += file.size
            else:
                if not dest.exists(): transfer_bytes += file.size
                _verified_copy(storage, src, file, dest)
        elif file.path == DELTA_LOG:
            _verified_copy(storage, src, file, None)
            transfer_bytes += file.size
        else: raise ValueError("Unrecognized input manifest file")
    res = embed_directory(inputs, vectors, Path(request["model_dir"]), device=request["device"],batch_rows=request["batch_rows"], max_tokens=request["max_tokens"], batch_tokens=request["batch_tokens"],vram_budget=request.get("vram_budget"), cpu_threads=min(32, request["cpu_cores"]),expected_revision=revision, maximum_output_bytes=disk_budget)
    files = []
    for item in res["parts"]:
        path = vectors / item["name"]
        files.append({"path": path.name, "size": path.stat().st_size, "sha256": item["sha256"]})
    schema = []
    for name, dtype in EMBEDDING_COLUMNS:
        shape = {"type": "array", "elementType": "float", "containsNull": False} if name == "embedding" else dtype
        schema.append({"name": name, "type": shape, "nullable": False})
    (vectors / METADATA_NAME).write_text(json.dumps({"source": src, "format": "parquet", "application_id": marker,"schema_json": {"type": "struct", "fields": schema}, "row_count": res["row_count"],"files": files, "model_revision": revision}), encoding="utf-8")
    (vectors / "_SUCCESS").touch()
    _upload(storage, output, [*(vectors / item["path"] for item in files), vectors / "_SUCCESS", vectors / METADATA_NAME])
    return {"artifact": {"uri": output, "application_id": marker}, "execution_metrics": {"transfer_bytes": transfer_bytes, "cache_hit_bytes": cache_hit_bytes, "rows": res["row_count"], "peak_vram_bytes": res["peak_vram_bytes"]}}

def main() -> None:
    import subprocess
    import torch
    request = json.load(sys.stdin)
    try: response = probe(request) if request.get("probe") else run(request)
    except torch.cuda.OutOfMemoryError: response = {"error": "CUDA is out of memory after reducing the embedding batch", "failure_kind": "gpu_oom"}
    except (OSError, subprocess.SubprocessError): response = {"error": "Embedding storage I/O failed"}
    except (KeyError, ValueError) as exc: response = {"error": str(exc)[:240] or "Invalid embedding assignment", "failure_kind": "permanent"}
    print(json.dumps(response, allow_nan=False))

if __name__ == "__main__": main()