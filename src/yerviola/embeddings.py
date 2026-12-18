"""PyTorch embeddings over local, versioned Parquet document chunks."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
import torch
from transformers import AutoModel, AutoTokenizer
from .accelerators import MIB
from .device import write_card
from .numerics import run_adaptive_batches
import pyarrow as pa
import pyarrow.parquet as pq

MODEL_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json","special_tokens_map.json", "vocab.txt", "added_tokens.json")
INPUT_COLUMNS = ["chunk_id", "document_id", "chunk_index", "text"]
MANIFEST_NAME = "_YERVIOLA_EMBEDDINGS.json"
PARTS_LIMIT = 4096

def file_digest(path: Path) -> str:
    with path.open("rb") as stream: return hashlib.file_digest(stream, "sha256").hexdigest()

def model_digest(model_dir: Path) -> str:
    files = {name: file_digest(model_dir / name) for name in MODEL_FILES if (model_dir / name).is_file()}
    if "config.json" not in files or "model.safetensors" not in files or len(files) < 3: raise ValueError("Expected local model with a safetensors weight file and tokenizer")
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()

class TorchEncoder:
    def __init__(self, model_dir: Path, *, device: str, token_limit: int, vram_budget: int | None, cpu_threads: int) -> None:
        self.torch = torch # Provide torch lib
        self.device = device
        self.token_limit = token_limit
        torch.set_num_threads(cpu_threads)
        if device == "cuda":
            if torch.cuda.device_count() != 1 or not vram_budget: raise ValueError("Select single CUDA GPU and reserved memory")
            free, tot = torch.cuda.mem_get_info()
            budget = min(vram_budget, free) - 128 * MIB
            if budget <= 0: raise torch.cuda.OutOfMemoryError("Reserved mem can't cover runtime context")
            torch.cuda.set_per_process_memory_fraction(budget / tot)
            torch.cuda.reset_peak_memory_stats()
        options = {"local_files_only": True, "trust_remote_code": False}
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, **options)
        self.model = AutoModel.from_pretrained(model_dir, use_safetensors=True, **options).eval().to(device)
        self.model_dimension = self.model.config.hidden_size
        self.token_limit = min(token_limit, getattr(self.model.config, "max_position_embeddings", token_limit))

    def encode(self, texts: list[str], *, batch_rows: int, batch_tokens: int) -> list[list[float]]:
        encoded = self.tokenizer([text[:65_536] for text in texts], truncation=True, max_length=self.token_limit)
        tokens = [{id: seq[idx] for id, seq in encoded.items()} for idx in range(len(texts))]
        vectors = []

        def evaluate(start: int, count: int) -> int:
            batch = tokens[start:start + count]
            padded_size = len(batch) * max(len(item["input_ids"]) for item in batch)
            if padded_size > batch_tokens: raise MemoryError("Batch size exceeds the padded token size")
            encoded = self.tokenizer.pad(batch, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                hidden = self.model(**encoded).last_hidden_state.float()
                mask = encoded["attention_mask"].unsqueeze(-1)
                mean = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
                res = self.torch.nn.functional.normalize(mean, dim=1).cpu()
                vectors.extend(res.tolist())
            return count
        run_adaptive_batches(len(texts), batch_rows, evaluate, memory_error=(MemoryError, self.torch.cuda.OutOfMemoryError),recover=self.torch.cuda.empty_cache if self.device == "cuda" else lambda: None)
        return vectors

    def peak_vram_bytes(self) -> int | None: return self.torch.cuda.max_memory_allocated() if self.device == "cuda" else None

def _write_part(source: Path, output: Path, encoder: TorchEncoder, *, revision: str, batch_rows: int, batch_tokens: int, maximum_bytes: int | None = None) -> int:
    schema = pa.schema([("chunk_id", pa.string()), ("document_id", pa.string()), ("chunk_index", pa.int32()),("embedding", pa.list_(pa.float32(), encoder.model_dimension)), ("model_revision", pa.string())])
    cnt = 0
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".vectors-", suffix=".parquet") as pending:
        # Write batches to temp file
        with pq.ParquetWriter(pending.name, schema) as writer:
            for batch in pq.ParquetFile(source).iter_batches(batch_size=batch_rows, columns=INPUT_COLUMNS, use_threads=False):
                content = batch.to_pydict()
                if any(not isinstance(text, str) or not text for text in content["text"]): raise ValueError("Embedding input includes an empty or non-text chunk")
                vectors = encoder.encode(content.pop("text"), batch_rows=batch_rows, batch_tokens=batch_tokens)
                table = pa.table({**content, "embedding": vectors, "model_revision": [revision] * len(vectors)},schema=schema)
                writer.write_table(table)
                cnt += len(vectors)
                if maximum_bytes is not None and Path(pending.name).stat().st_size > maximum_bytes: raise ValueError("Embedding output exceeds memory reserved")
        if maximum_bytes is not None and Path(pending.name).stat().st_size > maximum_bytes: raise ValueError("Embedding output exceeds memory reserved")
        try: output.hardlink_to(pending.name) # Link temp to output path
        except FileExistsError:
            if file_digest(output) != file_digest(Path(pending.name)): raise ValueError("Existing embedding differs from output") from None
    return cnt

def embed_directory(source: Path, output: Path, model_dir: Path, *, device: str = "cpu", batch_rows: int = 32,max_tokens: int = 256, batch_tokens: int = 8192, vram_budget: int | None = None, cpu_threads: int = 2,expected_revision: str | None = None, maximum_output_bytes: int | None = None) -> dict:
    if not 1 <= batch_rows <= 256 or not 1 <= max_tokens <= 512 or batch_tokens < max_tokens: raise ValueError("Rows have to be [1,256]. max tokens have to be [1,512] with max tokens being greater then batch")
    if not 1 <= cpu_threads <= 32:raise ValueError("CPU threads must be in [1,32]")
    if source.resolve() == output.resolve():raise ValueError("Source and output dirs must be different")
    inputs = sorted(source.glob("part-*.parquet"))
    if not inputs or len(inputs) > PARTS_LIMIT:raise ValueError(f"The source can contain only upto {PARTS_LIMIT} Parquet parts")
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    expected_names = {f"part-{index:06d}.parquet" for index in range(len(inputs))}
    if any(part.name not in expected_names for part in output.glob("part-*.parquet")):raise ValueError("Embedding output contains parts outside workload manifest")
    actual = model_digest(model_dir)
    if expected_revision is not None and actual != expected_revision:raise ValueError("Local embedding model does not match the assignment format")
    encoder = TorchEncoder(model_dir, device=device, token_limit=max_tokens, vram_budget=vram_budget,cpu_threads=cpu_threads)
    ident = {"version": 1, "model_revision": actual, "max_tokens": max_tokens, "device": device}
    parts = []
    output_bytes = 0
    for idx, part in enumerate(inputs):
        curr = output / f"part-{idx:06d}.parquet"
        logs = output / f".part-{idx:06d}.json"
        original = {"name": part.name, "sha256": file_digest(part)}
        if logs.exists():
            details = json.loads(logs.read_text(encoding="utf-8"))
            if (details["configuration"] != ident or details["input"] != original or not curr.is_file() or file_digest(curr) != details["output"]["sha256"]): raise ValueError("Existing checkpoint does not match inputs/outputs")
        else:
            rem = None if maximum_output_bytes is None else maximum_output_bytes - output_bytes
            rows = _write_part(part, curr, encoder, revision=actual, batch_rows=batch_rows,batch_tokens=batch_tokens, maximum_bytes=rem)
            details = {"configuration": ident, "input": original,"output": {"name": curr.name, "sha256": file_digest(curr), "rows": rows}}
            write_card(logs, details)
        parts.append(details["output"])
        output_bytes += curr.stat().st_size
        if maximum_output_bytes is not None and output_bytes > maximum_output_bytes:raise ValueError("Embedding output exceeds its scratch reservation")
    manifest = {**ident, "row_count": sum(part["rows"] for part in parts), "dimension": encoder.model_dimension,"parts": parts, "peak_vram_bytes": encoder.peak_vram_bytes()}
    write_card(output / MANIFEST_NAME, manifest)
    return manifest

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-rows", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--batch-tokens", type=int, default=8192)
    parser.add_argument("--vram-budget", type=int)
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(embed_directory(**vars(args)), indent=2))

if __name__ == "__main__": main()
