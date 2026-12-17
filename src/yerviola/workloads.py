"""Names shared by worker execution, scheduling and catalog publication."""

TELEMETRY_AGGREGATE = "groupby_aggregate"
DOCUMENT_PREPARE = "prepare_documents"
DOCUMENT_SUMMARY = "summarize_document_chunks"
DOCUMENT_EMBED = "embed_document_chunks"
EMBEDDING_FINALIZE = "publish_embeddings"
SPARK_DATASET_OPERATIONS = frozenset({TELEMETRY_AGGREGATE, DOCUMENT_PREPARE, DOCUMENT_SUMMARY, EMBEDDING_FINALIZE})
DATASET_OPERATIONS = SPARK_DATASET_OPERATIONS | {DOCUMENT_EMBED}
UPSTREAM_OPERATIONS = {
    DOCUMENT_SUMMARY: frozenset({DOCUMENT_PREPARE}),
    DOCUMENT_EMBED: frozenset({DOCUMENT_PREPARE}),
    EMBEDDING_FINALIZE: frozenset({DOCUMENT_EMBED}),
}

TELEMETRY_COLUMNS = (
    ("node_id", "string"), ("event_date", "date"), ("avg_cpu", "double"),
    ("max_cpu", "double"), ("event_count", "long"),
)
DOCUMENT_COLUMNS = (
    ("chunk_id", "string"), ("document_id", "string"), ("chunk_index", "integer"),
    ("text", "string"), ("word_count", "integer"),
)
DOCUMENT_SUMMARY_COLUMNS = (("document_id", "string"), ("chunk_count", "long"), ("total_words", "long"))
EMBEDDING_COLUMNS = (
    ("chunk_id", "string"), ("document_id", "string"), ("chunk_index", "integer"),
    ("embedding", "array<float>"), ("model_revision", "string"),
)
OUTPUT_SCHEMAS = {
    TELEMETRY_AGGREGATE: TELEMETRY_COLUMNS,
    DOCUMENT_PREPARE: DOCUMENT_COLUMNS,
    DOCUMENT_SUMMARY: DOCUMENT_SUMMARY_COLUMNS,
    DOCUMENT_EMBED: EMBEDDING_COLUMNS,
    EMBEDDING_FINALIZE: EMBEDDING_COLUMNS,
}
INPUT_FORMATS = {
    TELEMETRY_AGGREGATE: frozenset({"jsonl"}),
    DOCUMENT_PREPARE: frozenset({"jsonl"}),
    DOCUMENT_SUMMARY: frozenset({"parquet", "delta"}),
    DOCUMENT_EMBED: frozenset({"parquet", "delta"}),
    EMBEDDING_FINALIZE: frozenset({"parquet"}),
}
