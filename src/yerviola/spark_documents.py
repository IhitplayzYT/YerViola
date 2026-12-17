"""Prepare deterministic document chunks from a JSON Lines bronze dataset."""
import argparse
from yerviola.delta_tables import DeltaTableManager
from yerviola.spark_telemetry import write_dataset
from yerviola.workloads import EMBEDDING_COLUMNS
MAX_DOCUMENT_CHARACTERS = 1_000_000

def prepare_documents(spark, source: str, output: str, output_format: str, chunks: int, overlap: int):
    from pyspark.sql import functions as F, types as T
    schema = T.StructType([T.StructField("document_id", T.StringType()), T.StructField("text", T.StringType())])
    documents = spark.read.schema(schema).json(source)
    normalized = documents.select(
        F.trim("document_id").alias("document_id"),
        F.trim(F.regexp_replace("text", r"(?U)\s+", " ")).alias("document"),
    ).where(F.length("document_id").between(1, 256) & F.length("document").between(1, MAX_DOCUMENT_CHARACTERS))

    # Pick a deterministic text for conflicting rows sharing the same document identity,
    # then collapse repeated content by a stable canonical identity.
    uniq_ids = normalized.groupBy("document_id").agg(F.min("document").alias("document")) # dedup id
    uniq_doc = uniq_ids.groupBy("document").agg(F.min("document_id").alias("document_id")) # dedup doc
    words = uniq_doc.withColumn("words", F.split("document", " "))
    windows = words.select("document_id", "words", F.posexplode( # to get chunk_idx,chunk_start_idx
            F.sequence( F.lit(1), # st
                        F.greatest(F.lit(1), F.size("words") - F.lit(overlap)), # ed
                        F.lit(chunks - overlap) # step
                    )
                ).alias("chunk_index", "start")
            )
    chunks = windows.select("document_id", "chunk_index", F.slice("words",F.col("start"), F.lit(chunks)).alias("chunk"))
    result = chunks.select(
        F.sha2(F.to_json(F.struct("document_id", "chunk_index", "chunk")), 256).alias("chunk_id"),
        "document_id", 
        "chunk_index", 
        F.concat_ws(" ", "chunk").alias("text"),
        F.size("chunk").alias("word_count"),
    )
    return write_dataset(spark, result, source, output, output_format)

def summarize_document_chunks(spark, source: str, output: str, input_format: str, output_format: str):
    from pyspark.sql import functions as F
    chunks = DeltaTableManager(spark).read(source, version=0) if input_format == "delta" else spark.read.format(input_format).load(source)
    res = chunks.groupBy("document_id").agg(F.count("chunk_id").alias("chunk_count"), F.sum("word_count").alias("total_words"))
    return write_dataset(spark, res, source, output, output_format)

def publish_embeddings(spark, source: str, output: str): return write_dataset(spark,spark.read.parquet(source).select(*(name for name, _ in EMBEDDING_COLUMNS)), source, output, "delta")

def main() -> None:
    from pyspark.sql import SparkSession
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--format", choices=("parquet", "delta"), required=True)
    parser.add_argument("--chunk-words", type=int, default=120)
    parser.add_argument("--overlap-words", type=int, default=20)
    parser.add_argument("--input-format", choices=("jsonl", "parquet", "delta"), default="jsonl")
    parser.add_argument("--publish-embeddings", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.overlap_words < args.chunk_words <= 2048: parser.error("Require 0 <= overlap_words < chunk_words <= 2048")
    spark = SparkSession.builder.appName("yerviola-document-processing").getOrCreate()
    print(f"YERVIOLA_SPARK_APPLICATION_ID={spark.sparkContext.applicationId}", flush=True)
    try:
        if args.publish_embeddings: publish_embeddings(spark, args.input, args.output)
        elif args.input_format == "jsonl": prepare_documents(spark, args.input, args.output, args.format, args.chunk_words, args.overlap_words)
        else: summarize_document_chunks(spark, args.input, args.output, args.input_format, args.format)
    finally: spark.stop()

if __name__ == "__main__": main()
