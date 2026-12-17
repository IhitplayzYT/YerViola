"""Spark grouped telemetry and metrics """
import argparse
import json
import re
METADATA_NAME = "_YERVIOLA_OUTPUT.json"
PART_FILE = re.compile(r"part-[A-Za-z0-9_.-]+\.parquet")
DELTA_LOG = "_delta_log/00000000000000000000.json"
MAX_FILES = 4096

def describe_files(spark, output: str, output_format: str):
    jvm = spark.sparkContext._jvm
    hadoop = jvm.org.apache.hadoop
    root = hadoop.fs.Path(output)
    fs = root.getFileSystem(spark.sparkContext._jsc.hadoopConfiguration())
    files = {status.getPath().getName(): status for status in fs.listStatus(root) if status.isFile() and PART_FILE.fullmatch(status.getPath().getName())}
    if output_format == "delta": files[DELTA_LOG] = fs.getFileStatus(hadoop.fs.Path(root, DELTA_LOG))
    if len(files) > MAX_FILES: raise ValueError("Too many files for description")
    items = []
    for rel, status in sorted(files.items()):
        stream = fs.open(status.getPath())
        try: digest = jvm.org.apache.commons.codec.digest.DigestUtils.sha256Hex(stream)
        finally: stream.close()
        items.append({"path": rel, "size": status.getLen(), "sha256": digest})
    return fs, root, items

def write_dataset(spark, result, source: str, output: str, output_format: str):
    hadoop = spark.sparkContext._jvm.org.apache.hadoop
    reader = spark.read.format(output_format)
    result.write.mode("errorifexists").format(output_format).save(output)
    if output_format == "delta": reader = reader.option("versionAsOf", 0)
    stored = reader.load(output)
    fs, root, files = describe_files(spark, output, output_format)
    meta = {"application_id": spark.sparkContext.applicationId, "source": source, "format": output_format,"schema_json": stored.schema.jsonValue(), "row_count": stored.count(), "files": files}
    stream = fs.create(hadoop.fs.Path(root, METADATA_NAME), False)
    try: stream.write(bytearray(json.dumps(meta).encode()))
    finally: stream.close()
    return stored

# Write workload and events telemetry
def aggregate_telemetry(spark, source: str, output: str, output_format: str):
    from pyspark.sql import Window, functions as F, types as T
    schema = T.StructType([T.StructField("event_id", T.StringType()),T.StructField("node_id", T.StringType()),T.StructField("timestamp", T.StringType()),T.StructField("cpu_usage", T.DoubleType())])
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    data = spark.read.schema(schema).json(source)
    validated = data.withColumn("event_time", F.expr("try_cast(timestamp AS TIMESTAMP)")).filter(F.col("event_id").isNotNull() & F.col("node_id").isNotNull() & F.col("event_time").isNotNull() & F.col("cpu_usage").between(0, 100))
    by_event = Window.partitionBy("event_id").orderBy("event_time", "node_id", "cpu_usage")
    unique_events = validated.withColumn("event_rank", F.row_number().over(by_event)).filter(F.col("event_rank") == 1)
    result = unique_events.withColumn("event_date", F.to_date("event_time")).groupBy("node_id", "event_date").agg(F.avg("cpu_usage").alias("avg_cpu"), F.max("cpu_usage").alias("max_cpu"),F.count("*").alias("event_count"))
    return write_dataset(spark, result, source, output, output_format)

def main() -> None:
    from pyspark.sql import SparkSession
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--format", choices=("parquet", "delta"), default="parquet")
    args = parser.parse_args()
    spark = SparkSession.builder.appName("yerviola-telemetry-aggregate").getOrCreate()
    print(f"YERVIOLA_SPARK_APPLICATION_ID={spark.sparkContext.applicationId}", flush=True)
    try: aggregate_telemetry(spark, args.input, args.output, args.format)
    finally: spark.stop()

if __name__ == "__main__": main()
