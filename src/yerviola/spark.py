""" Spark workload submission for HDFS workload """
import argparse
import json
import os
import re
import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

from .storage import dataset_uri, local_path, under_root
from .spark_metrics import read_application_metrics
from .spark_planning import plan_spark_partitions
from .supervisor import run_driver, run_spark_scalar
from .workloads import DOCUMENT_PREPARE, DOCUMENT_SUMMARY, EMBEDDING_FINALIZE, SPARK_DATASET_OPERATIONS, TELEMETRY_AGGREGATE

OPERATION = TELEMETRY_AGGREGATE
DELTA_CAPABILITY = "spark_delta"
LOCAL_MASTER = re.compile(r"local(?:\[[1-9][0-9]?\])?$")

@dataclass(frozen=True)
class SparkWorkerSettings:
    spark_submit: str
    master: str
    driver: str
    input_root: str | None
    staging_root: str | None
    executor_cores: int
    executor_memory_mib: int
    driver_memory_mib: int
    delta_jars: tuple[Path, ...] = ()
    event_log_dir: str | None = None

    @classmethod
    def from_environment(cls):
        master = os.environ.get("YERVIOLA_SPARK_MASTER")
        if not master: return None
        bin = shutil.which("spark-submit")
        if not bin: raise ValueError("Spark workers require spark-submit on PATH")
        input = os.environ.get("YERVIOLA_SPARK_INPUT_ROOT")
        staging = os.environ.get("YERVIOLA_STAGING_ROOT")
        if bool(input) != bool(staging): raise ValueError("Set both Spark roots to enable dataset workloads")
        subprocess.run([bin, "--version"], check=True, stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL, timeout=30)
        if input and staging:
            input, staging = dataset_uri(input), dataset_uri(staging)
            for root in (input, staging):
                if root.startswith("file:"):
                    if not LOCAL_MASTER.fullmatch(master) or not local_path(root).is_dir(): raise ValueError("Local dataset dirs require local Spark ops and existing paths")
                else:
                    if shutil.which("hdfs") is None: raise ValueError("HDFS dataset workloads require hdfs on PATH")
                    subprocess.run(["hdfs", "dfs", "-test", "-d", root], check=True, timeout=15)
        log = os.environ.get("YERVIOLA_SPARK_EVENT_LOG_DIR")
        if log:
            log = dataset_uri(log)
            if log.startswith("file:"):
                if not LOCAL_MASTER.fullmatch(master) or not local_path(log).is_dir(): raise ValueError("Local Spark event logs require local master dir")
            else:
                if shutil.which("hdfs") is None: raise ValueError("HDFS Spark event logs require hdfs on PATH")
                subprocess.run(["hdfs", "dfs", "-test", "-d", log], check=True, timeout=15)
        return cls(bin, master, os.environ["YERVIOLA_SPARK_DRIVER_HOST"], input, staging,int(os.environ.get("YERVIOLA_SPARK_EXECUTOR_CORES", "2")),int(os.environ.get("YERVIOLA_SPARK_EXECUTOR_MEMORY_MIB", "1024")),int(os.environ.get("YERVIOLA_SPARK_DRIVER_MEMORY_MIB", "768")),tuple(Path(jar) for jar in os.environ.get("YERVIOLA_DELTA_JARS", "").split(",") if jar),log)

    def aggregate(self, source: str, job: UUID, attempt: UUID, output_format: str = "parquet",should_cancel: Callable[[], bool] | None = None,worker_lock: int | None = None, *, log_sink: Callable[[bytes], None] | None = None,operation: str = TELEMETRY_AGGREGATE,chunk_words: int = 120, overlap_words: int = 20, input_format: str = "jsonl",timeout_seconds: int = 3600,input_manifest: dict | None = None) -> tuple[str, str, dict | None]:
        if self.input_root is None or self.staging_root is None: raise ValueError("Spark roots not configured on this worker")
        staged_input = operation in {DOCUMENT_SUMMARY, EMBEDDING_FINALIZE} and under_root(source, self.staging_root)
        if not staged_input and not under_root(source, self.input_root): raise ValueError("Input is outside the configured Spark root")
        partitions = plan_spark_partitions(input_manifest, self.executor_cores)
        if log_sink: log_sink(("Spark partition plan: " + json.dumps(partitions, sort_keys=True) + "\n").encode())
        cmd = build_submission(spark_submit=self.spark_submit, master=self.master, driver_host=self.driver,src=source, staging_root=self.staging_root, job_id=job, attempt_id=attempt,executor_cores=self.executor_cores, executor_memory_mib=self.executor_memory_mib,driver_memory_mib=self.driver_memory_mib, output_format=output_format, delta_jars=self.delta_jars,operation=operation, chunk_words=chunk_words, overlap_words=overlap_words, input_format=input_format,event_log_dir=self.event_log_dir, shuffle_partitions=partitions["shuffle_partitions"])
        id = run_driver(cmd, timeout=timeout_seconds, should_cancel=should_cancel,worker_lock=worker_lock, log_sink=log_sink)
        return cmd[-1], id, self._event_metrics(id, log_sink)

    def monte_carlo(self, samples: int, seed: int, cores: int, should_cancel: Callable[[], bool] | None = None,worker_lock: int | None = None,log_sink: Callable[[bytes], None] | None = None,timeout_seconds: int = 3600) -> tuple[str, float, dict | None]:
        cores = min(cores, self.executor_cores)
        cmd = spark_command(spark_submit=self.spark_submit, master=self.master, driver_host=self.driver,executor_cores=cores, executor_memory_mib=self.executor_memory_mib,driver_memory_mib=self.driver_memory_mib, event_log_dir=self.event_log_dir)
        script = Path(__file__).with_name("spark_numerics.py")
        cmd.extend((str(script), "--samples", str(samples), "--seed", str(seed), "--partitions", str(cores)))
        id, val = run_spark_scalar(cmd, timeout=timeout_seconds, should_cancel=should_cancel,worker_lock=worker_lock, log_sink=log_sink)
        return id, val, self._event_metrics(id, log_sink)

    def _event_metrics(self, application_id: str, log_sink: Callable[[bytes], None] | None) -> dict | None:
        if not self.event_log_dir: return None
        try: return read_application_metrics(self.event_log_dir, application_id)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            if log_sink: log_sink(f"Spark event metrics unavailable ({type(exc).__name__})\n".encode())
            return None

def spark_command(*, spark_submit: str, master: str, driver_host: str,executor_cores: int, executor_memory_mib: int, driver_memory_mib: int,driver_port: int | None = None, block_manager_port: int | None = None,event_log_dir: str | None = None, shuffle_partitions: int = 32) -> list[str]:
    spark_master = urlsplit(master)
    if not LOCAL_MASTER.fullmatch(master) and ( spark_master.scheme != "spark" or not spark_master.hostname or not spark_master.port or spark_master.username or spark_master.password or spark_master.path or spark_master.query or spark_master.fragment): raise ValueError("Use spark://HOST:PORT or a bounded local[N] master")
    if min(executor_cores, executor_memory_mib, driver_memory_mib) <= 0: raise ValueError("Spark resource limits must be > 0")
    if type(shuffle_partitions) is not int or not 1 <= shuffle_partitions <= 2_000: raise ValueError("Spark shuffle partitions must be in [1,2000]")
    if not re.fullmatch(r"[A-Za-z0-9.:-]+", driver_host): raise ValueError("Provide a valid driver host name or IP address")
    cmd = [spark_submit, "--master", master, "--deploy-mode", "client","--total-executor-cores", str(executor_cores),"--executor-memory", f"{executor_memory_mib}m","--driver-memory", f"{driver_memory_mib}m","--conf", f"spark.driver.host={driver_host}","--conf", "spark.task.maxFailures=4","--conf", "spark.stage.maxConsecutiveAttempts=4","--conf", "spark.sql.adaptive.enabled=true","--conf", f"spark.sql.shuffle.partitions={shuffle_partitions}","--conf", "spark.sql.files.maxPartitionBytes=67108864"]
    for key, port in (("spark.driver.port", driver_port), ("spark.blockManager.port", block_manager_port)):
        if port is not None:
            if not 1 <= port <= 65535: raise ValueError(f"Port out of range for {key}")
            cmd.extend(("--conf", f"{key}={port}"))
    if event_log_dir is not None:
        log = dataset_uri(event_log_dir)
        if log.startswith("file:") and not LOCAL_MASTER.fullmatch(master): raise ValueError("Local Spark event logs require local master")
        cmd.extend(("--conf", "spark.eventLog.enabled=true", "--conf",f"spark.eventLog.dir={log}", "--conf", "spark.eventLog.compress=false"))
    return cmd

def build_submission(*, spark_submit: str, master: str, driver_host: str,src: str, staging_root: str, job_id: UUID, attempt_id: UUID,executor_cores: int, executor_memory_mib: int, driver_memory_mib: int,driver_port: int | None = None, block_manager_port: int | None = None,output_format: str = "parquet", delta_jars: Sequence[Path] = (),operation: str = TELEMETRY_AGGREGATE, chunk_words: int = 120,overlap_words: int = 20, input_format: str = "jsonl",event_log_dir: str | None = None, shuffle_partitions: int = 32) -> list[str]:
    src = dataset_uri(src)
    staging = dataset_uri(staging_root)
    output = dataset_uri(f"{staging}/{job_id}/{attempt_id}")
    if (src.startswith("file:") or output.startswith("file:")) and not LOCAL_MASTER.fullmatch(master): raise ValueError("Local dataset paths require a local master")
    cmd = spark_command(spark_submit=spark_submit, master=master, driver_host=driver_host, executor_cores=executor_cores,executor_memory_mib=executor_memory_mib, driver_memory_mib=driver_memory_mib,driver_port=driver_port, block_manager_port=block_manager_port, event_log_dir=event_log_dir,shuffle_partitions=shuffle_partitions)
    if output_format == "delta" or input_format == "delta":
        if not delta_jars or any(not path.is_file() or path.suffix != ".jar" for path in delta_jars): raise ValueError("Delta output requires local Spark Delta JARs")
        cmd.extend(("--jars", ",".join(path.resolve().as_uri() for path in delta_jars),"--conf", "spark.sql.extensions=io.delta.sql.DeltaSparkSessionExtension","--conf", "spark.sql.catalog.spark_catalog=org.apache.spark.sql.delta.catalog.DeltaCatalog",))
    if output_format not in {"parquet", "delta"}: raise ValueError("Unsupported Spark output format")
    if operation == DOCUMENT_PREPARE:
        if input_format != "jsonl": raise ValueError("Document preparation requires JSONL")
        if not 0 <= overlap_words < chunk_words <= 2048: raise ValueError("Invalid document chunk parameters")
        script = "spark_documents.py"
        options = ["--chunk-words", str(chunk_words), "--overlap-words", str(overlap_words)]
    elif operation == DOCUMENT_SUMMARY:
        if input_format not in {"parquet", "delta"}: raise ValueError("Document summary requires Parquet/Delta")
        script, options = "spark_documents.py", ["--input-format", input_format]
    elif operation == EMBEDDING_FINALIZE:
        if input_format != "parquet" or output_format != "delta": raise ValueError("Embeddings requires Parquet input and Delta output")
        script, options = "spark_documents.py", ["--input-format", input_format, "--publish-embeddings"]
    elif operation == TELEMETRY_AGGREGATE: script, options = "spark_telemetry.py", []
    else: raise ValueError("Unsupported Spark dataset operation")
    app = Path(__file__).with_name(script)
    return [*cmd, str(app), *options, "--input", src, "--format", output_format, "--output", output]

def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spark-submit", default="spark-submit")
    parser.add_argument("--master", required=True)
    parser.add_argument("--driver-host", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--staging-root", required=True)
    parser.add_argument("--job-id", type=UUID, required=True)
    parser.add_argument("--attempt-id", type=UUID, required=True)
    parser.add_argument("--executor-cores", type=int, required=True)
    parser.add_argument("--executor-memory-mib", type=int, required=True)
    parser.add_argument("--driver-memory-mib", type=int, required=True)
    parser.add_argument("--driver-port", type=int)
    parser.add_argument("--block-manager-port", type=int)
    parser.add_argument("--output-format", choices=("parquet", "delta"), default="parquet")
    parser.add_argument("--input-format", choices=("jsonl", "parquet", "delta"), default="jsonl")
    parser.add_argument("--operation", choices=sorted(SPARK_DATASET_OPERATIONS), default=TELEMETRY_AGGREGATE)
    parser.add_argument("--chunk-words", type=int, default=120)
    parser.add_argument("--overlap-words", type=int, default=20)
    parser.add_argument("--delta-jars", type=Path, nargs="+", default=())
    parser.add_argument("--event-log-dir")
    parser.add_argument("--dry-run", action="store_true")
    arguments = vars(parser.parse_args(argv))
    simulate = arguments.pop("dry_run")
    try:
        command = build_submission(**arguments)
        if simulate:
            print(json.dumps(command, indent=2))
            return
        subprocess.run(command, check=True)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc: parser.exit(1, f"Spark submission: {exc}\n")

if __name__ == "__main__": main()