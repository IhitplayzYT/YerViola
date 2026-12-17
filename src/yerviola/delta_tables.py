""" Delta Lake table ops for CoW Spark workloads """

import re
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlsplit

from .storage import dataset_uri

class DeltaTableManager:
    """Bounded version aware Delta reads and basic table mutations"""
    def __init__(self, spark: Any): self.spark = spark

    def read(self, path: str, *, version: int | None = None):
        if not isinstance(path, str) or not path.strip(): raise ValueError("Delta table path is required")
        reader = self.spark.read.format("delta")
        if version is not None:
            if type(version) is not int or version < 0: raise ValueError("Delta version >= 0")
            reader = reader.option("versionAsOf", version)
        return reader.load(path)

    def read_stream(self, path: str): return self.spark.readStream.format("delta").load(_stream_uri(path))

    def write_stream(self, frame: Any, path: str, *, checkpoint_location: str,available_now: bool = False, processing_time: str | None = None):
        """Start an append-only Delta stream with a caller-owned durable checkpoint."""
        path = _stream_uri(path)
        checkpoint = _stream_uri(checkpoint_location)
        if not getattr(frame, "isStreaming", False): raise ValueError("write_stream requires DataFrame")
        if type(available_now) is not bool or (available_now and processing_time is not None): raise ValueError("Choose either available_now or a processing_time trigger")
        if processing_time is not None and (not isinstance(processing_time, str)or not re.fullmatch(r"[1-9][0-9]{0,5} (?:milliseconds|seconds|minutes|hours)", processing_time)): raise ValueError("processing_time must be bounded Spark intervals")
        if _locations_overlap(path, checkpoint): raise ValueError("Delta output and stream checkpoint paths must be disjoint")
        writer = (frame.writeStream.format("delta").outputMode("append").option("checkpointLocation", checkpoint))
        if available_now: writer = writer.trigger(availableNow=True)
        elif processing_time is not None: writer = writer.trigger(processingTime=processing_time)
        return writer.start(path)

    def write(self, frame: Any, path: str, *, mode: str = "append") -> None:
        if not isinstance(path, str) or not path.strip(): raise ValueError("Delta table path is required")
        if mode not in {"append", "overwrite"}: raise ValueError("Delta write mode must be append/overwrite")
        frame.write.format("delta").mode(mode).save(path)

    def compact(self, src: str, dest: str, *, source_bytes: int,target_partition_bytes: int = 64 * 1024**2,max_partitions: int = 2000) -> int:
        """ Compact Delta snapshot and return partition count """
        src, dest = _stream_uri(src), _stream_uri(dest)
        if _locations_overlap(src, dest):
            raise ValueError("Compaction source and destination must be separate, non-nested paths")
        source_uri, destination_uri = urlsplit(src), urlsplit(dest)
        if source_uri.scheme != destination_uri.scheme or source_uri.netloc != destination_uri.netloc: raise ValueError("Compaction must stay on the same filesystem authority")
        if type(source_bytes) is not int or source_bytes < 0: raise ValueError("source_bytes must be >= 0")
        if type(target_partition_bytes) is not int or target_partition_bytes < 1: raise ValueError("target_partition_bytes must be > 0")
        if type(max_partitions) is not int or not 1 <= max_partitions <= 2000: raise ValueError("max_partitions must be from [1,2000]")
        try:
            path = self.spark._jvm.org.apache.hadoop.fs.Path(dest)
            fs = path.getFileSystem(self.spark._jsc.hadoopConfiguration())
            if fs.exists(path): raise FileExistsError("Dest already exists")
        except AttributeError as exc: raise RuntimeError("Spark session with Hadoop fs access is required") from exc
        requested = (source_bytes + target_partition_bytes - 1) // target_partition_bytes
        partitions = min(max_partitions, max(1, requested))
        frame = self.read(src)
        if getattr(frame, "isStreaming", False) is True: raise ValueError("Streaming Delta tables must be compacted")
        frame.coalesce(partitions).write.format("delta").mode("errorifexists").save(dest)
        return partitions

    def merge(self, frame: Any, path: str, *, keys: Sequence[str]) -> None:
        """Upsert using keys"""
        if not isinstance(path, str) or not path.strip(): raise ValueError("Delta table path is required")
        cols = list(frame.columns)
        key_list = list(keys)
        if (not key_list or len(key_list) > 16 or any(not isinstance(key, str) or key not in cols for key in key_list) or len(set(key_list)) != len(key_list)): raise ValueError("Keys must be 1–16 distinct source columns") # Due to spark sql limits
        cond = " AND ".join(f"target.`{key.replace('`', '``')}` = source.`{key.replace('`', '``')}`"for key in key_list)
        try: from delta.tables import DeltaTable
        except ImportError:
            table = self._jvm_table(path).alias("target")
            (table.merge(frame.alias("source")._jdf, self.spark._jvm.org.apache.spark.sql.functions.expr(cond)).whenMatched().updateAll().whenNotMatched().insertAll().execute())
        else:
            (DeltaTable.forPath(self.spark, path).alias("target").merge(frame.alias("source"), cond).whenMatchedUpdateAll().whenNotMatchedInsertAll().execute())

    def history(self, path: str, *, limit: int = 100) -> list[dict]:
        if not isinstance(path, str) or not path.strip(): raise ValueError("Delta table path is required")
        if type(limit) is not int or not 1 <= limit <= 1000: raise ValueError("Delta history limit must be [1,1000] ")
        try: from delta.tables import DeltaTable
        except ImportError:
            from pyspark.sql import DataFrame
            history_frame = DataFrame(self._jvm_table(path).history(limit), self.spark)
        else:
            history_frame = DeltaTable.forPath(self.spark, path).history(limit)
        return [row.asDict(recursive=True) for row in history_frame.collect()]

    def _jvm_table(self, path: str):
        try: return self.spark._jvm.io.delta.tables.DeltaTable.forPath(self.spark._jsparkSession, path)
        except AttributeError as exc: raise RuntimeError("Spark session with Delta Lake runtime is required") from exc

def _stream_uri(value: str) -> str:
    if not isinstance(value, str) or not value.strip(): raise ValueError("A non empty local file or HDFS URI is required")
    try: normalized = dataset_uri(value)
    except ValueError as exc: raise ValueError("Use an absolute file:// or hdfs:// URI") from exc
    parsed = urlsplit(normalized)
    if parsed.scheme not in {"file", "hdfs"}: raise ValueError("Use an absolute file:// or hdfs:/ URI ")
    return normalized

def _locations_overlap(left: str, right: str) -> bool:
    a, b = urlsplit(left), urlsplit(right)
    if a.scheme != b.scheme or a.netloc != b.netloc: return False
    a, b = a.path.rstrip("/"), b.path.rstrip("/")
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")