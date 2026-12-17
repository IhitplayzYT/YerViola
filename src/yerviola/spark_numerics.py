"""Spark SQL Monte Carlo sampling workload for estimation of PI"""
import argparse
from yerviola.numerics import MASK, MIX_MULTIPLIERS, RADIUS_SQUARED

def spark_pi(spark, samples: int, seed: int, partitions: int) -> float:
    from pyspark.sql import functions as F
    def multiply_32(value, factor):
        # Split multiplication since spark signed ops overflow
        low = value.bitwiseAND(0xFFFF) * factor
        high = F.shiftleft(F.shiftright(value, 16) * (factor & 0xFFFF), 16)
        return (low + high).bitwiseAND(MASK)

    # Random sampling of coord
    def sample_coord(counter):
        val = counter.bitwiseAND(MASK)
        val = multiply_32(val.bitwiseXOR(F.shiftright(val, 16)), MIX_MULTIPLIERS[0])
        val = multiply_32(val.bitwiseXOR(F.shiftright(val, 15)), MIX_MULTIPLIERS[1])
        return F.shiftright(val.bitwiseXOR(F.shiftright(val, 16)), 8)

    population = spark.range(samples, numPartitions=partitions).select(sample_coord(2 * F.col("id") + seed).alias("x"),sample_coord(2 * F.col("id") + seed + 1).alias("y"))
    inside = (F.col("x") * F.col("x") + F.col("y") * F.col("y")) <= RADIUS_SQUARED
    # pi = 4 * points_inside / total_points
    return 4.0 * population.agg(F.count(F.when(inside, 1)).alias("hits")).first().hits / samples

def main() -> None:
    from pyspark.sql import SparkSession
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--partitions", type=int, required=True)
    args = parser.parse_args()
    if not 1 <= args.samples <= 20_000_000 or not 0 <= args.seed < 2**32 or args.partitions < 1: parser.error("Invalid numerical workload bounds")
    spark = SparkSession.builder.appName("yerviola-monte-carlo").getOrCreate()
    try:
        print(f"YERVIOLA_SPARK_APPLICATION_ID={spark.sparkContext.applicationId}", flush=True)
        estimate = spark_pi(spark, args.samples, args.seed, args.partitions)
        print(f"YERVIOLA_SPARK_VALUE={estimate}", flush=True)
    finally: spark.stop()

if __name__ == "__main__": main()
