import os
import re
import sys
import csv
import time
import threading
import psutil
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier

k = int(sys.argv[1])
WARMUP = "--warmup" in sys.argv

PARAMS = dict(
    numTrees=50,
    maxDepth=10,
    minInstancesPerNode=10,
    featureSubsetStrategy="sqrt",
    seed=42
)

def measure(fn):
    proc, peak, stop = psutil.Process(), [0], [False]
    def sample():
        while not stop[0]:
            try:
                rss = proc.memory_info().rss + sum(c.memory_info().rss for c in proc.children(recursive=True))
                peak[0] = max(peak[0], rss)
            except Exception:
                pass
            time.sleep(0.1)
    th = threading.Thread(target=sample, daemon=True)
    th.start()
    t0 = time.perf_counter()
    out = fn()
    dt = time.perf_counter() - t0
    stop[0] = True
    th.join(timeout=0.5)
    return dt, peak[0] / 1e6, out

spark = (
    SparkSession.builder
    .master("local[*]")
    .appName(f"bench-spark-{k}x")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.driver.memory", "6g")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

def load_and_cache():
    sdf = spark.read.parquet("data/processed/train.parquet")
    for c in sdf.columns:
        clean_c = re.sub(r"[^0-9a-zA-Z_]", "_", c)
        if clean_c != c:
            sdf = sdf.withColumnRenamed(c, clean_c)
    if k > 1:
        sdf = sdf.crossJoin(spark.range(k)).drop("id").coalesce(8)
    feat_cols = [c for c in sdf.columns if c != "y"]
    assembler = VectorAssembler(inputCols=feat_cols, outputCol="features")
    vec = assembler.transform(sdf).select("features", F.col("y").cast("int").alias("label")).cache()
    n_rows = vec.count()
    return vec, n_rows

t_load, mem_load, (train_vec, n_rows) = measure(load_and_cache)
t_fit, mem_fit, model = measure(lambda: RandomForestClassifier(featuresCol="features", labelCol="label", **PARAMS).fit(train_vec))
pred_df = train_vec.limit(min(100000, n_rows)).cache()
_ = pred_df.count()
t_pred, mem_pred, _ = measure(lambda: model.transform(pred_df).select("probability").count())

peak_mb = max(mem_load, mem_fit, mem_pred)
spark.stop()

if not WARMUP:
    os.makedirs("reports", exist_ok=True)
    file_exists = os.path.isfile("reports/bench.csv")
    with open("reports/bench.csv", "a", newline="") as f:
        w = csv.writer(f)
        if not file_exists:
            w.writerow(["engine", "k", "rows", "t_load", "t_fit", "t_pred", "peak_ram_mb"])
        w.writerow(["spark", k, n_rows, round(t_load, 4), round(t_fit, 4), round(t_pred, 4), round(peak_mb, 2)])
    print(f"[spark   | {k}x] rows={n_rows:,} | load={t_load:.2f}s | fit={t_fit:.2f}s | pred={t_pred:.2f}s | RAM={peak_mb:.1f}MB")
