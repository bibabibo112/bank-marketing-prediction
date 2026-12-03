import os
import sys
import csv
import time
import threading
import psutil
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

k = int(sys.argv[1])
WARMUP = "--warmup" in sys.argv

# Tham số đồng nhất giữa scikit-learn và Spark
PARAMS = dict(
    n_estimators=50,
    max_depth=10,
    min_samples_leaf=10,
    max_features="sqrt",
    n_jobs=-1,
    random_state=42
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

t_load, mem_load, (X, y) = measure(lambda: (
    lambda df: (df.drop(columns="y"), df["y"])
)(pd.concat([pd.read_parquet("data/processed/train.parquet")] * k, ignore_index=True)))

t_fit, mem_fit, m = measure(lambda: RandomForestClassifier(**PARAMS).fit(X, y))
X_pred = X.head(min(100000, len(X)))
t_pred, mem_pred, _ = measure(lambda: m.predict_proba(X_pred))

peak_mb = max(mem_load, mem_fit, mem_pred)

if not WARMUP:
    os.makedirs("reports", exist_ok=True)
    file_exists = os.path.isfile("reports/bench.csv")
    with open("reports/bench.csv", "a", newline="") as f:
        w = csv.writer(f)
        if not file_exists:
            w.writerow(["engine", "k", "rows", "t_load", "t_fit", "t_pred", "peak_ram_mb"])
        w.writerow(["sklearn", k, len(X), round(t_load, 4), round(t_fit, 4), round(t_pred, 4), round(peak_mb, 2)])
    print(f"[sklearn | {k}x] rows={len(X):,} | load={t_load:.2f}s | fit={t_fit:.2f}s | pred={t_pred:.2f}s | RAM={peak_mb:.1f}MB")
