"""Debug: time py_power_map under the rayon pool size given by RAYON_NUM_THREADS."""
import os
import sys
import time

import numpy as np

import factorion_rs

rng = np.random.RandomState(0)
for batch in (1, 128, 2048):
    w = np.zeros((batch, 18, 18, 6), dtype=np.int64)
    w[..., 4] = 1
    w[..., 0] = np.where(rng.rand(batch, 18, 18) < 0.05, 37, 0)
    factorion_rs.py_power_map(w)
    n = 200 if batch < 2048 else 20
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        factorion_rs.py_power_map(w)
        ts.append(time.perf_counter() - t)
    ts = np.array(ts) * 1e3
    print(
        f"[dbg] RAYON={os.environ.get('RAYON_NUM_THREADS', 'default')} batch {batch}: "
        f"median {np.median(ts):.2f} ms mean {ts.mean():.2f} p99 {np.percentile(ts, 99):.2f} max {ts.max():.1f}",
        flush=True,
    )
sys.stdout.flush()
