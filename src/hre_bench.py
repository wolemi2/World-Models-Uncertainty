"""Latency and memory of one HRE planning step on CPU and, where available, Apple GPU (MPS) or CUDA.

One planning step scores 343 sequences on 512 particles (the deployed planner) or 2,048 particles
(the uncertainty test). Each timing is the median of five runs after one warm-up, for all six targets
and all three ensemble members together, using the fitted weights in the bundle.
Usage: python -I hre_bench.py <hre_bundle.pt> <out.json>
"""
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hre_model import HRE  # noqa: E402


def sync(dev):
    if dev == "mps":
        torch.mps.synchronize()
    elif dev == "cuda":
        torch.cuda.synchronize()


def main(bundle, out):
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + (["cuda"] if torch.cuda.is_available() else [])
    rng = np.random.default_rng(0)
    res = {"machine": {"platform": platform.platform(), "processor": platform.processor(), "machine": platform.machine(),
                       "python": platform.python_version(), "torch": torch.__version__, "cpu_threads": torch.get_num_threads()},
           "timings": []}
    for dev in devices:
        hre = HRE(bundle, device=dev, batch=65536)
        for particles in (512, 2048):
            n = 343 * particles
            X = hre.xm + hre.xs * rng.standard_normal((n, len(hre.feats)))
            hre.predict(X[:4096]); sync(dev)
            rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            ts = []
            for _ in range(5):
                t0 = time.perf_counter(); hre.predict(X); sync(dev); ts.append(time.perf_counter() - t0)
            rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            unit = 1 if platform.system() == "Darwin" else 1024  # ru_maxrss is bytes on macOS, kB on Linux
            res["timings"].append({"device": dev, "particles": particles, "rows": n, "median_seconds": float(np.median(ts)),
                                   "extra_peak_rss_mb": round((rss1 - rss0) * unit / 2**20, 1)})
            print(res["timings"][-1], flush=True)
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
