"""Matched-cost benchmark: the project's fitted SVGP world model (both roles, six targets, three seeds,
gp_plus_process adapter as used by the planner) predicting one planning step at 512 and 2,048 particles.
Usage: python gp_bench.py <project folder> <out.json> [threads]"""
import os, sys, json, time, platform, resource
from pathlib import Path
import numpy as np, torch
root = Path(sys.argv[1]).resolve(); out = Path(sys.argv[2]); thr = int(sys.argv[3]) if len(sys.argv) > 3 else 4
sys.path.insert(0, str(root)); os.environ["BSURE_PROJECT_ROOT"] = str(root)
import bsure_closure_common as C
C.configure(20260817, thr); torch.set_num_threads(thr)
p22, _, ctx = C.load_full_ctx(root, torch.device("cpu"), threads=thr, prediction_batch_size=16384)
repair, core, closure, addendum, paths, frame, base, full, states, forcing = C.load_modelling_stack(root, threads=thr)
tc = [f"{s}_t1" for s in states]
ok = frame[full].notna().all(axis=1) & frame[tc].notna().all(axis=1)
df = frame.loc[ok]
Xb_all = df[base].to_numpy(float); Xh_all = df[full].to_numpy(float)
adapter = ctx.make_adapter(mode="gp_plus_process", seed=20260817)
rng = np.random.default_rng(0)
res = {"machine": {"platform": platform.platform(), "torch": torch.__version__, "threads": torch.get_num_threads()}, "timings": []}
adapter.predict_distribution_matrices(Xb_all[:4096], Xh_all[:4096])
for particles in (512, 2048):
    n = 343 * particles
    idx = rng.integers(0, len(df), n)
    Xb, Xh = Xb_all[idx], Xh_all[idx]
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss; ts = []
    for _ in range(3):
        t0 = time.perf_counter(); adapter.predict_distribution_matrices(Xb, Xh); ts.append(time.perf_counter() - t0)
    rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    res["timings"].append({"model": "svgp_adapter", "particles": particles, "rows": n, "median_seconds": float(np.median(ts)),
                           "all_seconds": ts, "extra_peak_rss_mb": round((rss1 - rss0) / 1024, 1)})
    print(res["timings"][-1], flush=True)
out.write_text(json.dumps(res, indent=1))
