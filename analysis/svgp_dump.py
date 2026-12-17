"""Replay the project's Q4 SVGP prediction (frozen final GP, gp_plus_process) and save per-row means and variances."""
import os, sys, json
from pathlib import Path
import numpy as np, pandas as pd, torch
root = Path(sys.argv[1]).resolve(); out = Path(sys.argv[2])
sys.path.insert(0, str(root)); os.environ["BSURE_PROJECT_ROOT"] = str(root)
import bsure_closure_common as C
seed = 20260817
C.configure(seed, 4); device = torch.device("cpu")
p22, p22args, ctx = C.load_full_ctx(root, device, threads=4, prediction_batch_size=4096)
repair, core, closure, addendum, paths, frame, base, full, states, forcing = C.load_modelling_stack(root, threads=4)
target_cols = [f"{s}_t1" for s in states]
usable = frame[full].notna().all(axis=1) & frame[target_cols].notna().all(axis=1) & frame.date_t1.dt.year.between(2018, 2025)
df = frame.loc[usable].copy()
Xb = df[base].to_numpy(float); Xh = df[full].to_numpy(float); y = df[target_cols].to_numpy(float)
adapter = ctx.make_adapter(mode="gp_plus_process", seed=seed)
dist = adapter.predict_distribution_matrices(Xb, Xh)
idx = closure.temporal_indices(frame, closure.TEMPORAL_FOLDS[2]); arr = closure.feature_arrays(frame, idx, base, full, states)
scales = np.std(arr["y_train"], axis=0, ddof=0)
np.savez_compressed(out, mean=dist["mean"], var=dist["total_var"], y=y, scales=scales, cell=df.cell_id.astype(str).to_numpy(),
                    date_t=df.date_t.to_numpy(), date_t1=df.date_t1.to_numpy(), states=np.array(states))
print("saved", len(df), states)
