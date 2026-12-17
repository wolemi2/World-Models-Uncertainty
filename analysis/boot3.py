"""Paired cell-bootstrap differences in NLL and 95% coverage (2023), HRE minus MLP ensemble and HRE minus SVGP.
Same cell weights as boot2.py (seed 0, 2,000 resamples). Usage: python boot3.py preds_all.npz out.csv"""
import numpy as np, pandas as pd, sys
z = np.load(sys.argv[1], allow_pickle=True)
Y = z["Y"]; cell = z["cell"]
cells, ci = np.unique(cell, return_inverse=True); C = len(cells)
B = 2000; rng = np.random.default_rng(0)
W = np.vstack([np.ones(C), rng.multinomial(C, np.ones(C) / C, size=B).astype(float)])
m = z["mask_year_2023"]; N = W @ np.bincount(ci[m], minlength=C).astype(float)
def agg(v): return np.stack([np.bincount(ci[m], weights=v[m, j], minlength=C) for j in range(v.shape[1])], 1)
res = {}
for mod in ("mlp_ensemble", "svgp", "hre"):
    e = Y - z["mu_" + mod]; v = z["var_" + mod]
    res[(mod, "nll")] = ((W @ agg(0.5 * (np.log(2 * np.pi * v) + e ** 2 / v))) / N[:, None]).mean(1)
    res[(mod, "cov")] = ((W @ agg((np.abs(e) <= 1.959964 * np.sqrt(v)).astype(float))) / N[:, None]).mean(1)
def ci_(x): lo, hi = np.percentile(x[1:], [2.5, 97.5]); return x[0], lo, hi
rows = [(mod, met, *ci_(res[(mod, met)])) for mod in ("mlp_ensemble", "svgp", "hre") for met in ("nll", "cov")]
rows += [(f"hre-{o}", met, *ci_(res[("hre", met)] - res[(o, met)])) for o in ("mlp_ensemble", "svgp") for met in ("nll", "cov")]
df = pd.DataFrame(rows, columns=["model", "metric", "est", "lo", "hi"]); df.to_csv(sys.argv[2], index=False)
print(df.round(4).to_string())
