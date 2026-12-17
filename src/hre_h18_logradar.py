"""Does radar noise passing through log10 explain the poor particle mean at 18 months?

Re-runs the probabilistic HRE rollout of hre_h18_eval.py with two propagation rules and reports how
often a radar draw is non-positive. "linear" adds Gaussian noise to linear backscatter, as in the
paper. "lognormal" draws radar backscatter from a log-normal law with the same mean and variance as
the HRE's Gaussian, so every draw stays positive. Optical targets keep Gaussian noise in both rules.
The variance factor is fitted on the 2021 validation chain and applied unchanged to the evaluation
chain, exactly as in hre_h18_eval.py. Nothing in that script is changed.
Usage: python -I hre_h18_logradar.py <master_panel.parquet> <hre_bundle.pt> <outdir> [--particles 256] [--seed 20261126]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hre_h18_eval as H  # noqa: E402
from hre_model import HRE  # noqa: E402

RADAR = [H.S.index(r) for r in H.R]


def rollout(hre, di, st, fo, static, idx, start, rule, P, rng, stats):
    n = len(idx)
    hist = {start + pd.DateOffset(months=k): np.broadcast_to(st[di[start + pd.DateOffset(months=k)], idx], (P, n, 6)).copy()
            for k in range(-12, 1)}
    for step in range(1, H.HORIZON + 1):
        date_t = start + pd.DateOffset(months=step - 1)
        X = H.features(hre, di, st, fo, static, idx, date_t, hist, P)
        c, v, _ = hre.predict(X)
        v = np.maximum(v, 1e-12)
        z = rng.standard_normal(c.shape)
        nxt = c + np.sqrt(v) * z
        stats["radar_draws"] += nxt[:, RADAR].size
        stats["radar_nonpositive_linear_rule"] += int((nxt[:, RADAR] <= 0).sum())
        if rule == "lognormal":
            cr = np.maximum(c[:, RADAR], 1e-8)
            s2 = np.log1p(v[:, RADAR] / cr ** 2)
            nxt[:, RADAR] = cr * np.exp(np.sqrt(s2) * z[:, RADAR] - s2 / 2)
        hist[date_t + pd.DateOffset(months=1)] = nxt.reshape(P, n, 6)
    return hist[start + pd.DateOffset(months=H.HORIZON)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("panel"); ap.add_argument("bundle"); ap.add_argument("outdir")
    ap.add_argument("--particles", type=int, default=256); ap.add_argument("--seed", type=int, default=20261126)
    a = ap.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    hre = HRE(a.bundle)
    cells, di, st, fo, static = H.build_cube(a.panel)
    rows, report = [], {"particles": a.particles, "seed": a.seed}
    for rule in ("linear", "lognormal"):
        res, stats = {}, {"radar_draws": 0, "radar_nonpositive_linear_rule": 0}
        for split, start in (("validation", pd.Timestamp("2021-12-01")), ("evaluation", pd.Timestamp("2022-12-01"))):
            idx = H.finite_cells(di, st, fo, static, start)
            y = st[di[start + pd.DateOffset(months=H.HORIZON)], idx]
            rng = np.random.default_rng(a.seed + (0 if split == "validation" else 1))
            parts = rollout(hre, di, st, fo, static, idx, start, rule, a.particles, rng, stats)
            res[split] = dict(y=y, pm=parts.mean(0), pv=np.maximum(parts.var(0, ddof=1), 1e-12), cells=len(idx))
        scale = np.clip(np.mean((res["validation"]["y"] - res["validation"]["pm"]) ** 2 / res["validation"]["pv"], 0), 0.05, 100.0)
        report[rule] = {"h18_variance_scale": scale.round(4).tolist(),
                        "share_of_radar_gaussian_draws_nonpositive": stats["radar_nonpositive_linear_rule"] / stats["radar_draws"]}
        for split, r in res.items():
            nr = np.sqrt(np.mean((r["pm"] - r["y"]) ** 2, 0)) / hre.scale
            var = r["pv"] * scale; sd = np.sqrt(var); err = np.abs(r["y"] - r["pm"])
            nll = 0.5 * (np.log(2 * np.pi * var) + err ** 2 / var); cov = err <= H.Z95 * sd
            for j, s in enumerate([*H.S, "__macro__"]):
                rows.append(dict(rule=rule, split=split, target=s, nrmse=float(nr[j] if j < 6 else nr.mean()),
                                 coverage_95=float(cov[:, j].mean() if j < 6 else cov.mean(0).mean()),
                                 gaussian_nll=float(nll[:, j].mean() if j < 6 else nll.mean()), cells=r["cells"]))
    df = pd.DataFrame(rows); df.to_csv(out / "hre_h18_logradar.csv", index=False)
    (out / "hre_h18_logradar.json").write_text(json.dumps(report, indent=1))
    with pd.option_context("display.width", 200):
        print(df[df.split.eq("evaluation")].round(4).to_string(index=False))
        print(df[df.split.eq("validation") & df.target.eq("__macro__")].round(4).to_string(index=False))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
