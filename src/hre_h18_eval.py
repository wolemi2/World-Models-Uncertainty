"""Recursive 18-month forecast of the HRE, following the project's H18 qualification procedure.

Origins 2021-12-01 (validation chain) and 2022-12-01 (evaluation chain), 18 monthly steps. Forcing is
observed, and predicted states replace observations in the lag window after the origin. The cohort rule
is the project's finite_scenario_cells: every observed state month that the lag window reads, all
forcing months, the target month and the static inputs must be finite. NRMSE uses the fold-2 training
scale. The probabilistic HRE propagates particles with independent normal draws per target, and an
18-month variance factor fitted on the validation chain is applied unchanged to the evaluation chain.

Persistence is model-free, so its NRMSE must match the project's value; this checks the cohort and scale.
Usage: python -I hre_h18_eval.py <master_panel.parquet> <hre_bundle.pt> <project_h18_metrics.csv> <outdir>
       [--particles 256] [--device cpu|mps] [--seed 20261126]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hre_model import HRE  # noqa: E402

S = ["ndvi", "ndwi", "vv_asc_linear", "vh_asc_linear", "vv_desc_linear", "vh_desc_linear"]
F = ["rainfall_mm", "temperature_c"]
C = ["peat_depth_cm", "bare_peat_fraction", "drainage_fraction", "slope_deg", "elevation_m"]
R = ["vv_asc_linear", "vh_asc_linear", "vv_desc_linear", "vh_desc_linear"]
LAGS = (1, 3, 6, 12)
HORIZON = 18
Z95 = 1.959963984540054


def build_cube(panel):
    p = pd.read_parquet(panel, columns=["cell_id", "date", *S, *F, *C, "s2_usable", "s1_available_asc", "s1_available_desc"])
    p["cell_id"] = p.cell_id.astype(str); p["date"] = pd.to_datetime(p.date)
    usable = p.s2_usable.astype(bool) & p.s1_available_asc.astype(bool) & p.s1_available_desc.astype(bool)
    p.loc[~usable, S] = np.nan
    cells = np.array(sorted(p.cell_id.unique())); dates = sorted(p.date.unique())
    ci = {c: i for i, c in enumerate(cells)}; di = {pd.Timestamp(d): i for i, d in enumerate(dates)}
    st = np.full((len(dates), len(cells), 6), np.nan); fo = np.full((len(dates), len(cells), 2), np.nan)
    a, b = p.date.map(lambda x: di[pd.Timestamp(x)]).to_numpy(), p.cell_id.map(ci).to_numpy()
    st[a, b] = p[S].to_numpy(float); fo[a, b] = p[F].to_numpy(float)
    static = p.drop_duplicates("cell_id").set_index("cell_id").reindex(cells)[C].to_numpy(float)
    return cells, di, st, fo, static


def finite_cells(di, st, fo, static, start):
    off = lambda k: di[start + pd.DateOffset(months=k)]
    need_s, need_f = {0}, set()
    for step in range(HORIZON):
        need_f.add(step)
        for lag in LAGS:
            if step - lag <= 0:
                need_s.add(step - lag)
            need_f.add(step - lag)
    m = np.ones(st.shape[1], bool)
    for k in need_s:
        m &= np.isfinite(st[off(k)]).all(1)
    for k in need_f:
        m &= np.isfinite(fo[off(k)]).all(1)
    m &= np.isfinite(st[off(HORIZON)]).all(1) & np.isfinite(static).all(1)
    return np.flatnonzero(m)


def features(hre, di, st, fo, static, idx, date_t, hist, P):
    n = len(idx); v = {}
    cur = hist[date_t]
    for j, s in enumerate(S):
        v[s] = cur[:, :, j]
    f_now = fo[di[date_t], idx]
    for j, f in enumerate(F):
        v[f] = np.broadcast_to(f_now[:, j], (P, n))
    for j, c in enumerate(C):
        v[c] = np.broadcast_to(static[idx, j], (P, n))
    tm = (date_t + pd.DateOffset(months=1)).month
    v["target_month_sin"] = np.full((P, n), np.sin(2 * np.pi * tm / 12.0))
    v["target_month_cos"] = np.full((P, n), np.cos(2 * np.pi * tm / 12.0))
    for lag in LAGS:
        ld = date_t - pd.DateOffset(months=lag)
        ls = hist[ld] if ld in hist else np.broadcast_to(st[di[ld], idx], (P, n, 6))
        for j, s in enumerate(S):
            v[f"{s}_lag{lag}"] = ls[:, :, j]
        lf = fo[di[ld], idx]
        for j, f in enumerate(F):
            v[f"{f}_lag{lag}"] = np.broadcast_to(lf[:, j], (P, n))
    for r in R:
        for suf in ["", *[f"_lag{l}" for l in LAGS]]:
            v[f"{r.replace('_linear', '_log10')}{suf}"] = np.log10(np.maximum(v[f"{r}{suf}"], 1e-8))
    m = date_t.month
    mu_r, sd_r = hre.clim["rain_log"][m]; mu_t, sd_t = hre.clim["temperature_c"][m]
    v["rain_z"] = (np.log1p(np.clip(v["rainfall_mm"], 0, None)) - mu_r) / sd_r
    v["temp_z"] = (v["temperature_c"] - mu_t) / sd_t
    X = np.column_stack([np.broadcast_to(v[f], (P, n)).reshape(-1) for f in hre.feats])
    if not np.isfinite(X).all():
        raise RuntimeError(f"non-finite recursive input at {date_t.date()}")
    return X


def rollout(hre, di, st, fo, static, idx, start, mode, P, rng):
    n = len(idx)
    hist = {start + pd.DateOffset(months=k): np.broadcast_to(st[di[start + pd.DateOffset(months=k)], idx], (P, n, 6)).copy()
            for k in range(-12, 1)}
    for step in range(1, HORIZON + 1):
        date_t = start + pd.DateOffset(months=step - 1)
        X = features(hre, di, st, fo, static, idx, date_t, hist, P)
        if mode == "persistence":
            nxt = hist[date_t].reshape(-1, 6)
        elif mode == "ridge":
            Xz = (np.where(np.isnan(X), hre.med, X) - hre.xm) / hre.xs
            nxt = np.c_[Xz, np.ones(len(Xz))] @ hre.W
        else:
            c, v, _ = hre.predict(X)
            nxt = c if mode == "mean" else c + np.sqrt(np.maximum(v, 1e-12)) * rng.standard_normal(c.shape)
        hist[date_t + pd.DateOffset(months=1)] = nxt.reshape(P, n, 6)
    return hist[start + pd.DateOffset(months=HORIZON)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("panel"); ap.add_argument("bundle"); ap.add_argument("project_h18"); ap.add_argument("outdir")
    ap.add_argument("--particles", type=int, default=256); ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=20261126)
    a = ap.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    hre = HRE(a.bundle, device=a.device)
    cells, di, st, fo, static = build_cube(a.panel)
    res, rows = {}, []
    for split, start in (("validation", pd.Timestamp("2021-12-01")), ("evaluation", pd.Timestamp("2022-12-01"))):
        idx = finite_cells(di, st, fo, static, start)
        y = st[di[start + pd.DateOffset(months=HORIZON)], idx]
        rng = np.random.default_rng(a.seed + (0 if split == "validation" else 1))
        pers = rollout(hre, di, st, fo, static, idx, start, "persistence", 1, rng)[0]
        ridge = rollout(hre, di, st, fo, static, idx, start, "ridge", 1, rng)[0]
        mean = rollout(hre, di, st, fo, static, idx, start, "mean", 1, rng)[0]
        parts = rollout(hre, di, st, fo, static, idx, start, "prob", a.particles, rng)
        res[split] = dict(cells=len(idx), y=y, pers=pers, ridge=ridge, mean=mean, pm=parts.mean(0), pv=np.maximum(parts.var(0, ddof=1), 1e-12))
        print(split, "cells", len(idx), f"{time.time() - t0:.1f}s", flush=True)
    v = res["validation"]
    h18_scale = np.clip(np.mean((v["y"] - v["pm"]) ** 2 / v["pv"], 0), 0.05, 100.0)
    for split, r in res.items():
        for model, pred in (("persistence", r["pers"]), ("ridge_hre_centre", r["ridge"]), ("hre_mean", r["mean"]), ("hre_prob_mean", r["pm"])):
            nr = np.sqrt(np.mean((pred - r["y"]) ** 2, 0)) / hre.scale
            for j, s in enumerate([*S, "__macro__"]):
                rows.append(dict(split=split, model=model, target=s, metric="nrmse", value=float(nr[j] if j < 6 else nr.mean()), cells=r["cells"]))
        for label, var in (("hre_prob_uncalibrated", r["pv"]), ("hre_prob_calibrated", r["pv"] * h18_scale)):
            sd = np.sqrt(var); err = np.abs(r["y"] - r["pm"])
            nll = 0.5 * (np.log(2 * np.pi * var) + (r["y"] - r["pm"]) ** 2 / var); cov = err <= Z95 * sd
            for j, s in enumerate(S):
                rows += [dict(split=split, model=label, target=s, metric="gaussian_nll", value=float(nll[:, j].mean()), cells=r["cells"]),
                         dict(split=split, model=label, target=s, metric="coverage_95", value=float(cov[:, j].mean()), cells=r["cells"]),
                         dict(split=split, model=label, target=s, metric="uncertainty_error_spearman", value=float(spearmanr(sd[:, j], err[:, j]).statistic), cells=r["cells"])]
            rows += [dict(split=split, model=label, target="__macro__", metric="gaussian_nll", value=float(nll.mean()), cells=r["cells"]),
                     dict(split=split, model=label, target="__macro__", metric="coverage_95", value=float(cov.mean(0).mean()), cells=r["cells"])]
    mine = pd.DataFrame(rows)
    mine.to_csv(out / "hre_h18_metrics.csv", index=False)
    proj = pd.read_csv(a.project_h18)
    both = pd.concat([proj[["split", "model", "target", "metric", "value", "cells"]], mine], ignore_index=True)
    tab = both[both.metric.eq("nrmse") & both.split.eq("evaluation")].pivot_table(index="target", columns="model", values="value")
    report = {
        "procedure": "project H18 qualification: origins 2021-12-01 and 2022-12-01, 18 recursive monthly steps, observed forcing, fold-2 training scale",
        "particles": a.particles, "device": a.device, "seed": a.seed, "seconds": round(time.time() - t0, 1),
        "cells": {k: r["cells"] for k, r in res.items()}, "h18_variance_scale": h18_scale.round(4).tolist(),
        "persistence_check": {
            "evaluation_macro_mine": float(mine.query("split=='evaluation' and model=='persistence' and target=='__macro__' and metric=='nrmse'").value.iloc[0]),
            "evaluation_macro_project": float(proj.query("split=='evaluation' and model=='persistence' and target=='__macro__' and metric=='nrmse'").value.iloc[0]),
        },
        "evaluation_nrmse": tab.round(4).to_dict(),
    }
    (out / "hre_h18_report.json").write_text(json.dumps(report, indent=1))
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(tab.round(3))
        print(both[both.metric.isin(["coverage_95", "gaussian_nll"]) & both.target.eq("__macro__")].pivot_table(index=["split", "model"], columns="metric", values="value").round(3))
    print(json.dumps({k: report[k] for k in ("cells", "persistence_check", "h18_variance_scale", "seconds")}, indent=1))


if __name__ == "__main__":
    main()
