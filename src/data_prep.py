"""Build the one-step transition table with the project's 69-input history contract.

Inputs follow the wider project's closure script: current state (6), current forcing (2), static context (5),
target-month sine and cosine (2), state and forcing lags at 1, 3, 6 and 12 months (32) and log10
radar at lags 0, 1, 3, 6 and 12 (20). That gives 67 inputs. Two forcing-anomaly z-scores computed
from the 2018 to 2021 month-of-year climatology (training years only) make 69.
Usage: python -I data_prep.py <master_panel.parquet> <out.parquet>
"""
import sys

import numpy as np
import pandas as pd

S = ["ndvi", "ndwi", "vv_asc_linear", "vh_asc_linear", "vv_desc_linear", "vh_desc_linear"]
F = ["rainfall_mm", "temperature_c"]
C = ["peat_depth_cm", "bare_peat_fraction", "drainage_fraction", "slope_deg", "elevation_m"]
R = ["vv_asc_linear", "vh_asc_linear", "vv_desc_linear", "vh_desc_linear"]
LAGS = (1, 3, 6, 12)


def main(src, out):
    p = pd.read_parquet(src, columns=["cell_id", "date", *S, *F, *C, "s2_usable", "s1_available_asc", "s1_available_desc"])
    p = p.sort_values(["cell_id", "date"]).reset_index(drop=True)
    p["usable"] = p.s2_usable.astype(bool) & p.s1_available_asc.astype(bool) & p.s1_available_desc.astype(bool)
    p.loc[~p.usable, S] = np.nan  # an unusable month contributes no state value, at any lag
    g = p.groupby("cell_id", sort=False)
    d = p[["cell_id", "date", *S, *F, *C]].copy()
    nxt = g[S].shift(-1)
    for s in S:
        d[f"{s}_t1"] = nxt[s]
    d["date_t1"] = g["date"].shift(-1)
    for lag in LAGS:
        lagged = g[S + F].shift(lag)
        for v in S + F:
            d[f"{v}_lag{lag}"] = lagged[v]
    for r in R:
        for suf in ["", *[f"_lag{l}" for l in LAGS]]:
            d[f"{r.replace('_linear', '_log10')}{suf}"] = np.log10(np.maximum(d[f"{r}{suf}"], 1e-8))
    m = d.date_t1.dt.month
    d["target_month_sin"] = np.sin(2 * np.pi * m / 12.0)
    d["target_month_cos"] = np.cos(2 * np.pi * m / 12.0)
    d["year_t1"] = d.date_t1.dt.year
    # forcing anomalies against the training-period (2018 to 2021) month-of-year climatology
    d["rain_log"] = np.log1p(d.rainfall_mm.clip(lower=0))
    base = d[d.year_t1.between(2018, 2021)]
    mt = d.date.dt.month
    for v, z in (("rain_log", "rain_z"), ("temperature_c", "temp_z")):
        st = base.groupby(base.date.dt.month)[v].agg(["mean", "std"])
        d[z] = (d[v] - mt.map(st["mean"])) / mt.map(st["std"])
    hist = [f"{v}_lag{l}" for l in LAGS for v in S + F] + [c for c in d.columns if "_log10" in c]
    feats = S + F + C + ["target_month_sin", "target_month_cos"] + hist + ["rain_z", "temp_z"]
    assert len(feats) == 69, len(feats)
    need = S + F + [f"{s}_t1" for s in S] + hist
    ok = d.date_t1.notna() & ((d.date_t1 - d.date).dt.days.between(27, 32)) & d[need].notna().all(axis=1)
    d = d.loc[ok, ["cell_id", "date", "date_t1", "year_t1", *feats, *[f"{s}_t1" for s in S]]].reset_index(drop=True)
    d.to_parquet(out)
    print("rows", len(d), d.groupby("year_t1").size().to_dict())
    pd.Series(feats).to_csv(out.replace(".parquet", "_features.csv"), index=False, header=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
