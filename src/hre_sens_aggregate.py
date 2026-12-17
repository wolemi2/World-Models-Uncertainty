"""Summarise the camera-ready sensitivity runs (hre_planner_sens.py) into one table.

Usage: python -I hre_sens_aggregate.py <results/mac_runs/sens> [out.csv]
Each configuration directory holds 03_shifts.csv (bound check per decision, comparison and risk weight) and
cells/*_scores.npz. Rows: every configuration at its own risk weight 0.35, plus the base run re-scored at
lambda = 0 and 0.70. Also reports Monte Carlo agreement across the three particle panels and 512 particles.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "summary.csv"
CMP = {"mean_known_vs_full_known": "wm", "full_known_vs_full_unc": "eff", "mean_unc_vs_full_unc": "wm_given_eff"}
LABEL = {"base": "Main setting", "panel1": "Particle panel 2", "panel2": "Particle panel 3", "p512": "512 particles",
         "sd015": "Efficacy spread 0.15", "sd045": "Efficacy spread 0.45", "cells12": "Twelve further cells",
         "kappa05": "State-dependent effects, k = 0.5", "kappa10": "State-dependent effects, k = 1.0"}


def summarise(sh, name, lam):
    sh = sh[np.isclose(sh["lambda"], lam)]
    row = {"config": name, "label": LABEL.get(name, name) + ("" if np.isclose(lam, 0.35) else f", lambda = {lam:g}"),
           "lambda": lam, "decisions": int(sh.groupby(["cell_id", "decision_month"]).ngroups)}
    for comp, tag in CMP.items():
        d = sh[sh.comparison == comp]
        if d.empty:
            continue
        row.update({f"{tag}_first_changed": int((~d.first_action_same).sum()), f"{tag}_plans_changed": int((~d.sequence_same).sum()),
                    f"{tag}_outside_bound": int((~d.bound_holds).sum()), f"{tag}_median_shift": float(d.max_anchored_shift.median()),
                    f"{tag}_max_ratio": float(d.ratio.max()), f"{tag}_max_regret": float(d.regret.max()),
                    f"{tag}_changed_but_inside": int(((~d.sequence_same) & d.bound_holds).sum())})
    return row


def main():
    rows = []
    for d in sorted(p for p in ROOT.iterdir() if p.is_dir() and (p / "03_shifts.csv").is_file()):
        sh = pd.read_csv(d / "03_shifts.csv")
        rows.append(summarise(sh, d.name, 0.35))
        if d.name == "base":
            rows += [summarise(sh, d.name, lam) for lam in (0.0, 0.70)]
    tab = pd.DataFrame(rows)
    # a changed plan inside the bound would contradict Lemma 1; it must be zero everywhere
    bad = tab.filter(like="changed_but_inside").sum().sum()
    print("plans changed while the bound held (must be 0):", int(bad))
    # Monte Carlo agreement across particle panels and particle counts, per belief, for the decisions the runs share
    mc = []
    panels = [n for n in ("base", "panel1", "panel2", "p512") if (ROOT / n / "cells").is_dir()]
    dec = {n: pd.concat([pd.read_csv(f) for f in sorted((ROOT / n / "cells").glob("*.csv"))]) for n in panels}
    if "base" in dec:
        for n in panels[1:]:
            m = dec["base"].merge(dec[n], on=["cell_id", "decision_month", "belief"], suffixes=("", "_o"))
            for b, g in m.groupby("belief"):
                same_first = (g.action_id == g.action_id_o) & np.isclose(g.action_dose, g.action_dose_o)
                mc.append({"run": n, "belief": b, "decisions": len(g), "first_action_agree": int(same_first.sum()),
                           "sequence_agree": int((g.best_sequence_indices == g.best_sequence_indices_o).sum()),
                           "median_margin_base": float(g.score_margin.median()), "median_margin_other": float(g.score_margin_o.median())})
    mc = pd.DataFrame(mc)
    tab.to_csv(OUT, index=False)
    mc.to_csv(OUT.with_name("mc_agreement.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        cols = ["label", "decisions"] + [c for c in tab.columns if c.split("_", 1)[0] in ("wm", "eff") and
                                         any(c.endswith(x) for x in ("first_changed", "plans_changed", "outside_bound", "max_ratio", "max_regret"))]
        print(tab[cols].round(4).to_string(index=False))
        print(mc.to_string(index=False))
    rep = {}
    for d in sorted(ROOT.iterdir()):
        f = d / "04_report.json"
        if f.is_file():
            r = json.loads(f.read_text()); rep[d.name] = {"elapsed_min": round(r["elapsed_seconds"] / 60, 1), "config": r["config"]}
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
