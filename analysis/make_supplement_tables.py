"""Build the LaTeX tables of the ISNN 2027 online supplement from saved results.

Every number in the supplement tables is read from files under results/; nothing is typed by hand.
Usage: python -I make_supplement_tables.py --results results --out <dir for .tex tables>
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = [("persistence", "Persistence"), ("ridge", "Ridge"), ("mlp_ensemble", "MLP ens."),
          ("svgp", "SVGP"), ("hre", "HRE (ours)")]
TARGETS = [("ndvi", "NDVI"), ("ndwi", "NDWI"), ("vv_asc", "VV ascending"), ("vh_asc", "VH ascending"),
           ("vv_desc", "VV descending"), ("vh_desc", "VH descending")]
SETS = [("year_2023", "2023 (test)"), ("year_2024", "2024"), ("year_2025", "2025"),
        ("mean_2023_25", "Mean, 2023 to 2025"), ("later_warm", "Warm"), ("later_wet", "Wet"),
        ("later_dry", "Dry"), ("later_cool", "Cool"), ("later_moderate", "Moderate")]
SEQ = {0: "--", 1: "R$\\tfrac12$", 2: "R1", 3: "S$\\tfrac12$", 4: "S1", 5: "M$\\tfrac12$", 6: "M1"}
CONFIGS = [("base", "Main setting"), ("panel1", "Particle panel 2"), ("panel2", "Particle panel 3"),
           ("p512", "512 particles"), ("sd015", "Efficacy spread 0.15"), ("sd045", "Efficacy spread 0.45"),
           ("kappa05", "State-dependent, $k=0.5$"), ("kappa10", "State-dependent, $k=1$"),
           ("cells12", "Twelve further cells")]
COMPS = [("mean_known_vs_full_known", "World-model uncertainty, efficacy known (mean only against full belief)"),
         ("full_known_vs_full_unc", "Efficacy uncertainty (efficacy known against uncertain, full world-model belief)"),
         ("mean_unc_vs_full_unc", "World-model uncertainty, efficacy uncertain (mean only against full belief)")]


def f3(x):
    return f"{x:.3f}".replace("-", "$-$")


def pm(est, half, d=3):
    s = f"{est:.{d}f}".replace("-", "$-$")
    return f"{s}\\,{{\\scriptsize$\\pm$.{int(round(half * 10 ** d)):0{d}d}}}"


def sci(x):
    if x == 0 or not np.isfinite(x):
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10 ** e
    return f"${m:.1f}\\times10^{{{e}}}$"


def write(out: Path, name: str, body: str):
    (out / f"{name}.tex").write_text(body)


def boot_tables(R: Path, out: Path):
    b = pd.read_csv(R / "bootstrap/boot_ci_all.csv")
    g = lambda m, s, k: b[(b.model == m) & (b.set == s) & (b.metric == k)].iloc[0]
    # macro NRMSE by year and regime
    rows = []
    for s, lab in SETS:
        vals = [g(m, s, "macro_nrmse") for m, _ in MODELS]
        best = min(v.est for v in vals)
        cells = [("\\textbf{%s}" % pm(v.est, v.half).split("\\,")[0] + "\\," + pm(v.est, v.half).split("\\,")[1])
                 if round(v.est, 3) == round(best, 3) else pm(v.est, v.half) for v in vals]
        rows.append(lab + " & " + " & ".join(cells) + " \\\\")
        if s == "mean_2023_25":
            rows.append("\\midrule")
    write(out, "tab_regime", "\n".join(rows))
    # per-target NRMSE, 2023 and mean 2023-25
    rows = []
    for s, lab in (("year_2023", "2023 (test year)"), ("mean_2023_25", "Mean of 2023 to 2025")):
        rows.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{lab}}}}}\\\\")
        for t, tl in TARGETS:
            vals = [g(m, s, f"{t}_nrmse") for m, _ in MODELS]
            best = min(round(v.est, 3) for v in vals)
            cells = []
            for v in vals:
                c = pm(v.est, v.half)
                if round(v.est, 3) == best:
                    a, z = c.split("\\,")
                    c = "\\textbf{" + a + "}\\," + z
                cells.append(c)
            rows.append(tl + " & " + " & ".join(cells) + " \\\\")
    write(out, "tab_targets", "\n".join(rows))
    # paired differences
    rows = []
    for s, lab in SETS:
        r = [lab]
        for pair in ("hre-svgp", "hre-mlp"):
            for k in ("macro_nrmse", "ndvi_nrmse", "ndwi_nrmse"):
                v = g(pair, s, k)
                r.append(pm(v.est, v.half))
        rows.append(" & ".join(r) + " \\\\")
        if s == "mean_2023_25":
            rows.append("\\midrule")
    write(out, "tab_paired", "\n".join(rows))
    p = pd.read_csv(R / "bootstrap/boot_nll_cov_paired.csv")
    lines = []
    for m, lab in (("mlp_ensemble", "MLP ensemble"), ("svgp", "SVGP"), ("hre", "HRE (ours)"),
                   ("hre-svgp", "HRE $-$ SVGP"), ("hre-mlp", "HRE $-$ MLP ensemble")):
        q = p[p.model == m]
        if q.empty:
            continue
        cells = []
        for k, d in (("nll", 3), ("cov", 3)):
            v = q[q.metric == k]
            if v.empty:
                cells.append("--")
                continue
            v = v.iloc[0]
            cells.append(f"{f3(v.est)} ({f3(v.lo)} to {f3(v.hi)})")
        lines.append(lab + " & " + " & ".join(cells) + " \\\\")
    write(out, "tab_calib", "\n".join(lines))


def h18_table(R: Path, out: Path):
    h = pd.read_csv(R / "mac_runs/h18/hre_h18_metrics.csv")
    h = h[h.split == "evaluation"]
    gp = pd.read_csv(R / "supp_inputs/gp_h18_metrics.csv")
    gp = gp[gp.split == "evaluation"]
    tmap = {"ndvi": "NDVI", "ndwi": "NDWI", "vv_asc_linear": "VV ascending", "vh_asc_linear": "VH ascending",
            "vv_desc_linear": "VV descending", "vh_desc_linear": "VH descending", "__macro__": "Macro"}
    v = lambda d, m, t, k: d[(d.model == m) & (d.target == t) & (d.metric == k)].value
    rows = []
    for t, tl in tmap.items():
        n = [v(h, "persistence", t, "nrmse"), v(h, "ridge_hre_centre", t, "nrmse"), v(gp, "mlp_selected", t, "nrmse"),
             v(gp, "gp_mean_repaired", t, "nrmse"), v(h, "hre_mean", t, "nrmse")]
        n = [float(x.iloc[0]) for x in n]
        best = min(round(x, 3) for x in n)
        cells = ["\\textbf{%s}" % f3(x) if round(x, 3) == best else f3(x) for x in n]
        extra = []
        for k in ("coverage_95", "gaussian_nll", "uncertainty_error_spearman"):
            for d, m in ((gp, "gp_prob_calibrated"), (h, "hre_prob_calibrated")):
                x = v(d, m, t, k)
                extra.append(f3(float(x.iloc[0])) if len(x) and np.isfinite(x.iloc[0]) else "--")
        if t == "__macro__":
            rows.append("\\midrule")
        rows.append(tl + " & " + " & ".join(cells + extra) + " \\\\")
    write(out, "tab_h18", "\n".join(rows))


def cohort_table(R: Path, out: Path):
    c = pd.read_csv(R / "supp_inputs/cohort_cell_selection.csv")
    base = json.loads((R / "mac_runs/sens_summary/sens/base/00_config.json").read_text())["cells"]
    further = json.loads((R / "mac_runs/sens_summary/sens/cells12/00_config.json").read_text())["cells"]
    rows = []
    for _, r in c.iterrows():
        role = "main" if r.cell_id in base else ("further" if r.cell_id in further else "excluded")
        cid = r.cell_id.replace("_", "\\_")
        rows.append(f"{int(r.selection_rank)} & {cid} & {role} & {r.bare_peat_fraction:.3f} & {r.drainage_fraction:.3f} & "
                    f"{r.ndvi:.3f} & {r.ndwi:.3f} & {r.elevation_m:.0f} & {r.slope_deg:.1f} & {r.initial_health:.3f} & "
                    f"{r.model_residual_nrmse:.3f} \\\\".replace("-0.", "$-$0."))
    write(out, "tab_cohort", "\n".join(rows))


def action_table(R: Path, out: Path):
    a = json.loads((R / "supp_inputs/action_contract_v1.json").read_text())
    names = {"1": "Rewetting", "2": "Stabilization", "3": "\\emph{Sphagnum}"}
    lat = {"hydrological_recovery": "hydrology", "surface_stability": "stability",
           "vegetation_establishment": "vegetation", "sphagnum_establishment": "\\emph{Sphagnum}"}
    rows = []
    for k, nm in names.items():
        x = a["action_catalogue"][k]
        e, p = x["effect_curve"], x["peak_effect_sd"]
        latent = ", ".join(f"{lat.get(q, q)} {w:.2f}" for q, w in x["latent_peak_changes"].items())
        rows.append(f"{nm} & {x['base_cost']:.2f} & {x['cooldown_months']} & {e['delay_months']}/{e['rise_months']}/"
                    f"{e['plateau_months']}/{e['decay_months']} & {p['ndvi']:.2f} & {p['ndwi']:.2f} & "
                    f"{p['vv_asc_linear']:.2f} & {latent} \\\\")
    write(out, "tab_actions", "\n".join(rows))
    w = a["reward"]
    write(out, "reward_weights", ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in w["state_change_weights"].items()))


def sens_tables(R: Path, out: Path):
    S = R / "mac_runs/sens_summary/sens"
    sh = pd.concat([pd.read_csv(f).assign(config=Path(f).parent.name) for f in glob.glob(str(S / "*/03_shifts.csv"))])
    for i, (comp, _) in enumerate(COMPS):
        rows = []
        for cfg, lab in CONFIGS:
            for lam in (0.0, 0.35, 0.70):
                d = sh[(sh.config == cfg) & (sh["lambda"].round(2) == lam) & (sh.comparison == comp)]
                if d.empty:
                    continue
                rows.append(f"{lab if lam == 0.0 else ''} & {lam:.2f} & {len(d)} & {int((~d.first_action_same).sum())} & "
                            f"{int((~d.sequence_same).sum())} & {int((~d.bound_holds).sum())} & "
                            f"{sci(d.max_anchored_shift.median())} & {d.ratio.max():.2f} & {sci(d.regret.max())} \\\\")
            rows.append("\\addlinespace[2pt]")
        write(out, f"tab_sens{i + 1}", "\n".join(rows[:-1]))
    tot = len(sh)
    held_changed = int(((~sh.sequence_same) & sh.bound_holds).sum())
    outside = int((~sh.bound_holds).sum())
    kept = int(((sh.sequence_same) & (~sh.bound_holds)).sum())
    wm = sh[sh.comparison == COMPS[0][0]]
    stats = dict(total=tot, held_changed=held_changed, outside=outside, outside_kept=kept,
                 wm_known_n=len(wm), wm_known_changed=int((~wm.sequence_same).sum()), wm_known_max_ratio=float(wm.ratio.max()))
    (out / "sens_stats.json").write_text(json.dumps(stats, indent=1))
    # changed decisions at the run's own risk weight, with the sequences chosen
    cells = pd.concat([pd.read_csv(f).assign(config=Path(f).parent.parent.name) for f in glob.glob(str(S / "*/cells/*.csv"))])
    seqs = cells.pivot_table(index=["config", "cell_id", "decision_month"], columns="belief",
                             values="best_sequence_indices", aggfunc="first")
    lab = lambda s: " ".join(SEQ[i] for i in ast.literal_eval(s)) if isinstance(s, str) else "--"
    rows = []
    d = sh[(sh["lambda"].round(2) == 0.35) & (~sh.sequence_same)].copy()
    order = {c: i for i, (c, _) in enumerate(CONFIGS)}
    d["o"] = d.config.map(order)
    d = d.sort_values(["o", "cell_id", "decision_month", "comparison"])
    short = {COMPS[0][0]: "WM, eff. known", COMPS[1][0]: "Efficacy", COMPS[2][0]: "WM, eff. unc."}
    for _, r in d.iterrows():
        s = seqs.loc[(r.config, r.cell_id, r.decision_month)]
        other = {"full_known_vs_full_unc": "full_known", "mean_unc_vs_full_unc": "mean_unc",
                 "mean_known_vs_full_known": "mean_known"}[r.comparison]
        ref = "full_known" if r.comparison == "mean_known_vs_full_known" else "full_unc"
        rows.append(f"{dict(CONFIGS)[r.config]} & {r.cell_id.replace('_', chr(92) + '_')} & {r.decision_month} & "
                    f"{short[r.comparison]} & {lab(s[ref])} & {lab(s[other])} & "
                    f"{'yes' if not r.first_action_same else 'no'} & {sci(r.margin_reference)} & {r.ratio:.1f} & "
                    f"{sci(r.regret)} \\\\")
    write(out, "tab_changed", "\n".join(rows))
    mc = pd.read_csv(R / "mac_runs/sens_summary/mc_agreement.csv")
    bl = {"full_known": "Full, efficacy known", "mean_known": "Mean only, efficacy known",
          "full_unc": "Full, efficacy uncertain", "mean_unc": "Mean only, efficacy uncertain"}
    rn = {"panel1": "Particle panel 2", "panel2": "Particle panel 3", "p512": "512 particles"}
    rows = []
    for _, r in mc.iterrows():
        rows.append(f"{rn[r.run]} & {bl[r.belief]} & {r.first_action_agree}/{r.decisions} & {r.sequence_agree}/{r.decisions} & "
                    f"{r.median_margin_base:.4f} & {r.median_margin_other:.4f} \\\\")
    write(out, "tab_mc", "\n".join(rows))


def scatter_data(R: Path, out: Path):
    S = R / "mac_runs/sens_summary/sens"
    sh = pd.concat([pd.read_csv(f).assign(config=Path(f).parent.name) for f in glob.glob(str(S / "*/03_shifts.csv"))])
    for i, (comp, _) in enumerate(COMPS):
        d = sh[sh.comparison == comp]
        for changed in (False, True):
            q = d[(~d.sequence_same) == changed]
            pd.DataFrame({"x": q.margin_reference.clip(lower=1e-6),
                          "y": q.max_upward_anchored_shift.clip(lower=1e-7)}).to_csv(
                out / f"scatter_c{i + 1}_{'changed' if changed else 'kept'}.dat", sep=" ", index=False)


def cost_numbers(R: Path, out: Path):
    rep = json.loads((R / "hre_report.json").read_text())
    gp = json.loads((R / "bench_matched/gp_bench.json").read_text())
    hr = json.loads((R / "bench_matched/hre_bench_4t.json").read_text())
    t = {(x["model"], x["particles"]): x for x in gp["timings"]}
    u = {x["particles"]: x for x in hr["timings"] if x["device"] == "cpu"}
    out_d = dict(svgp512=t[("svgp_adapter", 512)]["median_seconds"], svgp2048=t[("svgp_adapter", 2048)]["median_seconds"],
                 svgp512mem=t[("svgp_adapter", 512)]["extra_peak_rss_mb"], svgp2048mem=t[("svgp_adapter", 2048)]["extra_peak_rss_mb"],
                 hre512=u[512]["median_seconds"], hre2048=u[2048]["median_seconds"],
                 hre512mem=u[512]["extra_peak_rss_mb"], hre2048mem=u[2048]["extra_peak_rss_mb"],
                 hre_train_s=rep["cost"]["hre"]["train_seconds_per_seed"],
                 mlp_train_s=rep["cost"]["mlp_ensemble"]["train_seconds_per_seed"],
                 hre_cfg=rep["hre_config"], ridge_alphas=rep["ridge_alphas"],
                 hre_factors=rep["cost"]["hre"]["calibration_factors"], hre_epochs=rep["cost"]["hre"]["epochs"])
    (out / "cost_numbers.json").write_text(json.dumps(out_d, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="supplement_tables")
    a = ap.parse_args()
    R, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    boot_tables(R, out); h18_table(R, out); cohort_table(R, out); action_table(R, out)
    sens_tables(R, out); scatter_data(R, out); cost_numbers(R, out)
    print("tables written to", out)


if __name__ == "__main__":
    main()
