"""Does uncertainty about intervention efficacy change the plan? The Q1 test with the HRE, extended.

Same cells, decision months, seeds, particle panels, outer simulator and world-model noise as
hre_planner_q1.py. Three planner beliefs are compared at each of the 24 decision contexts.
  efficacy_known       HRE full predictive belief, efficacy fixed at its central value (as in Q1)
  efficacy_uncertain   HRE full predictive belief, efficacy drawn per particle and decision as
                       clip(1 + 0.30 z, 0, 2), the simulator's central-scenario law
  efficacy_uncertain_wm_mean  HRE mean only, efficacy uncertain as above
The reference path follows the efficacy_uncertain choice. At month 0 the efficacy_known scores must
equal the Q1 full_predictive scores, which checks the replication.
Usage: python -I hre_planner_efficacy.py --project-root <project folder> --bundle hre_bundle.pt --out <dir>
       [--hre-device cpu|mps] [--threads 4] [--cells ...] [--max-decisions N] [--sequence-batch 49]
       [--q1-scores <dir with Q1 cells/*_scores.npz>]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hre_model import HRE  # noqa: E402
from hre_planner_q1 import make_hre_adapter_class  # noqa: E402

BELIEFS = {"efficacy_known": ("full_predictive", False),
           "efficacy_uncertain": ("full_predictive", True),
           "efficacy_uncertain_wm_mean": ("mean_only", True)}
REFERENCE = "efficacy_uncertain"
COMPARISONS = (("efficacy_known", REFERENCE), ("efficacy_uncertain_wm_mean", REFERENCE))


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--hre-device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=20260817)
    p.add_argument("--cells", nargs="*", default=None)
    p.add_argument("--max-decisions", type=int, default=None)
    p.add_argument("--sequence-batch", type=int, default=None)
    p.add_argument("--q1-scores", type=Path, default=None)
    return p.parse_args()


def main():
    a = parse()
    root = a.project_root.resolve()
    sys.path.insert(0, str(root))
    os.environ["BSURE_PROJECT_ROOT"] = str(root)
    import bsure_closure_common as C  # noqa: E402

    out = a.out.resolve(); cache = out / "cells"; cache.mkdir(parents=True, exist_ok=True)
    C.configure(a.seed, a.threads)
    t_start = time.time()
    p22, _, ctx = C.load_full_ctx(root, torch.device("cpu"), threads=a.threads)
    if a.sequence_batch:
        ctx.parameters["sequence_batch_size"] = int(a.sequence_batch)
    seq_batch = int(a.sequence_batch or C.SEQUENCE_BATCH_SIZE)
    hre = HRE(a.bundle, device=a.hre_device)
    HREAdapter = make_hre_adapter_class(ctx, C, hre)
    BaseEval = ctx.runtime.make_gp_native_evaluator_class(ctx.v21)
    NestedEval = p22.make_nested_evaluator_class(BaseEval)
    adapters = {}
    for belief, (wm_mode, _) in BELIEFS.items():
        ad = ctx.make_adapter(mode="mean_only", seed=C.stable_seed(a.seed, "q1-resident", wm_mode), adapter_class=HREAdapter)
        ad.set_scientific_mode(wm_mode); adapters[belief] = ad
    outer_adapter = ctx.make_adapter(mode="gp_plus_process", seed=C.stable_seed(a.seed, "q1-outer-resident"))
    start_date = pd.Timestamp(ctx.parameters["start_date"])
    H = int(ctx.parameters["planning_horizon_months"]); dint = int(ctx.parameters["decision_interval_months"])
    zero_cov = np.zeros((len(ctx.states), len(ctx.states)))
    cells = list(a.cells) if a.cells else list(C.Q1_CELLS)
    rows, timing = [], []
    for ci, cell in enumerate(cells):
        cfile = cache / f"{cell}.csv"; sfile = cache / f"{cell}_scores.npz"
        if cfile.is_file() and sfile.is_file() and a.max_decisions is None:
            cached = pd.read_csv(cfile)
            if len(cached) == 4 * len(BELIEFS):
                print(f"[RESUME {ci + 1}/{len(cells)}] {cell}", flush=True); rows += cached.to_dict("records"); continue
        print(f"[CELL {ci + 1}/{len(cells)}] {cell}", flush=True)
        cell_rows, scores_store = [], {}
        state = ctx.v21.make_dynamic_initial_state(p22.initial_row_for_ctx(ctx, cell), budget=float(ctx.parameters["initial_budget"]))
        sh, fh = p22.prehistory_for_ctx(ctx, cell, start_date); sh = dict(sh); fh = dict(fh)
        outer_seed = int(ctx.runner.paired_outer_seed(int(ctx.parameters["seed"]), cell, 0))
        draws = ctx.runner.ExogenousDraws.generate(int(ctx.parameters["evaluation_horizon_months"]), len(ctx.states), outer_seed)
        outer = ctx.runner.make_dynamic_simulator(outer_adapter, ctx.contract, ctx.state_std, ctx.state_bounds, zero_cov, "central", outer_seed + 17, ctx.profile)
        n_dec = 0
        for month in range(int(ctx.parameters["control_horizon_months"])):
            date = start_date + pd.DateOffset(months=month)
            sh[date] = np.asarray([state.dynamic[s] for s in ctx.states], float)
            forcing = ctx.runner.make_forcing_sequence(state, H, ctx.climatology)
            fh[date] = {k: float(v) for k, v in forcing[0].items()}
            reference_action = ctx.runner.ActionChoice(0, 0.0)
            if month % dint == 0:
                if a.max_decisions is not None and n_dec >= a.max_decisions:
                    break
                n_dec += 1
                bseed = C.stable_seed(a.seed, "q1-fixed-context", cell, month)
                zproc = np.zeros((C.PRODUCTION_PARTICLES, H, len(ctx.states)))
                zeff_known = np.zeros((C.PRODUCTION_PARTICLES, H // dint))
                zeff_unc = np.random.default_rng(C.stable_seed(a.seed, "q5-efficacy", cell, month)).standard_normal((C.PRODUCTION_PARTICLES, H // dint))
                diags = {}
                for belief, (_, uncertain) in BELIEFS.items():
                    sim = ctx.runner.make_dynamic_simulator(adapters[belief], ctx.contract, ctx.state_std, ctx.state_bounds, zero_cov, "central", bseed + 991, ctx.profile)
                    ev = NestedEval(contract=ctx.contract, planning_horizon_months=H, decision_interval_months=dint,
                                    particles=C.PRODUCTION_PARTICLES, risk_aversion=float(ctx.parameters["risk_aversion"]),
                                    seed=int(ctx.parameters["seed"]), use_q10_term=bool(ctx.parameters.get("use_q10_term", False)),
                                    batch_size=seq_batch)
                    ev.set_history_context(planning_date=date, state_history=sh, forcing_history=fh)
                    t0 = time.time()
                    action, diag = ev.best_nested(sim, state.clone(), forcing, ["central"], zproc, zeff_unc if uncertain else zeff_known, bseed + 7919)
                    secs = time.time() - t0
                    diags[belief] = (action, diag, secs)
                    timing.append({"cell_id": cell, "decision_month": month, "belief": belief, "seconds": secs})
                    print(f"    month {month:2d} {belief:27s} action={int(action.action_id)} dose={float(action.dose)} margin={diag['score_margin_to_second']:.6f} {secs:.1f}s", flush=True)
                    if belief == REFERENCE:
                        reference_action = action
                ref = np.asarray(diags[REFERENCE][1]["scores"], float)
                for belief in BELIEFS:
                    action, diag, secs = diags[belief]
                    sc = np.asarray(diag["scores"], float); scores_store[f"{belief}__m{month}"] = sc
                    idx = int(diag["best_sequence_index"])
                    cell_rows.append({
                        "cell_id": cell, "decision_month": month, "belief": belief,
                        "action_id": int(action.action_id), "action_dose": float(action.dose),
                        "best_sequence_index": idx, "best_sequence_indices": json.dumps(diag["best_sequence_indices"]),
                        "best_score_own_panel": float(diag["best_score"]), "score_margin": float(diag["score_margin_to_second"]),
                        "regret_on_reference_panel": max(0.0, float(ref.max() - ref[idx])), "seconds": secs,
                    })
            outer_adapter.set_prediction_context(planning_date=date, pre_state_history=sh, pre_forcing_history=fh, forcing_sequence=forcing,
                                                 static=state.static, particles=1, seed=C.stable_seed(a.seed, "q1-outer-gp", cell, month))
            result, _ = outer.step_controlled(state, reference_action, forcing[0], np.asarray(draws.process_standard_normal[month], float),
                                              float(draws.efficacy_standard_normal[month]))
            state = result.state
        if a.max_decisions is None:
            C.atomic_csv(cfile, pd.DataFrame(cell_rows)); np.savez(sfile, **scores_store)
        else:
            pd.DataFrame(cell_rows).to_csv(out / f"dryrun_{cell}.csv", index=False); np.savez(out / f"dryrun_{cell}_scores.npz", **scores_store)
        rows += cell_rows
    dec = pd.DataFrame(rows)
    pd.DataFrame(timing).to_csv(out / ("02_timing.csv" if a.max_decisions is None else "dryrun_timing.csv"), index=False)
    summarise(out, dec, cells, a, time.time() - t_start, hre, dry=a.max_decisions is not None)


def summarise(out, dec, cells, a, elapsed, hre, dry):
    rows = []
    for cell in cells:
        f = out / (f"dryrun_{cell}_scores.npz" if dry else f"cells/{cell}_scores.npz")
        if not f.is_file():
            continue
        sc = np.load(f)
        for m in sorted(dec.loc[dec.cell_id.eq(cell), "decision_month"].unique()):
            ref = sc[f"{REFERENCE}__m{m}"]; best = int(np.argmax(ref))
            margin = float(np.sort(ref)[-1] - np.sort(ref)[-2])
            r_ref = dec[(dec.cell_id == cell) & (dec.decision_month == m) & (dec.belief == REFERENCE)].iloc[0]
            for other_name, _ in COMPARISONS:
                other = sc[f"{other_name}__m{m}"]
                eta = other - ref
                diff = eta - eta[best]
                r = dec[(dec.cell_id == cell) & (dec.decision_month == m) & (dec.belief == other_name)].iloc[0]
                rows.append({"cell_id": cell, "decision_month": int(m), "comparison": f"{other_name}_vs_{REFERENCE}",
                             "first_action_same": bool(r.action_id == r_ref.action_id and np.isclose(r.action_dose, r_ref.action_dose)),
                             "sequence_same": bool(r.best_sequence_indices == r_ref.best_sequence_indices),
                             "action_reference": f"{int(r_ref.action_id)}@{r_ref.action_dose}", "action_other": f"{int(r.action_id)}@{r.action_dose}",
                             "margin_reference": margin, "best_score_shift": float(ref[best] - other[int(np.argmax(other))]),
                             "max_anchored_shift_all_343": float(np.abs(diff).max()), "max_upward_anchored_shift": float(diff.max()),
                             "certificate_ratio": float(np.abs(diff).max() / margin) if margin > 0 else float("inf"),
                             "certificate_holds": bool(diff.max() < margin),
                             "regret_on_reference_panel": float(r.regret_on_reference_panel)})
    cmp = pd.DataFrame(rows)
    cmp.to_csv(out / ("dryrun_shifts.csv" if dry else "03_shifts.csv"), index=False)
    if a.q1_scores is not None:
        checks = []
        for cell in cells:
            f = a.q1_scores / "cells" / f"{cell}_scores.npz"
            g = out / (f"dryrun_{cell}_scores.npz" if dry else f"cells/{cell}_scores.npz")
            if f.is_file() and g.is_file():
                q1 = np.load(f)["full_predictive__m0"]; mine = np.load(g)["efficacy_known__m0"]
                checks.append({"cell_id": cell, "max_abs_diff_month0": float(np.abs(q1 - mine).max())})
        print("Q1 replication check (efficacy_known vs Q1 full_predictive, month 0):", checks, flush=True)
    if len(cmp):
        summ = cmp.groupby("comparison").agg(decisions=("cell_id", "size"), first_actions_changed=("first_action_same", lambda s: int((~s).sum())),
                                              sequences_changed=("sequence_same", lambda s: int((~s).sum())),
                                              certificate_fails=("certificate_holds", lambda s: int((~s).sum())),
                                              best_shift_mean=("best_score_shift", "mean"), best_shift_max=("best_score_shift", "max"),
                                              max_anchored_shift=("max_anchored_shift_all_343", "max"), max_ratio=("certificate_ratio", "max"),
                                              max_regret=("regret_on_reference_panel", "max")).reset_index()
        with pd.option_context("display.width", 220, "display.max_columns", 20):
            print(summ.round(6).to_string(index=False))
        if not dry:
            refm = dec[dec.belief.eq(REFERENCE)].score_margin
            report = {"status": "COMPLETE", "world_model": "HRE", "bundle_params": int(hre.n_params), "cells": cells,
                      "beliefs": {k: {"world_model_mode": v[0], "efficacy_uncertain": v[1]} for k, v in BELIEFS.items()},
                      "efficacy_law": "clip(1 + 0.30 z, 0, 2), z standard normal per particle and decision (central scenario)",
                      "summary": summ.to_dict("records"),
                      "reference_margin": {"min": float(refm.min()), "median": float(refm.median()), "max": float(refm.max())},
                      "first_actions_reference": dec[dec.belief.eq(REFERENCE)].groupby(["action_id", "action_dose"]).size().reset_index(name="n").to_dict("records"),
                      "elapsed_seconds": round(elapsed, 1), "hre_device": a.hre_device, "threads": a.threads,
                      "machine": {"platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version(), "torch": torch.__version__}}
            (out / "04_report.json").write_text(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
