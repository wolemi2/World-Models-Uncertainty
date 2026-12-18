"""Does the HRE's uncertainty change the plan? A replication of the project's Q1 test with the HRE.

The procedure follows run_peat_sim_final_questions_closure_20260817.py (subcommand q1) line by line,
with the planner's world model replaced by the HRE. Six frozen cells, decisions at months 0, 6, 12
and 18 (24 contexts), exact 343-sequence search over 18 months, 2,048 particles, central and
deterministic intervention response, zero process and efficacy draws, risk weight 0.35, and the
same seeds and common random numbers as the GP run. The reference path is advanced by the action
that the full-predictive HRE planner selects, inside the project's frozen GP+process outer simulator.

Planner beliefs
  mean_only        HRE ensemble mean, no sampling
  epistemic_only   between-seed variance of the three members, uncalibrated, independent draws
  full_predictive  calibrated HRE predictive variance, draws correlated by the HRE's 2022 residual correlation

All 343 scores are saved for every decision and belief, so the decision-stability bound can be checked
over the whole sequence space. Results are cached per cell, so an interrupted run resumes.

Usage: python -I hre_planner_q1.py --project-root <project folder> --bundle hre_bundle.pt --out <dir>
       [--hre-device cpu|mps] [--threads 4] [--cells E400000_N435000 ...] [--max-decisions N] [--sequence-batch 4]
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

MODES = ("mean_only", "epistemic_only", "full_predictive")


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--hre-device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=20260817)  # the GP Q1 seed, so the noise panels are identical
    p.add_argument("--cells", nargs="*", default=None)
    p.add_argument("--max-decisions", type=int, default=None, help="dry run: stop each cell after this many decisions")
    p.add_argument("--sequence-batch", type=int, default=None)
    return p.parse_args()


def make_hre_adapter_class(ctx, C, hre):
    Base = ctx.runtime.make_gp_native_adapter_class(ctx.v21)

    class HREAdapter(Base):
        def set_scientific_mode(self, mode):
            if mode not in MODES:
                raise ValueError(mode)
            self.scientific_mode = mode
            self.uncertainty_mode = "mean_only"
            self.hre_cholesky = np.linalg.cholesky(hre.resid_corr + np.eye(len(self.target_names)) * 1e-10)

        def set_prediction_context(self, *args, **kwargs):
            seed = kwargs.get("seed", None)
            super().set_prediction_context(*args, **kwargs)
            self._nested_seed = self.base_seed if seed is None else int(seed)

        def _nested_z(self, stream, month, p, correlated):
            rng = np.random.default_rng(C.stable_seed(self._nested_seed, stream, month))
            z = rng.standard_normal((C.PRODUCTION_PARTICLES, len(self.target_names)))
            if correlated:
                z = z @ self.hre_cholesky.T
            return z[:p]

        def hre_distribution(self, Xfull):
            date = self._ctx_date + pd.DateOffset(months=int(self._ctx_month))
            X = hre.from_project_features(Xfull, self.full_features, date.month)
            return hre.predict(X)

        def predict_numpy(self, features, state_t):
            Xb, Xh = self._feature_matrices_from_context(np.asarray(state_t, float))
            mean, var_full, var_epi = self.hre_distribution(Xh)
            mode = self.scientific_mode
            if mode == "mean_only":
                out = mean
            else:
                var = var_epi if mode == "epistemic_only" else var_full
                p = int(self._ctx_particles); nc = len(mean) // p
                z = self._nested_z("q1-gp", int(self._ctx_month), p, mode == "full_predictive")
                out = (mean.reshape(nc, p, -1) + np.sqrt(np.maximum(var, 1e-12)).reshape(nc, p, -1) * z[None, :, :]).reshape(len(mean), -1)
            self._ctx_month += 1
            return np.asarray(out, float)

    return HREAdapter


def main():
    a = parse()
    root = a.project_root.resolve()
    sys.path.insert(0, str(root))
    os.environ["PEAT_SIM_ROOT"] = str(root)
    import peat_sim_closure_common as C  # noqa: E402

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
    for mode in MODES:
        ad = ctx.make_adapter(mode="mean_only", seed=C.stable_seed(a.seed, "q1-resident", mode), adapter_class=HREAdapter)
        ad.set_scientific_mode(mode); adapters[mode] = ad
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
            if len(cached) == 12:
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
                zeff = np.zeros((C.PRODUCTION_PARTICLES, H // dint))
                diags = {}
                for mode in MODES:
                    sim = ctx.runner.make_dynamic_simulator(adapters[mode], ctx.contract, ctx.state_std, ctx.state_bounds, zero_cov, "central", bseed + 991, ctx.profile)
                    ev = NestedEval(contract=ctx.contract, planning_horizon_months=H, decision_interval_months=dint,
                                    particles=C.PRODUCTION_PARTICLES, risk_aversion=float(ctx.parameters["risk_aversion"]),
                                    seed=int(ctx.parameters["seed"]), use_q10_term=bool(ctx.parameters.get("use_q10_term", False)),
                                    batch_size=seq_batch)
                    ev.set_history_context(planning_date=date, state_history=sh, forcing_history=fh)
                    t0 = time.time()
                    action, diag = ev.best_nested(sim, state.clone(), forcing, ["central"], zproc, zeff, bseed + 7919)
                    secs = time.time() - t0
                    diags[mode] = (action, diag, secs)
                    timing.append({"cell_id": cell, "decision_month": month, "mode": mode, "seconds": secs})
                    print(f"    month {month:2d} {mode:16s} action={int(action.action_id)} dose={float(action.dose)} margin={diag['score_margin_to_second']:.6f} {secs:.1f}s", flush=True)
                    if mode == "full_predictive":
                        reference_action = action
                full = np.asarray(diags["full_predictive"][1]["scores"], float)
                for mode in MODES:
                    action, diag, secs = diags[mode]
                    sc = np.asarray(diag["scores"], float); scores_store[f"{mode}__m{month}"] = sc
                    idx = int(diag["best_sequence_index"])
                    cell_rows.append({
                        "cell_id": cell, "decision_month": month, "mode": mode,
                        "action_id": int(action.action_id), "action_dose": float(action.dose),
                        "best_sequence_index": idx, "best_sequence_indices": json.dumps(diag["best_sequence_indices"]),
                        "best_score_own_panel": float(diag["best_score"]), "second_score_own_panel": float(diag["second_score"]),
                        "score_margin": float(diag["score_margin_to_second"]),
                        "selected_sequence_score_on_full_predictive_panel": float(full[idx]),
                        "regret_on_full_predictive_panel": max(0.0, float(full.max() - full[idx])),
                        "planner_particles": C.PRODUCTION_PARTICLES, "sequence_space": int(diag["sequence_space_size"]),
                        "seconds": secs, "world_model": "HRE",
                    })
            outer_adapter.set_prediction_context(planning_date=date, pre_state_history=sh, pre_forcing_history=fh, forcing_sequence=forcing,
                                                 static=state.static, particles=1, seed=C.stable_seed(a.seed, "q1-outer-gp", cell, month))
            result, _ = outer.step_controlled(state, reference_action, forcing[0], np.asarray(draws.process_standard_normal[month], float),
                                              float(draws.efficacy_standard_normal[month]))
            state = result.state
        if a.max_decisions is None:
            if len(cell_rows) != 12:
                raise RuntimeError(f"expected 12 rows for {cell}, got {len(cell_rows)}")
            C.atomic_csv(cfile, pd.DataFrame(cell_rows)); np.savez(sfile, **scores_store)
        else:
            pd.DataFrame(cell_rows).to_csv(out / f"dryrun_{cell}.csv", index=False); np.savez(out / f"dryrun_{cell}_scores.npz", **scores_store)
        rows += cell_rows
    dec = pd.DataFrame(rows)
    if a.max_decisions is not None:
        print(dec[["cell_id", "decision_month", "mode", "action_id", "action_dose", "score_margin", "seconds"]].to_string())
        return
    C.atomic_csv(out / "01_hre_q1_decisions.csv", dec)
    pd.DataFrame(timing).to_csv(out / "02_hre_q1_timing.csv", index=False)
    summarise(out, dec, cells, root, a, time.time() - t_start, hre)


def summarise(out, dec, cells, root, a, elapsed, hre):
    """Agreement, margins, score shifts and the decision-stability bound over all 343 sequences."""
    ref = dec[dec["mode"].eq("full_predictive")].set_index(["cell_id", "decision_month"])
    rows = []
    for cell in cells:
        sc = np.load(out / "cells" / f"{cell}_scores.npz")
        for m in sorted(dec.loc[dec.cell_id.eq(cell), "decision_month"].unique()):
            full = sc[f"full_predictive__m{m}"]; best = int(np.argmax(full))
            margin = float(np.sort(full)[-1] - np.sort(full)[-2])
            for mode in ("mean_only", "epistemic_only"):
                other = sc[f"{mode}__m{m}"]
                eta = other - full                                  # score shift of every sequence
                diff = np.abs(eta - eta[best])                       # differential shift against the full-belief winner
                r = dec[(dec.cell_id == cell) & (dec.decision_month == m) & (dec["mode"] == mode)].iloc[0]
                rows.append({"cell_id": cell, "decision_month": int(m), "comparison": f"{mode}_vs_full",
                             "first_action_same": bool(r.action_id == ref.loc[(cell, m)].action_id and np.isclose(r.action_dose, ref.loc[(cell, m)].action_dose)),
                             "sequence_same": bool(r.best_sequence_indices == ref.loc[(cell, m)].best_sequence_indices),
                             "margin_full": margin, "margin_other": float(r.score_margin),
                             "best_score_shift": float(full[best] - other[int(np.argmax(other))]),
                             "max_differential_shift_all_343": float(diff.max()),
                             "certificate_ratio": float(diff.max() / margin) if margin > 0 else float("inf"),
                             "regret_on_full_panel": float(r.regret_on_full_predictive_panel)})
    cmp = pd.DataFrame(rows)
    cmp.to_csv(out / "03_hre_q1_shifts.csv", index=False)
    summ = cmp.groupby("comparison").agg(decisions=("cell_id", "size"), first_actions_changed=("first_action_same", lambda s: int((~s).sum())),
                                          sequences_changed=("sequence_same", lambda s: int((~s).sum())),
                                          best_shift_mean=("best_score_shift", "mean"), best_shift_min=("best_score_shift", "min"), best_shift_max=("best_score_shift", "max"),
                                          max_differential_shift=("max_differential_shift_all_343", "max"), max_certificate_ratio=("certificate_ratio", "max"),
                                          max_regret=("regret_on_full_panel", "max")).reset_index()
    fullm = dec[dec["mode"].eq("full_predictive")].score_margin
    gp_path = root / "outputs/final_question_closure_20260817/review/02_q1_decisions.csv"
    gp = None
    if gp_path.is_file():
        g = pd.read_csv(gp_path); g = g[g["mode"].eq("full_predictive")]
        m = g.merge(dec[dec["mode"].eq("full_predictive")], on=["cell_id", "decision_month"], suffixes=("_gp", "_hre"))
        gp = {"contexts_compared": int(len(m)),
              "same_first_action_as_gp": int(((m.action_id_gp == m.action_id_hre) & np.isclose(m.action_dose_gp, m.action_dose_hre)).sum()),
              "same_sequence_as_gp": int((m.best_sequence_indices_gp == m.best_sequence_indices_hre).sum()),
              "note": "contexts after month 0 follow each model's own reference path, so only month 0 is an identical context"}
    t = pd.read_csv(out / "02_hre_q1_timing.csv")
    report = {
        "status": "COMPLETE", "world_model": "HRE", "bundle_params": int(hre.n_params), "cells": cells,
        "decisions": int(dec[dec["mode"].eq("full_predictive")].shape[0]), "particles": 2048, "sequences": 343,
        "summary": summ.to_dict("records"),
        "full_predictive_margin": {"min": float(fullm.min()), "median": float(fullm.median()), "max": float(fullm.max())},
        "first_actions_full_predictive": dec[dec["mode"].eq("full_predictive")].groupby(["action_id", "action_dose"]).size().reset_index(name="n").to_dict("records"),
        "comparison_with_gp_q1": gp,
        "seconds_per_decision_and_belief": {"median": float(t.seconds.median()), "max": float(t.seconds.max())},
        "elapsed_seconds": round(elapsed, 1), "hre_device": a.hre_device, "threads": a.threads,
        "machine": {"platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version(), "torch": torch.__version__},
    }
    (out / "04_hre_q1_report.json").write_text(json.dumps(report, indent=1, default=float))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summ.round(6).to_string(index=False))
    print(json.dumps({k: report[k] for k in ("full_predictive_margin", "comparison_with_gp_q1", "seconds_per_decision_and_belief", "elapsed_seconds")}, indent=1))


if __name__ == "__main__":
    main()
