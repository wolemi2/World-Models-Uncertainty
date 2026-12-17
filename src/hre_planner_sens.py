"""Sensitivity and robustness of the HRE planner results (ISNN 2027 camera-ready, reviewer requests).

One configuration of the planner test per call. The defaults reproduce hre_planner_efficacy.py exactly
(same cells, decision months, seeds, particle panels, outer simulator and reference path); options vary
one ingredient at a time.

Beliefs (planner world model x efficacy belief)
  full_known   HRE full predictive, efficacy fixed at 1          (Q1 full_predictive)
  mean_known   HRE mean only, efficacy fixed at 1                (Q1 mean_only)
  full_unc     HRE full predictive, efficacy clip(1 + s z, 0, 2) (efficacy test, reference path)
  mean_unc     HRE mean only, efficacy uncertain as above
Comparisons: mean_known vs full_known (world-model uncertainty, efficacy known), full_known vs full_unc
(efficacy uncertainty), mean_unc vs full_unc (world-model uncertainty, efficacy uncertain).

Options
  --panel K            K = 0 reproduces the original particle panel; K > 0 draws a new, independent panel
                       for the planner (world-model and efficacy draws). The outer simulator is unchanged.
  --particles P        planner particles (2,048 in the paper); P < 2,048 uses the first P particles of the panel
  --efficacy-sd S      efficacy spread in the planner (0.30 in the paper's central scenario)
  --state-kappa k      state-dependent intervention effects in the planner. Each effect increment is multiplied
                       by clip(1 - k sign(peak) (x - x0) / sd_x, 0, 2), where x is the current simulated state,
                       x0 the state at the decision and sd_x the state scale; the effect weakens once the state
                       has already moved in the intended direction. k = 0 is the additive simulator.
Per-sequence mean and standard deviation of the return are saved for every belief, so the risk weight can be
changed afterwards (score = mean - lambda sd) without rerunning.

Usage: python -I hre_planner_sens.py --project-root <project folder> --bundle hre_bundle.pt --out <dir>
       [--panel 0] [--particles 2048] [--efficacy-sd S] [--state-kappa 0] [--cells ...] [--beliefs ...]
       [--hre-device cpu] [--threads 4] [--sequence-batch 49] [--max-decisions N]
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import platform
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hre_model import HRE  # noqa: E402
from hre_planner_q1 import make_hre_adapter_class  # noqa: E402

BELIEFS = {"full_known": ("full_predictive", False), "mean_known": ("mean_only", False),
           "full_unc": ("full_predictive", True), "mean_unc": ("mean_only", True)}
REFERENCE = "full_unc"
COMPARISONS = (("mean_known", "full_known"), ("full_known", "full_unc"), ("mean_unc", "full_unc"))
LAMBDAS = (0.0, 0.35, 0.70)
EFFECT_LINE = "dynamic_increment[..., target_index] += float(peak_sd) * state_std[target_index] * scale"
EFFECT_STATE = ("dynamic_increment[..., target_index] += float(peak_sd) * state_std[target_index] * scale * np.clip("
                "1.0 - self._state_kappa * np.sign(float(peak_sd)) * (dynamic[..., target_index] - dynamic0[target_index])"
                " / state_std[target_index], 0.0, 2.0)")


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--hre-device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=20260817)
    p.add_argument("--panel", type=int, default=0)
    p.add_argument("--particles", type=int, default=None)
    p.add_argument("--efficacy-sd", type=float, default=None)
    p.add_argument("--state-kappa", type=float, default=0.0)
    p.add_argument("--cells", nargs="*", default=None)
    p.add_argument("--beliefs", nargs="*", default=list(BELIEFS))
    p.add_argument("--max-decisions", type=int, default=None)
    p.add_argument("--sequence-batch", type=int, default=None)
    return p.parse_args()


def make_sens_evaluator(NestedEval, v21, kappa):
    """Nested evaluator that keeps return moments and optionally overrides the efficacy spread and effect law."""
    attrs = {}
    if kappa != 0.0:
        src = textwrap.dedent(inspect.getsource(v21.DynamicBarePeatExhaustiveEvaluator._simulate_sequences))
        if src.count(EFFECT_LINE) != 1:
            raise RuntimeError("effect line not found exactly once; simulator source has changed")
        namespace = dict(vars(v21))
        exec(compile(src.replace(EFFECT_LINE, EFFECT_STATE), "<state-dependent _simulate_sequences>", "exec"), namespace)
        attrs["_simulate_sequences"] = namespace["_simulate_sequences"]

    def _scenario_arrays(self, contract, scenarios, particles):
        assigned, effect, sd, noise = NestedEval._scenario_arrays(contract, scenarios, particles)
        if self._efficacy_sd is not None:
            sd = np.full_like(sd, float(self._efficacy_sd))
        return assigned, effect, sd, noise

    def scores_with_draws(self, simulator, state, forcing_sequence, scenarios, process_draws, efficacy_draws, gp_seed):
        process = np.asarray(process_draws, float); efficacy = np.asarray(efficacy_draws, float)
        old = int(self.particles); self.particles = int(process.shape[0]); self._active_gp_seed = int(gp_seed)
        try:
            scores, means, sds, transitions = [], [], [], 0
            for start in range(0, len(self.all_sequences), int(self.batch_size)):
                stop = min(start + int(self.batch_size), len(self.all_sequences))
                part = self._evaluate_sequences(simulator, state, self.all_sequences[start:stop], forcing_sequence,
                                                scenarios, process, efficacy)
                scores.append(np.asarray(part.scores, float)); means.append(np.asarray(part.mean_returns, float))
                sds.append(np.asarray(part.std_returns, float)); transitions += int(getattr(part, "simulated_transitions", 0))
            self.last_mean = np.concatenate(means); self.last_std = np.concatenate(sds)
            return np.concatenate(scores), transitions
        finally:
            self.particles = old

    attrs.update(_scenario_arrays=_scenario_arrays, scores_with_draws=scores_with_draws,
                 _efficacy_sd=None, _state_kappa=float(kappa))
    return type("SensEvaluator", (NestedEval,), attrs)


def main():
    a = parse()
    root = a.project_root.resolve()
    sys.path.insert(0, str(root))
    os.environ["BSURE_PROJECT_ROOT"] = str(root)
    import bsure_closure_common as C  # noqa: E402

    beliefs = [b for b in BELIEFS if b in a.beliefs]
    if REFERENCE not in beliefs:
        raise SystemExit(f"--beliefs must include {REFERENCE}, which sets the reference path")
    P = int(a.particles or C.PRODUCTION_PARTICLES)
    if not 2 <= P <= C.PRODUCTION_PARTICLES:
        raise SystemExit(f"--particles must lie in [2, {C.PRODUCTION_PARTICLES}]")
    out = a.out.resolve(); cache = out / "cells"; cache.mkdir(parents=True, exist_ok=True)
    C.configure(a.seed, a.threads)
    t_start = time.time()
    p22, _, ctx = C.load_full_ctx(root, torch.device("cpu"), threads=a.threads)
    if a.sequence_batch:
        ctx.parameters["sequence_batch_size"] = int(a.sequence_batch)
    seq_batch = int(a.sequence_batch or C.SEQUENCE_BATCH_SIZE)
    lam0 = float(ctx.parameters["risk_aversion"])
    hre = HRE(a.bundle, device=a.hre_device)
    HREAdapter = make_hre_adapter_class(ctx, C, hre)
    BaseEval = ctx.runtime.make_gp_native_evaluator_class(ctx.v21)
    SensEval = make_sens_evaluator(p22.make_nested_evaluator_class(BaseEval), ctx.v21, a.state_kappa)
    adapters = {}
    for belief in beliefs:
        wm_mode = BELIEFS[belief][0]
        ad = ctx.make_adapter(mode="mean_only", seed=C.stable_seed(a.seed, "q1-resident", wm_mode), adapter_class=HREAdapter)
        ad.set_scientific_mode(wm_mode); adapters[belief] = ad
    outer_adapter = ctx.make_adapter(mode="gp_plus_process", seed=C.stable_seed(a.seed, "q1-outer-resident"))
    start_date = pd.Timestamp(ctx.parameters["start_date"])
    H = int(ctx.parameters["planning_horizon_months"]); dint = int(ctx.parameters["decision_interval_months"])
    zero_cov = np.zeros((len(ctx.states), len(ctx.states)))
    cells = list(a.cells) if a.cells else list(C.Q1_CELLS)
    config = {"panel": a.panel, "particles": P, "efficacy_sd": a.efficacy_sd, "state_kappa": a.state_kappa,
              "risk_aversion_run": lam0, "beliefs": beliefs, "cells": cells, "seed": a.seed}
    (out / "00_config.json").write_text(json.dumps(config, indent=1))
    rows, timing = [], []
    for ci, cell in enumerate(cells):
        cfile = cache / f"{cell}.csv"; sfile = cache / f"{cell}_scores.npz"
        if cfile.is_file() and sfile.is_file() and a.max_decisions is None:
            cached = pd.read_csv(cfile)
            if len(cached) == 4 * len(beliefs):
                print(f"[RESUME {ci + 1}/{len(cells)}] {cell}", flush=True); rows += cached.to_dict("records"); continue
        print(f"[CELL {ci + 1}/{len(cells)}] {cell}", flush=True)
        cell_rows, store = [], {}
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
                tag = () if a.panel == 0 else (f"panel{a.panel}",)
                bseed = C.stable_seed(a.seed, "q1-fixed-context", cell, month, *tag)
                zproc = np.zeros((P, H, len(ctx.states)))
                zeff_known = np.zeros((P, H // dint))
                zeff_unc = np.random.default_rng(C.stable_seed(a.seed, "q5-efficacy", cell, month, *tag)).standard_normal(
                    (C.PRODUCTION_PARTICLES, H // dint))[:P]
                diags = {}
                for belief in beliefs:
                    uncertain = BELIEFS[belief][1]
                    sim = ctx.runner.make_dynamic_simulator(adapters[belief], ctx.contract, ctx.state_std, ctx.state_bounds, zero_cov, "central", bseed + 991, ctx.profile)
                    ev = SensEval(contract=ctx.contract, planning_horizon_months=H, decision_interval_months=dint,
                                  particles=P, risk_aversion=lam0, seed=int(ctx.parameters["seed"]),
                                  use_q10_term=bool(ctx.parameters.get("use_q10_term", False)), batch_size=seq_batch)
                    ev._efficacy_sd = a.efficacy_sd
                    ev.set_history_context(planning_date=date, state_history=sh, forcing_history=fh)
                    t0 = time.time()
                    action, diag = ev.best_nested(sim, state.clone(), forcing, ["central"], zproc, zeff_unc if uncertain else zeff_known, bseed + 7919)
                    secs = time.time() - t0
                    store["sequences"] = np.asarray(ev.all_sequences, dtype=np.int16)
                    store[f"{belief}__m{month}__score"] = np.asarray(diag["scores"], float)
                    store[f"{belief}__m{month}__mean"] = ev.last_mean; store[f"{belief}__m{month}__std"] = ev.last_std
                    diags[belief] = (action, diag, secs)
                    timing.append({"cell_id": cell, "decision_month": month, "belief": belief, "seconds": secs})
                    print(f"    month {month:2d} {belief:11s} action={int(action.action_id)} dose={float(action.dose)} margin={diag['score_margin_to_second']:.6f} {secs:.1f}s", flush=True)
                    if belief == REFERENCE:
                        reference_action = action
                for belief in beliefs:
                    action, diag, secs = diags[belief]
                    cell_rows.append({"cell_id": cell, "decision_month": month, "belief": belief,
                                      "action_id": int(action.action_id), "action_dose": float(action.dose),
                                      "best_sequence_index": int(diag["best_sequence_index"]),
                                      "best_sequence_indices": json.dumps(diag["best_sequence_indices"]),
                                      "score_margin": float(diag["score_margin_to_second"]), "seconds": secs})
            outer_adapter.set_prediction_context(planning_date=date, pre_state_history=sh, pre_forcing_history=fh, forcing_sequence=forcing,
                                                 static=state.static, particles=1, seed=C.stable_seed(a.seed, "q1-outer-gp", cell, month))
            result, _ = outer.step_controlled(state, reference_action, forcing[0], np.asarray(draws.process_standard_normal[month], float),
                                              float(draws.efficacy_standard_normal[month]))
            state = result.state
        if a.max_decisions is None:
            C.atomic_csv(cfile, pd.DataFrame(cell_rows)); np.savez_compressed(sfile, **store)
        else:
            pd.DataFrame(cell_rows).to_csv(out / f"dryrun_{cell}.csv", index=False); np.savez_compressed(out / f"dryrun_{cell}_scores.npz", **store)
        rows += cell_rows
    pd.DataFrame(timing).to_csv(out / ("02_timing.csv" if a.max_decisions is None else "dryrun_timing.csv"), index=False)
    dry = a.max_decisions is not None
    shifts = summarise(out, pd.DataFrame(rows), cells, beliefs, lam0, dry)
    if not dry:
        report = {"status": "COMPLETE", "config": config, "bundle_params": int(hre.n_params),
                  "summary": summary_table(shifts).to_dict("records"), "elapsed_seconds": round(time.time() - t_start, 1),
                  "hre_device": a.hre_device, "threads": a.threads,
                  "machine": {"platform": platform.platform(), "processor": platform.processor(),
                              "python": platform.python_version(), "torch": torch.__version__}}
        (out / "04_report.json").write_text(json.dumps(report, indent=1, default=float))


def summarise(out, dec, cells, beliefs, lam0, dry):
    """Bound check for every comparison, decision and risk weight; lambda = lam0 must reproduce the planner's scores."""
    rows, worst_recon = [], 0.0
    for cell in cells:
        f = out / (f"dryrun_{cell}_scores.npz" if dry else f"cells/{cell}_scores.npz")
        if not f.is_file():
            continue
        z = np.load(f); seqs = z["sequences"]
        for m in sorted(dec.loc[dec.cell_id.eq(cell), "decision_month"].unique()):
            for b in beliefs:
                recon = z[f"{b}__m{m}__mean"] - lam0 * z[f"{b}__m{m}__std"]
                worst_recon = max(worst_recon, float(np.abs(recon - z[f"{b}__m{m}__score"]).max()))
            for lam in LAMBDAS:
                sc = {b: z[f"{b}__m{m}__mean"] - lam * z[f"{b}__m{m}__std"] for b in beliefs}
                for other, ref_name in COMPARISONS:
                    if other not in sc or ref_name not in sc:
                        continue
                    ref, oth = sc[ref_name], sc[other]
                    order = np.argsort(ref, kind="stable")[::-1]; best = int(order[0])
                    margin = float(ref[best] - ref[order[1]])
                    ob = int(np.argsort(oth, kind="stable")[::-1][0])
                    diff = (oth - ref) - (oth[best] - ref[best])
                    rows.append({"cell_id": cell, "decision_month": int(m), "lambda": lam, "comparison": f"{other}_vs_{ref_name}",
                                 "sequence_same": ob == best, "first_action_same": bool(seqs[ob][0] == seqs[best][0]),
                                 "margin_reference": margin, "max_anchored_shift": float(np.abs(diff).max()),
                                 "max_upward_anchored_shift": float(diff.max()),
                                 "ratio": float(np.abs(diff).max() / margin) if margin > 0 else float("inf"),
                                 "bound_holds": bool(diff.max() < margin), "regret": float(ref[best] - ref[ob])})
    shifts = pd.DataFrame(rows)
    shifts.to_csv(out / ("dryrun_shifts.csv" if dry else "03_shifts.csv"), index=False)
    print(f"max |mean - lambda sd - stored score| at lambda={lam0}: {worst_recon:.3e}", flush=True)
    if len(shifts):
        with pd.option_context("display.width", 220, "display.max_columns", 20):
            print(summary_table(shifts).round(6).to_string(index=False), flush=True)
    return shifts


def summary_table(shifts):
    return shifts.groupby(["lambda", "comparison"]).agg(
        decisions=("cell_id", "size"), first_actions_changed=("first_action_same", lambda s: int((~s).sum())),
        sequences_changed=("sequence_same", lambda s: int((~s).sum())), bound_fails=("bound_holds", lambda s: int((~s).sum())),
        median_shift=("max_anchored_shift", "median"), max_shift=("max_anchored_shift", "max"),
        median_margin=("margin_reference", "median"), max_ratio=("ratio", "max"), max_regret=("regret", "max")).reset_index()


if __name__ == "__main__":
    main()
