#!/usr/bin/env python3
"""Run PeatSim Stage 5B: spatial, paired, horizon-aligned policy evaluation.

This runner consumes the already-passed Stage 5A and Stage 5A.1 artefacts. It
makes only the bounded corrections agreed after Stage 5A.1:

1. robust-planner Monte Carlo seeds exclude the outer scenario;
2. the active 24-month control period is followed by a 12-month no-new-action
   tail, so the month-18 decision receives its complete 18-month response window;
3. a small 18-context nested-particle preflight automatically selects 512 or
   2048 exhaustive-planning particles; and
4. the main matrix uses 20 preregistered spatially diverse cells, three paired
   stochastic replicates and no-action/random/greedy/exhaustive policies.

The script writes exactly five upload-ready outputs and checkpoints every policy
rollout. Simulation results remain conditional on the frozen engineering priors;
they are not real-world causal treatment estimates.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import os
import platform
import random
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd

from peat_sim_fast_cem_v3 import FastFrozenLinearModelAdapter
from peat_sim_intervention_simulator_v2 import (
    ActionChoice,
    ActionContract,
    SimState,
    compute_state_statistics,
    estimate_residual_covariance,
    make_initial_state,
    monthly_forcing_climatology,
    sha256_file,
)
from peat_sim_stage5a_core_v1 import (
    ControlledPeatlandSimulator,
    ExogenousDraws,
    TrainingSupportModel,
)
from peat_sim_stage5a1_exhaustive_core_v1 import ExhaustiveSequenceEvaluator
from peat_sim_stage5b_core_v1 import (
    SCRIPT_VERSION as CORE_SCRIPT_VERSION,
    cell_clustered_bootstrap,
    choose_particle_count,
    compute_cell_model_error,
    corrected_planner_seed,
    json_safe,
    nested_particle_benchmark,
    paired_outer_seed,
    random_policy_seed,
    reconstruct_state_from_rollout,
    select_preflight_contexts,
    select_spatial_cells,
    stable_hash,
)
from run_peat_sim_first_mbrl_v2 import (
    choose_random_valid_action,
    make_forcing_sequence,
    read_table,
)

SCRIPT_VERSION = "2026-08-04-peat-sim-stage5b-runner-v1"
OUTPUT_NAMES = [
    "01_stage5b_protocol.json",
    "02_stage5b_particle_preflight.csv",
    "03_stage5b_cell_selection.csv",
    "04_stage5b_rollouts.csv",
    "05_stage5b_report.json",
]
POLICIES = ["no_action", "random_valid", "greedy_6m", "exhaustive_mpc"]
SCENARIOS = ["low", "central", "high"]


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(json_safe(value), handle, indent=2, ensure_ascii=False, allow_nan=False)
    os.replace(temporary, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def file_manifest(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "size_bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
    }


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return value


def configure(seed: int, threads: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32 - 1))
    count = str(max(1, int(threads)))
    os.environ["OMP_NUM_THREADS"] = count
    os.environ["MKL_NUM_THREADS"] = count
    os.environ["OPENBLAS_NUM_THREADS"] = count


def parse_args() -> argparse.Namespace:
    root = Path(os.environ.get("PEAT_SIM_ROOT", "."))
    parser = argparse.ArgumentParser(
        description="Run the horizon-corrected PeatSim Stage 5B policy matrix."
    )
    parser.add_argument("--project-root", type=Path, default=root)
    parser.add_argument("--contract", type=Path, default=root / "peat_sim_action_contract_v1.json")
    parser.add_argument(
        "--model",
        type=Path,
        default=root
        / "data/processed/world-models/observational-linear-closure-v2/models/selected_ridge_direct.joblib",
    )
    parser.add_argument(
        "--model-report",
        type=Path,
        default=root
        / "data/processed/world-models/observational-linear-closure-v2/model1_closure_report.json",
    )
    parser.add_argument(
        "--panel",
        type=Path,
        default=root
        / "data/processed/final-data-spine/master_panel_2018_01_to_2025_12.parquet",
    )
    parser.add_argument(
        "--transitions",
        type=Path,
        default=root / "data/processed/final-data-spine/transitions_eligible.parquet",
    )
    parser.add_argument(
        "--stage5a-report",
        type=Path,
        default=root / "outputs/stage5a_v1/05_stage5a_report.json",
    )
    parser.add_argument(
        "--stage5a1-report",
        type=Path,
        default=root / "outputs/stage5a1_exhaustive_v1/05_stage5a1_report.json",
    )
    parser.add_argument(
        "--stage5a1-top-sequences",
        type=Path,
        default=root / "outputs/stage5a1_exhaustive_v1/03_stage5a1_top_sequences.csv",
    )
    parser.add_argument(
        "--stage5a1-rollouts",
        type=Path,
        default=root / "outputs/stage5a1_exhaustive_v1/04_stage5a1_cem_vs_exhaustive_rollouts.csv",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=root / "outputs/stage5b_v1"
    )
    parser.add_argument("--start-date", type=str, default="2023-01-01")
    parser.add_argument("--cell-count", type=int, default=20)
    parser.add_argument("--stochastic-replicates", type=int, default=3)
    parser.add_argument("--initial-budget", type=float, default=1.0)
    parser.add_argument("--control-horizon-months", type=int, default=24)
    parser.add_argument("--evaluation-horizon-months", type=int, default=36)
    parser.add_argument("--planning-horizon-months", type=int, default=18)
    parser.add_argument("--decision-interval-months", type=int, default=6)
    parser.add_argument("--risk-aversion", type=float, default=0.35)
    parser.add_argument("--use-q10-term", action="store_true")
    parser.add_argument("--sequence-batch-size", type=int, default=128)
    parser.add_argument("--preflight-contexts-per-stratum", type=int, default=6)
    parser.add_argument(
        "--preflight-particles", type=int, nargs="+", default=[128, 512, 2048]
    )
    parser.add_argument("--candidate-particles", type=int, default=512)
    parser.add_argument("--reference-particles", type=int, default=2048)
    parser.add_argument("--minimum-particle-action-agreement", type=float, default=0.90)
    parser.add_argument("--maximum-p95-particle-relative-regret", type=float, default=0.01)
    parser.add_argument("--fast-validation-rows", type=int, default=4096)
    parser.add_argument("--fast-validation-tolerance", type=float, default=1e-10)
    parser.add_argument("--residual-max-rows", type=int, default=100000)
    parser.add_argument("--support-max-rows", type=int, default=200000)
    parser.add_argument("--support-train-end", type=str, default="2022-12-31")
    parser.add_argument("--support-shrinkage", type=float, default=0.10)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260804)
    parser.add_argument("--threads", type=int, default=1)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--overwrite", action="store_true")
    group.add_argument("--resume", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    required = [
        args.contract,
        args.model,
        args.model_report,
        args.panel,
        args.transitions,
        args.stage5a_report,
        args.stage5a1_report,
        args.stage5a1_top_sequences,
        args.stage5a1_rollouts,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required inputs: " + "; ".join(missing))
    if args.evaluation_horizon_months < args.control_horizon_months:
        raise ValueError("Evaluation horizon cannot be shorter than control horizon")
    final_decision = args.control_horizon_months - args.decision_interval_months
    if args.evaluation_horizon_months < final_decision + args.planning_horizon_months:
        raise ValueError(
            "Evaluation horizon does not cover the full planning window of the final decision"
        )
    if args.control_horizon_months % args.decision_interval_months != 0:
        raise ValueError("Control horizon must be divisible by decision interval")
    if args.planning_horizon_months % args.decision_interval_months != 0:
        raise ValueError("Planning horizon must be divisible by decision interval")
    if args.cell_count < 3 or args.stochastic_replicates < 1:
        raise ValueError("Stage 5B requires at least three cells and one replicate")
    if sorted(set(args.preflight_particles)) != sorted(args.preflight_particles):
        raise ValueError("Preflight particle counts must be unique and ascending")
    if args.reference_particles not in args.preflight_particles:
        raise ValueError("Reference particle count must be included in preflight counts")
    if args.candidate_particles not in args.preflight_particles:
        raise ValueError("Candidate particle count must be included in preflight counts")


def make_simulator(
    model: FastFrozenLinearModelAdapter,
    contract: ActionContract,
    state_std: Mapping[str, float],
    state_bounds: Mapping[str, tuple[float, float]],
    covariance: np.ndarray,
    scenario: str,
    seed: int,
) -> ControlledPeatlandSimulator:
    return ControlledPeatlandSimulator(
        model=model,
        contract=contract,
        state_std=state_std,
        state_bounds=state_bounds,
        residual_covariance=covariance,
        scenario=scenario,
        seed=int(seed),
    )


def initial_row_for_cell(panel: pd.DataFrame, cell_id: str, start_date: str) -> pd.Series:
    frame = panel.copy()
    dates = pd.to_datetime(frame["date"], errors="coerce")
    target = pd.Timestamp(start_date)
    available = dates.dropna().sort_values().unique()
    if len(available) == 0:
        raise ValueError("Panel has no valid dates")
    nearest = pd.Timestamp(min(available, key=lambda value: abs(pd.Timestamp(value) - target)))
    selected = frame[(frame["cell_id"].astype(str) == str(cell_id)) & (dates == nearest)]
    if len(selected) != 1:
        raise ValueError(
            f"Expected one initial row for cell={cell_id} date={nearest}; found {len(selected)}"
        )
    return selected.iloc[0]


def rollout_row(
    policy: str,
    scenario: str,
    replicate: int,
    outer_seed: int,
    state: SimState,
    simulator: ControlledPeatlandSimulator,
    support: TrainingSupportModel,
    forcing: Mapping[str, float],
    process_hash: str,
    efficacy_hash: str,
    phase: str,
    action: ActionChoice | None = None,
    result: Any | None = None,
    components: Mapping[str, Any] | None = None,
    planner_seed: int | None = None,
    planner_diagnostics: Mapping[str, Any] | None = None,
    decision_allowed: bool = False,
) -> dict[str, Any]:
    support_values = support.score(simulator._feature_dict(state, forcing))
    row: dict[str, Any] = {
        "policy": policy,
        "scenario": scenario,
        "replicate": int(replicate),
        "outer_seed": int(outer_seed),
        "cell_id": str(state.cell_id),
        "month_index": int(state.month_index),
        "date": str(state.date),
        "phase": phase,
        "decision_allowed": bool(decision_allowed),
        "action_id": None if action is None else int(action.action_id),
        "action_dose": None if action is None else float(action.dose),
        "action_subtype": None if action is None else str(action.subtype),
        "action_valid": None if result is None else bool(result.action_valid),
        "invalid_reason": None if result is None else result.invalid_reason,
        "action_cost": 0.0 if result is None else float(result.action_cost),
        "step_reward": 0.0 if result is None else float(result.reward),
        "cumulative_reward": float(state.cumulative_reward),
        "budget_remaining": float(state.budget_remaining),
        "invalid_action_count": int(state.invalid_action_count),
        "clip_count": int(state.clip_count),
        "clipped_targets": "[]" if result is None else json.dumps(sorted(result.clipped_targets)),
        "health_before": None if components is None else float(components["health_before"]),
        "health_after": float(simulator.health_score(state)),
        "health_change": 0.0 if components is None else float(components["health_change"]),
        "action_cost_penalty": 0.0 if components is None else float(components["action_cost_penalty"]),
        "invalid_penalty": 0.0 if components is None else float(components["invalid_penalty"]),
        "clipping_penalty": 0.0 if components is None else float(components["clipping_penalty"]),
        "realised_efficacy": None if components is None else components["realised_efficacy"],
        "process_draw_hash": process_hash,
        "efficacy_draw_hash": efficacy_hash,
        "planner_seed": planner_seed,
        "planner_score": None if planner_diagnostics is None else float(planner_diagnostics["best_score"]),
        "planner_score_margin_to_second": (
            None if planner_diagnostics is None else planner_diagnostics.get("score_margin_to_second")
        ),
        "planner_sequence_indices": (
            None
            if planner_diagnostics is None
            else json.dumps(planner_diagnostics["best_sequence_indices"])
        ),
        "planner_sequence_labels": (
            None
            if planner_diagnostics is None
            else json.dumps(planner_diagnostics["best_sequence_labels"])
        ),
        "planner_particles": (
            None if planner_diagnostics is None else int(planner_diagnostics["particles"])
        ),
        "planner_sequence_space_size": (
            None
            if planner_diagnostics is None
            else int(planner_diagnostics["sequence_space_size"])
        ),
        **support_values,
    }
    for name, value in state.dynamic.items():
        row[name] = float(value)
    for name, value in state.latent.items():
        row[f"latent_{name}"] = float(value)
    return row


def run_policy(
    policy: str,
    scenario: str,
    replicate: int,
    initial_state: SimState,
    draws: ExogenousDraws,
    model: FastFrozenLinearModelAdapter,
    contract: ActionContract,
    state_std: Mapping[str, float],
    state_bounds: Mapping[str, tuple[float, float]],
    covariance: np.ndarray,
    climatology: Mapping[int, Mapping[str, float]],
    support: TrainingSupportModel,
    planner_particles: int,
    args: argparse.Namespace,
) -> pd.DataFrame:
    outer_seed = paired_outer_seed(args.seed, initial_state.cell_id, replicate)
    simulator = make_simulator(
        model,
        contract,
        state_std,
        state_bounds,
        covariance,
        scenario,
        outer_seed + 17,
    )
    choices = contract.enabled_choices(include_scenario_only=False)
    random_rng = np.random.default_rng(
        random_policy_seed(args.seed, initial_state.cell_id, replicate)
    )
    exhaustive = ExhaustiveSequenceEvaluator(
        contract=contract,
        planning_horizon_months=args.planning_horizon_months,
        decision_interval_months=args.decision_interval_months,
        particles=planner_particles,
        risk_aversion=args.risk_aversion,
        seed=args.seed,
        use_q10_term=args.use_q10_term,
        batch_size=args.sequence_batch_size,
    )
    greedy = ExhaustiveSequenceEvaluator(
        contract=contract,
        planning_horizon_months=args.decision_interval_months,
        decision_interval_months=args.decision_interval_months,
        particles=planner_particles,
        risk_aversion=args.risk_aversion,
        seed=args.seed,
        use_q10_term=args.use_q10_term,
        batch_size=args.sequence_batch_size,
    )
    robust_scenarios = list(SCENARIOS)
    state = initial_state.clone()
    initial_forcing = make_forcing_sequence(state, 1, climatology)[0]
    rows = [
        rollout_row(
            policy,
            scenario,
            replicate,
            outer_seed,
            state,
            simulator,
            support,
            initial_forcing,
            draws.process_hash,
            draws.efficacy_hash,
            phase="initial",
        )
    ]

    for month in range(args.evaluation_horizon_months):
        phase = "control" if month < args.control_horizon_months else "evaluation_tail"
        forcing_sequence = make_forcing_sequence(
            state,
            max(args.planning_horizon_months, args.decision_interval_months),
            climatology,
        )
        decision_allowed = (
            month < args.control_horizon_months
            and month % args.decision_interval_months == 0
        )
        planner_seed: int | None = None
        diagnostics: dict[str, Any] | None = None
        if not decision_allowed or policy == "no_action":
            action = ActionChoice(0, 0.0)
        elif policy == "random_valid":
            action = choose_random_valid_action(simulator, state, choices, random_rng)
        elif policy == "greedy_6m":
            planner_seed = corrected_planner_seed(
                args.seed, state.cell_id, replicate, month
            )
            action, diagnostics, _ = greedy.benchmark(
                simulator,
                state,
                forcing_sequence[: args.decision_interval_months],
                robust_scenarios,
                planner_seed,
                comparator_sequence=None,
                top_k=2,
            )
        elif policy == "exhaustive_mpc":
            planner_seed = corrected_planner_seed(
                args.seed, state.cell_id, replicate, month
            )
            action, diagnostics, _ = exhaustive.benchmark(
                simulator,
                state,
                forcing_sequence,
                robust_scenarios,
                planner_seed,
                comparator_sequence=None,
                top_k=2,
            )
        else:
            raise ValueError(f"Unknown policy {policy!r}")

        result, components = simulator.step_controlled(
            state,
            action,
            forcing_sequence[0],
            draws.process_standard_normal[month],
            draws.efficacy_standard_normal[month],
        )
        state = result.state
        next_forcing = make_forcing_sequence(state, 1, climatology)[0]
        rows.append(
            rollout_row(
                policy,
                scenario,
                replicate,
                outer_seed,
                state,
                simulator,
                support,
                next_forcing,
                draws.process_hash,
                draws.efficacy_hash,
                phase=phase,
                action=action,
                result=result,
                components=components,
                planner_seed=planner_seed,
                planner_diagnostics=diagnostics,
                decision_allowed=decision_allowed,
            )
        )
    return pd.DataFrame(rows)


def summarise_rollouts(
    rollouts: pd.DataFrame,
    contract: ActionContract,
    initial_budget: float,
    horizons: Sequence[int] = (24, 36),
) -> pd.DataFrame:
    discount = float(contract.reward["discount"])
    terminal_weight = float(contract.reward["terminal_health_weight"])
    rows: list[dict[str, Any]] = []
    keys = ["policy", "scenario", "replicate", "outer_seed", "cell_id"]
    for key_values, group in rollouts.groupby(keys, sort=False):
        key = dict(zip(keys, key_values))
        group = group.sort_values("month_index")
        for horizon in horizons:
            current = group[
                (pd.to_numeric(group["month_index"]) > 0)
                & (pd.to_numeric(group["month_index"]) <= int(horizon))
            ].copy()
            terminal = group[pd.to_numeric(group["month_index"]) == int(horizon)]
            if len(current) != int(horizon) or len(terminal) != 1:
                raise ValueError(
                    f"Incomplete rollout for {key} at horizon {horizon}: "
                    f"steps={len(current)} terminal={len(terminal)}"
                )
            rewards = pd.to_numeric(current["step_reward"], errors="raise").to_numpy(float)
            discounted = float(
                np.sum((discount ** np.arange(int(horizon))) * rewards)
            )
            terminal_health = float(terminal.iloc[0]["health_after"])
            terminal_contribution = float(
                (discount**int(horizon)) * terminal_weight * terminal_health
            )
            action_rows = current[pd.to_numeric(current["action_id"], errors="coerce").fillna(0) != 0]
            rows.append(
                {
                    **key,
                    "horizon_months": int(horizon),
                    "discounted_step_return": discounted,
                    "terminal_health": terminal_health,
                    "terminal_health_contribution": terminal_contribution,
                    "planner_aligned_objective": discounted + terminal_contribution,
                    "cumulative_reward": float(current.iloc[-1]["cumulative_reward"]),
                    "budget_remaining": float(current.iloc[-1]["budget_remaining"]),
                    "budget_spent": float(initial_budget - current.iloc[-1]["budget_remaining"]),
                    "intervention_count": int(len(action_rows)),
                    "invalid_action_count": int(current.iloc[-1]["invalid_action_count"]),
                    "clip_count": int(current.iloc[-1]["clip_count"]),
                    "outside_q995_fraction": float(
                        pd.to_numeric(current["support_outside_q995"], errors="coerce").mean()
                    ),
                    "outside_q999_fraction": float(
                        pd.to_numeric(current["support_outside_q999"], errors="coerce").mean()
                    ),
                    "max_support_percentile": float(
                        pd.to_numeric(current["support_empirical_percentile"], errors="coerce").max()
                    ),
                    "action_sequence": json.dumps(
                        [
                            {
                                "decision_month": int(row.month_index) - 1,
                                "action_id": int(row.action_id),
                                "dose": float(row.action_dose),
                                "subtype": str(row.action_subtype),
                            }
                            for row in action_rows.itertuples()
                        ]
                    ),
                }
            )
    return pd.DataFrame(rows)


def pairing_checks(summary: pd.DataFrame, rollouts: pd.DataFrame) -> dict[str, Any]:
    policy_mismatches: list[dict[str, Any]] = []
    scenario_mismatches: list[dict[str, Any]] = []
    for keys, group in summary.groupby(["cell_id", "scenario", "replicate"]):
        if group["outer_seed"].nunique() != 1:
            policy_mismatches.append(
                {"cell_id": keys[0], "scenario": keys[1], "replicate": int(keys[2])}
            )
    for keys, group in summary.groupby(["cell_id", "replicate", "policy"]):
        if group["outer_seed"].nunique() != 1:
            scenario_mismatches.append(
                {"cell_id": keys[0], "replicate": int(keys[1]), "policy": keys[2]}
            )

    month_zero = rollouts[
        (pd.to_numeric(rollouts["month_index"]) == 1)
        & (rollouts["policy"].isin(["greedy_6m", "exhaustive_mpc"]))
    ].copy()
    invariant_failures: list[dict[str, Any]] = []
    for keys, group in month_zero.groupby(["cell_id", "replicate", "policy"]):
        action_pairs = set(
            zip(
                pd.to_numeric(group["action_id"], errors="coerce").astype(int),
                pd.to_numeric(group["action_dose"], errors="coerce").round(12),
            )
        )
        planner_seeds = set(pd.to_numeric(group["planner_seed"], errors="coerce").astype(int))
        if len(action_pairs) != 1 or len(planner_seeds) != 1:
            invariant_failures.append(
                {
                    "cell_id": keys[0],
                    "replicate": int(keys[1]),
                    "policy": keys[2],
                    "action_pairs": sorted(action_pairs),
                    "planner_seeds": sorted(planner_seeds),
                }
            )
    return {
        "status": (
            "PASS"
            if not policy_mismatches and not scenario_mismatches and not invariant_failures
            else "FAIL"
        ),
        "policy_outer_seed_mismatches": policy_mismatches,
        "scenario_outer_seed_mismatches": scenario_mismatches,
        "month_zero_robust_planner_invariance_failures": invariant_failures,
    }


def main() -> None:
    args = parse_args()
    configure(args.seed, args.threads)
    started = time.perf_counter()
    report_path = args.output_dir / OUTPUT_NAMES[-1]
    try:
        validate_args(args)
        if args.output_dir.exists() and args.overwrite:
            shutil.rmtree(args.output_dir)
        elif args.output_dir.exists() and not args.resume:
            raise FileExistsError(
                f"Output directory exists: {args.output_dir}; use --overwrite or --resume"
            )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        checkpoints = args.output_dir / "_checkpoints"
        checkpoints.mkdir(parents=True, exist_ok=True)

        print("[1/7] Verifying Stage 5A/5A.1 and writing frozen protocol", flush=True)
        stage5a = load_json(args.stage5a_report)
        stage5a1 = load_json(args.stage5a1_report)
        if stage5a.get("status") != "PASS" or stage5a.get("stage_decision") != "READY_FOR_STAGE_5B":
            raise RuntimeError("Stage 5A must have passed and declared READY_FOR_STAGE_5B")
        if stage5a1.get("status") != "PASS":
            raise RuntimeError("Stage 5A.1 must have status=PASS")
        if "USE_EXHAUSTIVE_MPC_PRIMARY" not in str(stage5a1.get("stage_decision")):
            raise RuntimeError("Stage 5A.1 did not select exhaustive MPC as primary")

        protocol = {
            "status": "PREREGISTERED_BEFORE_STAGE5B_POLICY_RESULTS",
            "script_version": SCRIPT_VERSION,
            "core_script_version": CORE_SCRIPT_VERSION,
            "generated_at_utc": dt.datetime.now(dt.timezone.utc),
            "scientific_label": "STAGE_5B_SPATIAL_PAIRED_HORIZON_ALIGNED_POLICY_EVALUATION",
            "frozen_inputs": {
                "stage5a_report": file_manifest(args.stage5a_report),
                "stage5a1_report": file_manifest(args.stage5a1_report),
                "stage5a1_top_sequences": file_manifest(args.stage5a1_top_sequences),
                "stage5a1_rollouts": file_manifest(args.stage5a1_rollouts),
            },
            "not_claimed": [
                "The intervention priors are not identified causal effects.",
                "The exhaustive optimum is conditional on finite Monte Carlo particles.",
                "The resulting policy is not validated for real-world deployment.",
                "A simulated policy advantage is not evidence of an observed restoration treatment effect.",
            ],
            "bounded_corrections": {
                "planner_seed_excludes_outer_scenario": True,
                "robust_planner_scenarios": list(SCENARIOS),
                "active_control_horizon_months": args.control_horizon_months,
                "evaluation_horizon_months": args.evaluation_horizon_months,
                "tail_has_no_new_actions": True,
                "final_decision_month": args.control_horizon_months - args.decision_interval_months,
                "final_decision_full_window_end": (
                    args.control_horizon_months
                    - args.decision_interval_months
                    + args.planning_horizon_months
                ),
            },
            "particle_preflight": {
                "context_selection": "six smallest, six median-nearest and six largest rank1-rank2 exhaustive margins",
                "nested_particle_counts": args.preflight_particles,
                "candidate_particles": args.candidate_particles,
                "reference_particles": args.reference_particles,
                "selection_rule": {
                    "minimum_first_action_agreement": args.minimum_particle_action_agreement,
                    "maximum_p95_relative_regret": args.maximum_p95_particle_relative_regret,
                    "fallback": args.reference_particles,
                },
            },
            "main_matrix": {
                "cells": args.cell_count,
                "cell_selection": "deterministic robust-scaled maximin before policy execution",
                "outer_scenarios": list(SCENARIOS),
                "paired_stochastic_replicates": args.stochastic_replicates,
                "policies": list(POLICIES),
                "primary_policy": "exhaustive_mpc",
                "planning_horizon_months": args.planning_horizon_months,
                "decision_interval_months": args.decision_interval_months,
                "control_horizon_months": args.control_horizon_months,
                "evaluation_horizon_months": args.evaluation_horizon_months,
            },
            "primary_statistics": {
                "independent_cluster": "cell_id",
                "seed_handling": "average paired replicate differences within cell before bootstrap",
                "bootstrap_replicates": args.bootstrap_replicates,
                "primary_metric": "36-month planner_aligned_objective",
                "secondary_metrics": [
                    "24-month planner_aligned_objective",
                    "terminal_health",
                    "budget_spent",
                    "intervention_count",
                    "support exceedance",
                ],
            },
        }
        atomic_json(args.output_dir / OUTPUT_NAMES[0], protocol)

        print("[2/7] Loading frozen model, panel, covariance and support model", flush=True)
        contract = ActionContract(args.contract)
        model = FastFrozenLinearModelAdapter(args.model, args.model_report)
        panel = read_table(args.panel)
        transitions = read_table(args.transitions)
        fast_validation = model.validate_fast_path(
            transitions,
            rows=args.fast_validation_rows,
            seed=args.seed,
            tolerance=args.fast_validation_tolerance,
        )
        state_std, state_bounds = compute_state_statistics(panel, model.target_names)
        covariance, residual_summary = estimate_residual_covariance(
            transitions,
            model,
            max_rows=args.residual_max_rows,
            seed=args.seed,
        )
        climatology = monthly_forcing_climatology(panel)
        support = TrainingSupportModel.fit(
            panel,
            model.feature_names,
            train_end=args.support_train_end,
            max_rows=args.support_max_rows,
            seed=args.seed,
            shrinkage=args.support_shrinkage,
        )

        print("[3/7] Running bounded nested-particle preflight", flush=True)
        top_sequences = pd.read_csv(args.stage5a1_top_sequences, low_memory=False)
        previous_rollouts = pd.read_csv(args.stage5a1_rollouts, low_memory=False)
        contexts = select_preflight_contexts(
            top_sequences, count_per_stratum=args.preflight_contexts_per_stratum
        )
        preflight_rows: list[dict[str, Any]] = []
        for row in contexts.itertuples(index=False):
            state = reconstruct_state_from_rollout(
                panel=panel,
                rollout=previous_rollouts,
                model=model,
                contract=contract,
                state_std=state_std,
                state_bounds=state_bounds,
                covariance=covariance,
                climatology=climatology,
                cell_id=str(row.cell_id),
                scenario=str(row.scenario),
                evaluation_seed=int(row.seed),
                target_month=int(row.month_index),
                initial_budget=args.initial_budget,
            )
            simulator = make_simulator(
                model,
                contract,
                state_std,
                state_bounds,
                covariance,
                str(row.scenario),
                int(row.seed) + 17,
            )
            forcing = make_forcing_sequence(
                state, args.planning_horizon_months, climatology
            )
            planner_seed = corrected_planner_seed(
                args.seed, str(row.cell_id), int(row.seed), int(row.month_index)
            )
            nested = nested_particle_benchmark(
                contract=contract,
                simulator=simulator,
                state=state,
                forcing_sequence=forcing,
                scenarios=SCENARIOS,
                benchmark_seed=planner_seed,
                planning_horizon_months=args.planning_horizon_months,
                decision_interval_months=args.decision_interval_months,
                risk_aversion=args.risk_aversion,
                use_q10_term=args.use_q10_term,
                particle_counts=args.preflight_particles,
                batch_size=args.sequence_batch_size,
            )
            for item in nested:
                preflight_rows.append(
                    {
                        "preflight_context_index": int(row.preflight_context_index),
                        "margin_stratum": str(row.margin_stratum),
                        "source_best_second_margin": float(row.margin),
                        "cell_id": str(row.cell_id),
                        "outer_scenario": str(row.scenario),
                        "source_seed": int(row.seed),
                        "decision_month": int(row.month_index),
                        "planner_seed_excludes_outer_scenario": True,
                        **item,
                    }
                )
            print(
                f"  preflight {int(row.preflight_context_index)+1}/{len(contexts)} "
                f"cell={row.cell_id} scenario={row.scenario} month={row.month_index}",
                flush=True,
            )
        preflight = pd.DataFrame(preflight_rows)
        selected_particles, particle_decision = choose_particle_count(
            preflight,
            candidate=args.candidate_particles,
            reference=args.reference_particles,
            minimum_action_agreement=args.minimum_particle_action_agreement,
            maximum_p95_relative_regret=args.maximum_p95_particle_relative_regret,
        )
        atomic_csv(args.output_dir / OUTPUT_NAMES[1], preflight)

        print(
            f"[4/7] Selecting {args.cell_count} spatially diverse cells before policy execution",
            flush=True,
        )
        model_errors = compute_cell_model_error(transitions, model, state_std)
        central_simulator = make_simulator(
            model,
            contract,
            state_std,
            state_bounds,
            covariance,
            "central",
            args.seed,
        )
        cell_selection = select_spatial_cells(
            panel,
            model_errors,
            central_simulator,
            start_date=args.start_date,
            count=args.cell_count,
        )
        cell_selection["selected_planner_particles"] = int(selected_particles)
        atomic_csv(args.output_dir / OUTPUT_NAMES[2], cell_selection)

        print("[5/7] Running checkpointed Stage 5B policy matrix", flush=True)
        all_rollouts: list[pd.DataFrame] = []
        total_jobs = args.cell_count * len(SCENARIOS) * args.stochastic_replicates * len(POLICIES)
        completed = 0
        for cell in cell_selection.itertuples(index=False):
            initial = make_initial_state(
                initial_row_for_cell(panel, str(cell.cell_id), args.start_date),
                budget=args.initial_budget,
            )
            for replicate in range(args.stochastic_replicates):
                outer_seed = paired_outer_seed(args.seed, str(cell.cell_id), replicate)
                draws = ExogenousDraws.generate(
                    args.evaluation_horizon_months,
                    len(model.target_names),
                    outer_seed,
                )
                for scenario in SCENARIOS:
                    for policy in POLICIES:
                        key = stable_hash(
                            cell.cell_id,
                            scenario,
                            replicate,
                            policy,
                            selected_particles,
                            args.control_horizon_months,
                            args.evaluation_horizon_months,
                            args.planning_horizon_months,
                            args.seed,
                        )[:20]
                        checkpoint = checkpoints / f"{key}.csv"
                        if args.resume and checkpoint.is_file():
                            frame = pd.read_csv(checkpoint, low_memory=False)
                        else:
                            frame = run_policy(
                                policy=policy,
                                scenario=scenario,
                                replicate=replicate,
                                initial_state=initial,
                                draws=draws,
                                model=model,
                                contract=contract,
                                state_std=state_std,
                                state_bounds=state_bounds,
                                covariance=covariance,
                                climatology=climatology,
                                support=support,
                                planner_particles=selected_particles,
                                args=args,
                            )
                            atomic_csv(checkpoint, frame)
                        all_rollouts.append(frame)
                        completed += 1
                        print(
                            f"  completed {completed}/{total_jobs}: "
                            f"cell={cell.cell_id} rep={replicate} scenario={scenario} policy={policy}",
                            flush=True,
                        )
        rollouts = pd.concat(all_rollouts, ignore_index=True)
        atomic_csv(args.output_dir / OUTPUT_NAMES[3], rollouts)

        print("[6/7] Computing paired cell-clustered policy evidence", flush=True)
        summary = summarise_rollouts(
            rollouts,
            contract,
            initial_budget=args.initial_budget,
            horizons=(args.control_horizon_months, args.evaluation_horizon_months),
        )
        pairing = pairing_checks(summary, rollouts)
        bootstrap = cell_clustered_bootstrap(
            summary=summary,
            primary_policy="exhaustive_mpc",
            baselines=["no_action", "random_valid", "greedy_6m"],
            metrics=[
                "planner_aligned_objective",
                "terminal_health",
                "budget_spent",
                "intervention_count",
                "outside_q995_fraction",
            ],
            horizons=[args.control_horizon_months, args.evaluation_horizon_months],
            scenarios=SCENARIOS,
            replicates=args.bootstrap_replicates,
            seed=args.seed + 900_000,
        )

        print("[7/7] Applying hard integrity gates and writing report", flush=True)
        numeric = rollouts.select_dtypes(include=[np.number])
        essential_columns = [
            "month_index",
            "cumulative_reward",
            "budget_remaining",
            "health_after",
            *model.target_names,
            *[f"latent_{name}" for name in contract.latent_names],
        ]
        finite_essential = bool(
            np.isfinite(
                rollouts[essential_columns].apply(pd.to_numeric, errors="coerce").to_numpy(float)
            ).all()
        )
        expected_rows = (
            args.cell_count
            * len(SCENARIOS)
            * args.stochastic_replicates
            * len(POLICIES)
            * (args.evaluation_horizon_months + 1)
        )
        hard_checks = {
            "stage5a_passed": stage5a.get("status") == "PASS",
            "stage5a1_passed": stage5a1.get("status") == "PASS",
            "fast_affine_validation_passed": fast_validation.get("status") == "PASS",
            "particle_preflight_complete": len(preflight)
            == len(contexts) * len(args.preflight_particles),
            "expected_cell_count_selected": len(cell_selection) == args.cell_count,
            "expected_rollout_rows": len(rollouts) == expected_rows,
            "essential_values_finite": finite_essential,
            "paired_noise_and_month_zero_invariance": pairing["status"] == "PASS",
            "no_invalid_executed_actions": int(
                sum(
                    1
                    for value in rollouts["action_valid"]
                    if not (pd.isna(value) or bool(value))
                )
            )
            == 0,
            "full_final_decision_window_observed": args.evaluation_horizon_months
            >= (
                args.control_horizon_months
                - args.decision_interval_months
                + args.planning_horizon_months
            ),
        }
        hard_failures = [name for name, passed in hard_checks.items() if not passed]
        status = "FAIL" if hard_failures else "PASS"
        stage_decision = (
            "BLOCK_FURTHER_ANALYSIS"
            if hard_failures
            else "STAGE5B_COMPLETE_READY_FOR_STAGE6_ABLATIONS_AND_FINAL_INTERPRETATION"
        )

        warnings: list[str] = []
        if selected_particles == args.reference_particles:
            warnings.append(
                "The 512-particle candidate failed the preflight rule; the main matrix used the 2048-particle reference."
            )
        if int(rollouts["clip_count"].max()) > 0:
            warnings.append("At least one policy trajectory clipped a state variable; inspect scenario and cell diagnostics.")
        if bool(rollouts["support_outside_q995"].any()):
            warnings.append("At least one simulated transition exceeded the empirical 99.5% training-support threshold.")

        policy_summary = (
            summary.groupby(["policy", "scenario", "horizon_months"], as_index=False)
            .agg(
                cells=("cell_id", "nunique"),
                rollouts=("cell_id", "size"),
                mean_planner_aligned_objective=("planner_aligned_objective", "mean"),
                mean_terminal_health=("terminal_health", "mean"),
                mean_budget_spent=("budget_spent", "mean"),
                mean_intervention_count=("intervention_count", "mean"),
                mean_outside_q995_fraction=("outside_q995_fraction", "mean"),
            )
            .to_dict("records")
        )
        report = {
            "status": status,
            "script_version": SCRIPT_VERSION,
            "core_script_version": CORE_SCRIPT_VERSION,
            "generated_at_utc": dt.datetime.now(dt.timezone.utc),
            "elapsed_seconds": float(time.perf_counter() - started),
            "scientific_label": protocol["scientific_label"],
            "stage_decision": stage_decision,
            "not_claimed": protocol["not_claimed"],
            "inputs": {
                "contract": file_manifest(args.contract),
                "model": model.manifest(),
                "panel": {**file_manifest(args.panel), "rows": int(len(panel))},
                "transitions": {
                    **file_manifest(args.transitions),
                    "rows": int(len(transitions)),
                },
                "stage5a_report": file_manifest(args.stage5a_report),
                "stage5a1_report": file_manifest(args.stage5a1_report),
                "stage5a1_top_sequences": file_manifest(args.stage5a1_top_sequences),
                "stage5a1_rollouts": file_manifest(args.stage5a1_rollouts),
            },
            "parameters": vars(args),
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "joblib": joblib.__version__,
            },
            "protocol": protocol,
            "fast_path_validation": fast_validation,
            "residual_uncertainty": residual_summary,
            "training_support": support.manifest(),
            "particle_preflight_decision": particle_decision,
            "selected_planner_particles": int(selected_particles),
            "cell_selection_summary": {
                "cells": int(len(cell_selection)),
                "method": "deterministic_robust_scaled_maximin",
                "cell_ids": cell_selection["cell_id"].astype(str).tolist(),
                "feature_ranges": {
                    column: {
                        "minimum": float(pd.to_numeric(cell_selection[column]).min()),
                        "median": float(pd.to_numeric(cell_selection[column]).median()),
                        "maximum": float(pd.to_numeric(cell_selection[column]).max()),
                    }
                    for column in [
                        "bare_peat_fraction",
                        "drainage_fraction",
                        "ndvi",
                        "ndwi",
                        "elevation_m",
                        "slope_deg",
                        "initial_health",
                        "model_residual_nrmse",
                        "restoration_need",
                    ]
                },
            },
            "pairing_and_seed_correction": pairing,
            "policy_summary": policy_summary,
            "paired_cell_clustered_bootstrap": bootstrap,
            "rollout_integrity": {
                "expected_rows": int(expected_rows),
                "actual_rows": int(len(rollouts)),
                "invalid_action_rows": int(
                    sum(
                        1
                        for value in rollouts["action_valid"]
                        if not (pd.isna(value) or bool(value))
                    )
                ),
                "maximum_clip_count": int(rollouts["clip_count"].max()),
                "outside_q995_rows": int(rollouts["support_outside_q995"].sum()),
                "outside_q999_rows": int(rollouts["support_outside_q999"].sum()),
            },
            "hard_checks": hard_checks,
            "hard_failures": hard_failures,
            "warnings": warnings,
            "next_decision": (
                "Interpret the Stage 5B spatial policy evidence. If integrity gates pass, proceed to uncertainty, world-model, data-efficiency and nonstationarity ablations without changing the frozen action contract or rewards in response to policy outcomes."
            ),
        }
        report["output_files"] = {
            OUTPUT_NAMES[index]: file_manifest(args.output_dir / OUTPUT_NAMES[index])
            for index in range(4)
        }
        atomic_json(report_path, report)
        print(f"status={status}", flush=True)
        print(f"stage_decision={stage_decision}", flush=True)
        print(f"selected_planner_particles={selected_particles}", flush=True)
        print(f"output_dir={args.output_dir}", flush=True)

    except Exception as exc:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        failure = {
            "status": "FAIL",
            "script_version": SCRIPT_VERSION,
            "core_script_version": CORE_SCRIPT_VERSION,
            "generated_at_utc": dt.datetime.now(dt.timezone.utc),
            "elapsed_seconds": float(time.perf_counter() - started),
            "parameters": vars(args),
            "exception": {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            },
            "existing_outputs": {
                path.name: file_manifest(path)
                for path in args.output_dir.glob("*")
                if path.is_file()
            },
        }
        atomic_json(report_path, failure)
        print(f"status=FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == "__main__":
    main()
