#!/usr/bin/env python3
"""Run PeatSim Simulator-v1 falsification and the first actual MBRL experiment.

Outputs (exactly five):
  01_action_contract_resolved.json
  02_simulator_falsification_report.json
  03_simulator_trajectory_checks.csv
  04_first_mbrl_rollouts.csv
  05_first_mbrl_report.json

The first policy is risk-sensitive model-predictive control using categorical
cross-entropy method (CEM). The controller plans through the frozen
observational transition model plus bounded intervention priors. It does not
claim that the intervention priors are learned causal effects.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import math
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

from peat_sim_intervention_simulator_v2 import (
    SCRIPT_VERSION as SIMULATOR_SCRIPT_VERSION,
    ActionChoice,
    ActionContract,
    CategoricalCEMPlanner,
    FrozenModelAdapter,
    PeatlandSimulator,
    SimState,
    compute_state_statistics,
    estimate_residual_covariance,
    forcing_sequence_from_climatology,
    json_safe,
    make_initial_state,
    monthly_forcing_climatology,
    select_representative_initial_rows,
    sha256_file,
)


SCRIPT_VERSION = "2026-08-03-peat-sim-first-mbrl-v2-linearworldmodel-adapter"
OUTPUT_NAMES = [
    "01_action_contract_resolved.json",
    "02_simulator_falsification_report.json",
    "03_simulator_trajectory_checks.csv",
    "04_first_mbrl_rollouts.csv",
    "05_first_mbrl_report.json",
]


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




def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix in {".csv", ".txt"}:
        return pd.read_csv(path, low_memory=False)
    raise ValueError(f"Unsupported table format for {path}; use Parquet or CSV")

def file_manifest(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "rows": int(sum(1 for _ in path.open("rb")) - 1) if path.suffix == ".csv" else None,
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def configure(seed: int, threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(threads))


def parse_args() -> argparse.Namespace:
    project_root = Path(os.environ.get("PEAT_SIM_ROOT", "."))
    parser = argparse.ArgumentParser(description="Falsify PeatSim Simulator-v1 and run first MPC/CEM MBRL experiment.")
    parser.add_argument("--project-root", type=Path, default=project_root)
    parser.add_argument(
        "--contract",
        type=Path,
        default=project_root / "peat_sim_action_contract_v1.json",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=project_root / "data/processed/world-models/observational-linear-closure-v2/models/selected_ridge_direct.joblib",
    )
    parser.add_argument(
        "--model-report",
        type=Path,
        default=project_root / "data/processed/world-models/observational-linear-closure-v2/model1_closure_report.json",
    )
    parser.add_argument(
        "--panel",
        type=Path,
        default=project_root / "data/processed/final-data-spine/master_panel_2018_01_to_2025_12.parquet",
    )
    parser.add_argument(
        "--transitions",
        type=Path,
        default=project_root / "data/processed/final-data-spine/transitions_eligible.parquet",
    )
    parser.add_argument(
        "--v31-report",
        type=Path,
        default=project_root / "outputs/moor_mapping_v31_curation/05_integrated_v31_report.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "outputs/first_mbrl_v1",
    )
    parser.add_argument("--start-date", default="2023-01-01")
    parser.add_argument("--cell-count", type=int, default=2)
    parser.add_argument("--cell-id", action="append", default=[])
    parser.add_argument("--initial-budget", type=float, default=1.0)
    parser.add_argument("--evaluation-horizon-months", type=int, default=24)
    parser.add_argument("--planning-horizon-months", type=int, default=18)
    parser.add_argument("--decision-interval-months", type=int, default=3)
    parser.add_argument("--cem-candidates", type=int, default=160)
    parser.add_argument("--cem-elites", type=int, default=20)
    parser.add_argument("--cem-iterations", type=int, default=4)
    parser.add_argument("--cem-particles", type=int, default=9)
    parser.add_argument("--risk-aversion", type=float, default=0.35)
    parser.add_argument("--evaluation-seeds", type=int, default=2)
    parser.add_argument("--scenarios", nargs="+", default=["low", "central", "high"])
    parser.add_argument("--falsification-cells", type=int, default=8)
    parser.add_argument("--falsification-rollout-months", type=int, default=60)
    parser.add_argument("--residual-max-rows", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.cell_count < 1 or args.falsification_cells < 1:
        parser.error("cell counts must be positive")
    if args.evaluation_horizon_months < 6:
        parser.error("--evaluation-horizon-months must be at least 6")
    if args.planning_horizon_months < args.decision_interval_months:
        parser.error("planning horizon must be at least one decision interval")
    if args.cem_candidates <= args.cem_elites:
        parser.error("--cem-candidates must exceed --cem-elites")
    if args.evaluation_seeds < 1:
        parser.error("--evaluation-seeds must be positive")
    return args


def validate_inputs(args: argparse.Namespace) -> None:
    for name in ["contract", "model", "model_report", "panel", "transitions"]:
        path = Path(getattr(args, name))
        if not path.is_file():
            raise FileNotFoundError(f"Required input --{name.replace('_', '-')} not found: {path}")
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"Output directory is non-empty: {args.output_dir}. Use --overwrite to replace the five outputs."
        )


def make_forcing_sequence(
    state: SimState,
    months: int,
    climatology: Mapping[int, Mapping[str, float]],
) -> list[dict[str, float]]:
    return forcing_sequence_from_climatology(state.date, months, climatology)


def state_row(
    row_type: str,
    policy: str,
    scenario: str,
    seed: int,
    state: SimState,
    action: ActionChoice | None,
    reward: float | None,
    action_valid: bool | None,
    invalid_reason: str | None,
    planner_score: float | None,
    clipped_targets: Sequence[str] | None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "row_type": row_type,
        "policy": policy,
        "scenario": scenario,
        "seed": seed,
        "cell_id": state.cell_id,
        "month_index": state.month_index,
        "date": state.date,
        "action_id": action.action_id if action else None,
        "action_dose": action.dose if action else None,
        "action_subtype": action.subtype if action else None,
        "action_valid": action_valid,
        "invalid_reason": invalid_reason,
        "reward": reward,
        "cumulative_reward": state.cumulative_reward,
        "planner_score": planner_score,
        "budget_remaining": state.budget_remaining,
        "active_intervention_count": len(state.interventions),
        "invalid_action_count": state.invalid_action_count,
        "clip_count": state.clip_count,
        "clipped_targets": "|".join(clipped_targets or []),
    }
    result.update(state.dynamic)
    result.update({f"latent_{key}": value for key, value in state.latent.items()})
    return result


def deterministic_noop_test(
    simulator: PeatlandSimulator,
    initial_state: SimState,
    forcing: Mapping[str, float],
    tolerance: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    base = simulator.predict_base(initial_state, forcing)
    result = simulator.step(initial_state, ActionChoice(0, 0.0), forcing, stochastic=False)
    differences = {
        target: abs(result.state.dynamic[target] - base[target])
        for target in simulator.state_names
    }
    passed = max(differences.values()) <= tolerance and not result.clipped_targets
    row = {
        "test": "no_op_identity",
        "status": "PASS" if passed else "FAIL",
        "cell_id": initial_state.cell_id,
        "max_absolute_difference": max(differences.values()),
        "detail": json.dumps(differences, sort_keys=True),
    }
    trajectory = [
        state_row(
            "falsification",
            "no_op_identity",
            simulator.scenario_name,
            0,
            result.state,
            ActionChoice(0, 0.0),
            result.reward,
            result.action_valid,
            result.invalid_reason,
            None,
            result.clipped_targets,
        )
    ]
    return row, trajectory


def zero_dose_test(
    simulator: PeatlandSimulator,
    initial_state: SimState,
    forcing: Mapping[str, float],
    tolerance: float,
) -> dict[str, Any]:
    noop = simulator.step(initial_state, ActionChoice(0, 0.0), forcing, stochastic=False)
    zero = simulator.step(initial_state, ActionChoice(1, 0.0), forcing, stochastic=False)
    differences = {
        target: abs(noop.state.dynamic[target] - zero.state.dynamic[target])
        for target in simulator.state_names
    }
    passed = max(differences.values()) <= tolerance
    return {
        "test": "zero_dose_identity",
        "status": "PASS" if passed else "FAIL",
        "cell_id": initial_state.cell_id,
        "max_absolute_difference": max(differences.values()),
        "detail": json.dumps(differences, sort_keys=True),
    }


def precondition_test(
    simulator: PeatlandSimulator,
    initial_state: SimState,
    forcing: Mapping[str, float],
) -> dict[str, Any]:
    deliberately_unsuitable = initial_state.clone()
    deliberately_unsuitable.latent["surface_stability"] = 0.10
    deliberately_unsuitable.latent["hydrological_recovery"] = 0.10
    deliberately_unsuitable.latent["vegetation_establishment"] = 0.10
    choice = ActionChoice(3, 1.0, "propagated_plug")
    result = simulator.step(deliberately_unsuitable, choice, forcing, stochastic=False)
    passed = not result.action_valid and result.invalid_reason is not None
    return {
        "test": "sphagnum_precondition_enforcement",
        "status": "PASS" if passed else "FAIL",
        "cell_id": initial_state.cell_id,
        "max_absolute_difference": None,
        "detail": result.invalid_reason,
    }


def cooldown_test(
    simulator: PeatlandSimulator,
    initial_state: SimState,
    forcing: Mapping[str, float],
) -> dict[str, Any]:
    state = initial_state.clone()
    # Make Action 1 valid even for a relatively undrained representative cell.
    state.latent["hydrological_recovery"] = min(state.latent["hydrological_recovery"], 0.40)
    state.static["drainage_fraction"] = max(state.static["drainage_fraction"], 0.02)
    first = simulator.step(state, ActionChoice(1, 0.5, "channel_or_gully_blocking"), forcing, stochastic=False)
    second = simulator.step(first.state, ActionChoice(1, 0.5, "channel_or_gully_blocking"), forcing, stochastic=False)
    passed = first.action_valid and not second.action_valid and second.invalid_reason == "action_cooldown_active"
    return {
        "test": "repeat_action_cooldown",
        "status": "PASS" if passed else "FAIL",
        "cell_id": initial_state.cell_id,
        "max_absolute_difference": None,
        "detail": f"first_valid={first.action_valid}; second_reason={second.invalid_reason}",
    }


def finite_rollout_test(
    simulator: PeatlandSimulator,
    initial_state: SimState,
    forcing_sequence: Sequence[Mapping[str, float]],
    months: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    state = initial_state.clone()
    rows: list[dict[str, Any]] = []
    schedule = {
        0: ActionChoice(1, 0.5, "channel_or_gully_blocking"),
        6: ActionChoice(2, 0.5, "brash_spreading"),
        18: ActionChoice(3, 0.5, "propagated_plug"),
    }
    # Make the test exercise all three actions without asserting the real cell
    # necessarily satisfies them at month zero.
    state.latent["hydrological_recovery"] = min(state.latent["hydrological_recovery"], 0.45)
    state.latent["surface_stability"] = min(state.latent["surface_stability"], 0.50)
    state.static["drainage_fraction"] = max(state.static["drainage_fraction"], 0.02)
    state.static["bare_peat_fraction"] = max(state.static["bare_peat_fraction"], 0.01)

    all_finite = True
    for month in range(months):
        if month == 18:
            state.latent["surface_stability"] = max(state.latent["surface_stability"], 0.60)
            state.latent["hydrological_recovery"] = max(state.latent["hydrological_recovery"], 0.45)
            state.latent["vegetation_establishment"] = max(state.latent["vegetation_establishment"], 0.45)
        action = schedule.get(month, ActionChoice(0, 0.0))
        result = simulator.step(
            state,
            action,
            forcing_sequence[min(month, len(forcing_sequence) - 1)],
            stochastic=True,
        )
        state = result.state
        finite = all(np.isfinite(list(state.dynamic.values()))) and all(np.isfinite(list(state.latent.values())))
        all_finite &= finite and np.isfinite(result.reward)
        rows.append(
            state_row(
                "falsification",
                "finite_mixed_action_rollout",
                simulator.scenario_name,
                0,
                state,
                action,
                result.reward,
                result.action_valid,
                result.invalid_reason,
                None,
                result.clipped_targets,
            )
        )
    clip_fraction = state.clip_count / max(months * len(simulator.state_names), 1)
    return {
        "test": "finite_bounded_mixed_action_rollout",
        "status": "PASS" if all_finite else "FAIL",
        "cell_id": initial_state.cell_id,
        "max_absolute_difference": None,
        "detail": json.dumps(
            {
                "months": months,
                "clip_fraction": clip_fraction,
                "invalid_actions": state.invalid_action_count,
                "final_budget": state.budget_remaining,
            },
            sort_keys=True,
        ),
        "clip_fraction": clip_fraction,
    }, rows


def prior_ordering_test(
    base_simulator: PeatlandSimulator,
    initial_state: SimState,
    forcing_sequence: Sequence[Mapping[str, float]],
    months: int = 36,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    final_scores: dict[str, float] = {}
    rows: list[dict[str, Any]] = []
    for scenario in ["low", "central", "high"]:
        simulator = base_simulator.clone(seed=101, scenario=scenario)
        state = initial_state.clone()
        state.latent["surface_stability"] = min(state.latent["surface_stability"], 0.50)
        state.static["bare_peat_fraction"] = max(state.static["bare_peat_fraction"], 0.01)
        for month in range(months):
            action = ActionChoice(2, 1.0, "brash_spreading") if month == 0 else ActionChoice(0, 0.0)
            result = simulator.step(
                state,
                action,
                forcing_sequence[min(month, len(forcing_sequence) - 1)],
                stochastic=False,
            )
            state = result.state
        final_scores[scenario] = simulator.health_score(state)
        rows.append(
            state_row(
                "falsification",
                "prior_scenario_ordering",
                scenario,
                101,
                state,
                ActionChoice(2, 1.0, "brash_spreading"),
                None,
                True,
                None,
                None,
                [],
            )
        )
    passed = final_scores["low"] <= final_scores["central"] + 1e-12 <= final_scores["high"] + 1e-12
    return {
        "test": "low_central_high_prior_ordering",
        "status": "PASS" if passed else "WARN",
        "cell_id": initial_state.cell_id,
        "max_absolute_difference": None,
        "detail": json.dumps(final_scores, sort_keys=True),
    }, rows


def run_falsification(
    model: FrozenModelAdapter,
    contract: ActionContract,
    panel: pd.DataFrame,
    state_std: Mapping[str, float],
    state_bounds: Mapping[str, tuple[float, float]],
    covariance: np.ndarray,
    climatology: Mapping[int, Mapping[str, float]],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], pd.DataFrame]:
    rows = select_representative_initial_rows(
        panel,
        start_date=args.start_date,
        count=args.falsification_cells,
        seed=args.seed + 17,
    )
    test_rows: list[dict[str, Any]] = []
    trajectory_rows: list[dict[str, Any]] = []
    for index, (_, row) in enumerate(rows.iterrows()):
        simulator = PeatlandSimulator(
            model,
            contract,
            state_std,
            state_bounds,
            covariance,
            scenario="central",
            seed=args.seed + index,
        )
        state = make_initial_state(row, args.initial_budget)
        forcing_sequence = make_forcing_sequence(
            state,
            max(args.falsification_rollout_months, 36),
            climatology,
        )
        if index == 0:
            result, traces = deterministic_noop_test(
                simulator,
                state,
                forcing_sequence[0],
                float(contract.gates["no_op_absolute_tolerance"]),
            )
            test_rows.append(result)
            trajectory_rows.extend(traces)
            test_rows.append(
                zero_dose_test(
                    simulator,
                    state,
                    forcing_sequence[0],
                    float(contract.gates["zero_dose_absolute_tolerance"]),
                )
            )
            test_rows.append(precondition_test(simulator, state, forcing_sequence[0]))
            test_rows.append(cooldown_test(simulator, state, forcing_sequence[0]))
            result, traces = prior_ordering_test(simulator, state, forcing_sequence)
            test_rows.append(result)
            trajectory_rows.extend(traces)
        result, traces = finite_rollout_test(
            simulator,
            state,
            forcing_sequence,
            args.falsification_rollout_months,
        )
        test_rows.append(result)
        trajectory_rows.extend(traces)

    hard_failures = [row for row in test_rows if row["status"] == "FAIL"]
    warnings = [row for row in test_rows if row["status"] == "WARN"]
    clip_fractions = [float(row.get("clip_fraction", 0.0)) for row in test_rows if "clip_fraction" in row]
    max_clip = max(clip_fractions, default=0.0)
    if max_clip > float(contract.gates["maximum_clip_fraction"]):
        warnings.append({
            "test": "maximum_clip_fraction",
            "status": "WARN",
            "detail": f"observed={max_clip:.6f}; gate={contract.gates['maximum_clip_fraction']}",
        })

    status = "FAIL" if hard_failures else ("PASS_WITH_WARNINGS" if warnings else "PASS")
    report = {
        "status": status,
        "script_version": SCRIPT_VERSION,
        "simulator_script_version": SIMULATOR_SCRIPT_VERSION,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc),
        "tests": test_rows,
        "hard_failure_count": len(hard_failures),
        "warning_count": len(warnings),
        "warnings": warnings,
        "maximum_clip_fraction": max_clip,
        "interpretation": (
            "PASS means the engineering simulator satisfies implementation invariants. "
            "It does not validate the ecological effect magnitudes as causal estimates."
        ),
    }
    return report, pd.DataFrame(trajectory_rows)


def choose_random_valid_action(
    simulator: PeatlandSimulator,
    state: SimState,
    choices: Sequence[ActionChoice],
    rng: np.random.Generator,
) -> ActionChoice:
    shuffled = list(choices)
    rng.shuffle(shuffled)
    for choice in shuffled:
        valid, _, _ = simulator._validate_action(state, choice)  # deliberate policy-side feasibility query
        if valid:
            return choice
    return ActionChoice(0, 0.0)


def choose_greedy_action(
    simulator: PeatlandSimulator,
    state: SimState,
    choices: Sequence[ActionChoice],
    forcing_sequence: Sequence[Mapping[str, float]],
    scenarios: Sequence[str],
    seed: int,
    lookahead: int = 6,
    particles: int = 9,
) -> tuple[ActionChoice, float]:
    rng = np.random.default_rng(seed)
    best = ActionChoice(0, 0.0)
    best_score = -np.inf
    for choice in choices:
        returns: list[float] = []
        for particle in range(particles):
            scenario = scenarios[particle % len(scenarios)]
            sim = simulator.clone(seed=int(rng.integers(0, 2**31 - 1)), scenario=scenario)
            candidate_state = state.clone()
            total = 0.0
            for month in range(lookahead):
                active = choice if month == 0 else ActionChoice(0, 0.0)
                result = sim.step(
                    candidate_state,
                    active,
                    forcing_sequence[min(month, len(forcing_sequence) - 1)],
                    stochastic=True,
                )
                candidate_state = result.state
                total += result.reward
            total += sim.health_score(candidate_state)
            returns.append(total)
        score = float(np.mean(returns) - 0.25 * np.std(returns, ddof=1))
        if score > best_score:
            best_score = score
            best = choice
    return best, best_score


def run_policy_rollout(
    policy: str,
    scenario: str,
    evaluation_seed: int,
    initial_state: SimState,
    base_simulator: PeatlandSimulator,
    contract: ActionContract,
    climatology: Mapping[int, Mapping[str, float]],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    simulator = base_simulator.clone(seed=evaluation_seed, scenario=scenario)
    planner = CategoricalCEMPlanner(
        contract=contract,
        planning_horizon_months=args.planning_horizon_months,
        decision_interval_months=args.decision_interval_months,
        candidates=args.cem_candidates,
        elites=args.cem_elites,
        iterations=args.cem_iterations,
        particles=args.cem_particles,
        risk_aversion=args.risk_aversion,
        seed=evaluation_seed + 1000,
    )
    choices = contract.enabled_choices(include_scenario_only=False)
    rng = np.random.default_rng(evaluation_seed + 2000)
    state = initial_state.clone()
    rows: list[dict[str, Any]] = [
        state_row(
            "rollout",
            policy,
            scenario,
            evaluation_seed,
            state,
            None,
            None,
            None,
            None,
            None,
            [],
        )
    ]
    planning_events: list[dict[str, Any]] = []

    for month in range(args.evaluation_horizon_months):
        forcing_sequence = make_forcing_sequence(
            state,
            max(args.planning_horizon_months, args.decision_interval_months),
            climatology,
        )
        planner_score: float | None = None
        if month % args.decision_interval_months != 0:
            action = ActionChoice(0, 0.0)
        elif policy == "no_action":
            action = ActionChoice(0, 0.0)
        elif policy == "random_valid":
            action = choose_random_valid_action(simulator, state, choices, rng)
        elif policy == "greedy_6m":
            action, planner_score = choose_greedy_action(
                simulator,
                state,
                choices,
                forcing_sequence,
                args.scenarios,
                evaluation_seed + month,
            )
        elif policy == "mpc_cem":
            action, diagnostics = planner.plan(
                simulator,
                state,
                forcing_sequence,
                scenarios=args.scenarios,
            )
            planner_score = float(diagnostics["best_score"])
            planning_events.append({
                "month_index": month,
                "date": state.date,
                "chosen_action": dataclasses.asdict(action),
                "best_score": diagnostics["best_score"],
                "best_sequence": diagnostics["best_sequence"],
                "best_return_diagnostics": diagnostics["best_return_diagnostics"],
            })
        else:
            raise ValueError(f"Unknown policy {policy}")

        result = simulator.step(
            state,
            action,
            forcing_sequence[0],
            stochastic=True,
        )
        state = result.state
        rows.append(
            state_row(
                "rollout",
                policy,
                scenario,
                evaluation_seed,
                state,
                action,
                result.reward,
                result.action_valid,
                result.invalid_reason,
                planner_score,
                result.clipped_targets,
            )
        )

    summary = {
        "policy": policy,
        "scenario": scenario,
        "seed": evaluation_seed,
        "cell_id": state.cell_id,
        "months": args.evaluation_horizon_months,
        "cumulative_reward": state.cumulative_reward,
        "terminal_health": simulator.health_score(state),
        "budget_remaining": state.budget_remaining,
        "invalid_action_count": state.invalid_action_count,
        "clip_count": state.clip_count,
        "intervention_count": len(state.interventions),
        "interventions": [dataclasses.asdict(item) for item in state.interventions],
        "planning_events": planning_events,
    }
    return rows, summary


def run_first_mbrl(
    model: FrozenModelAdapter,
    contract: ActionContract,
    panel: pd.DataFrame,
    state_std: Mapping[str, float],
    state_bounds: Mapping[str, tuple[float, float]],
    covariance: np.ndarray,
    climatology: Mapping[int, Mapping[str, float]],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    initial_rows = select_representative_initial_rows(
        panel,
        start_date=args.start_date,
        count=args.cell_count,
        seed=args.seed,
        explicit_cell_ids=args.cell_id or None,
    )
    base_simulator = PeatlandSimulator(
        model,
        contract,
        state_std,
        state_bounds,
        covariance,
        scenario="central",
        seed=args.seed,
    )
    policies = ["no_action", "random_valid", "greedy_6m", "mpc_cem"]
    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for cell_index, (_, row) in enumerate(initial_rows.iterrows()):
        initial_state = make_initial_state(row, args.initial_budget)
        for scenario in args.scenarios:
            for seed_index in range(args.evaluation_seeds):
                evaluation_seed = args.seed + 10_000 * cell_index + 100 * seed_index + ["low", "central", "high"].index(scenario)
                for policy in policies:
                    print(
                        f"[MBRL] cell={initial_state.cell_id} scenario={scenario} "
                        f"seed={evaluation_seed} policy={policy}",
                        flush=True,
                    )
                    rows, summary = run_policy_rollout(
                        policy,
                        scenario,
                        evaluation_seed,
                        initial_state,
                        base_simulator,
                        contract,
                        climatology,
                        args,
                    )
                    all_rows.extend(rows)
                    summaries.append(summary)
    return pd.DataFrame(all_rows), summaries


def summarise_policy_results(summaries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    frame = pd.DataFrame(summaries)
    rows: list[dict[str, Any]] = []
    for (policy, scenario), group in frame.groupby(["policy", "scenario"], dropna=False):
        rows.append({
            "policy": policy,
            "scenario": scenario,
            "runs": int(len(group)),
            "mean_cumulative_reward": float(group["cumulative_reward"].mean()),
            "sd_cumulative_reward": float(group["cumulative_reward"].std(ddof=1)) if len(group) > 1 else 0.0,
            "mean_terminal_health": float(group["terminal_health"].mean()),
            "mean_budget_remaining": float(group["budget_remaining"].mean()),
            "mean_invalid_actions": float(group["invalid_action_count"].mean()),
            "mean_intervention_count": float(group["intervention_count"].mean()),
        })
    return rows


def action_frequency(summaries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[tuple[str, str, int], int] = {}
    for summary in summaries:
        for intervention in summary["interventions"]:
            key = (
                str(summary["policy"]),
                str(summary["scenario"]),
                int(intervention["action_id"]),
            )
            counts[key] = counts.get(key, 0) + 1
    return [
        {"policy": policy, "scenario": scenario, "action_id": action_id, "count": count}
        for (policy, scenario, action_id), count in sorted(counts.items())
    ]


def main() -> None:
    args = parse_args()
    configure(args.seed, args.threads)
    started = time.perf_counter()
    report_path = args.output_dir / OUTPUT_NAMES[-1]
    try:
        validate_inputs(args)
        if args.output_dir.exists() and args.overwrite:
            shutil.rmtree(args.output_dir)
        args.output_dir.mkdir(parents=True, exist_ok=True)

        print("[1/5] Loading frozen inputs", flush=True)
        contract = ActionContract(args.contract)
        model = FrozenModelAdapter(args.model, args.model_report)
        panel = read_table(args.panel)
        transitions = read_table(args.transitions)
        state_std, state_bounds = compute_state_statistics(panel, model.target_names)
        covariance, residual_summary = estimate_residual_covariance(
            transitions,
            model,
            max_rows=args.residual_max_rows,
            seed=args.seed,
        )
        climatology = monthly_forcing_climatology(panel)

        v31_summary: dict[str, Any] | None = None
        if args.v31_report.is_file():
            with args.v31_report.open("r", encoding="utf-8") as handle:
                v31 = json.load(handle)
            v31_summary = {
                "path": str(args.v31_report),
                "sha256": sha256_file(args.v31_report),
                "status": v31.get("status"),
                "stage_readiness": v31.get("stage_readiness"),
                "non_negotiable_caveats": v31.get("non_negotiable_caveats"),
            }

        resolved_contract = {
            **contract.raw,
            "resolved_runtime": {
                "generated_at_utc": dt.datetime.now(dt.timezone.utc),
                "model": model.manifest(),
                "panel": {
                    "path": str(args.panel),
                    "sha256": sha256_file(args.panel),
                    "rows": len(panel),
                },
                "transitions": {
                    "path": str(args.transitions),
                    "sha256": sha256_file(args.transitions),
                    "rows": len(transitions),
                },
                "state_std": state_std,
                "state_bounds": state_bounds,
                "residual_covariance_summary": residual_summary,
                "v31_audit": v31_summary,
            },
        }
        contract_output = args.output_dir / OUTPUT_NAMES[0]
        atomic_json(contract_output, resolved_contract)

        print("[2/5] Running simulator falsification", flush=True)
        falsification_report, trajectory_checks = run_falsification(
            model,
            contract,
            panel,
            state_std,
            state_bounds,
            covariance,
            climatology,
            args,
        )
        falsification_output = args.output_dir / OUTPUT_NAMES[1]
        trajectory_output = args.output_dir / OUTPUT_NAMES[2]
        atomic_json(falsification_output, falsification_report)
        atomic_csv(trajectory_output, trajectory_checks)
        if falsification_report["status"] == "FAIL":
            raise RuntimeError(
                "Simulator falsification produced hard failures; first MBRL run was correctly blocked. "
                f"See {falsification_output}"
            )

        print("[3/5] Running first actual MBRL experiment", flush=True)
        rollouts, summaries = run_first_mbrl(
            model,
            contract,
            panel,
            state_std,
            state_bounds,
            covariance,
            climatology,
            args,
        )
        rollout_output = args.output_dir / OUTPUT_NAMES[3]
        atomic_csv(rollout_output, rollouts)

        print("[4/5] Auditing first MBRL outputs", flush=True)
        summary_rows = summarise_policy_results(summaries)
        summary_frame = pd.DataFrame(summary_rows)
        mpc_rows = summary_frame[summary_frame["policy"] == "mpc_cem"]
        no_action_rows = summary_frame[summary_frame["policy"] == "no_action"]
        mpc_executed = bool(summaries) and any(summary["policy"] == "mpc_cem" for summary in summaries)
        finite_returns = bool(summary_frame["mean_cumulative_reward"].map(np.isfinite).all())
        at_least_one_mpc_intervention = any(
            summary["policy"] == "mpc_cem" and summary["intervention_count"] > 0
            for summary in summaries
        )
        hard_checks = {
            "simulator_falsification_not_failed": falsification_report["status"] != "FAIL",
            "mpc_cem_executed": mpc_executed,
            "all_reported_returns_finite": finite_returns,
            "rollout_rows_written": len(rollouts) > 0,
            "all_requested_scenarios_present": set(args.scenarios).issubset(set(summary_frame["scenario"])),
            "all_four_policies_present": {"no_action", "random_valid", "greedy_6m", "mpc_cem"}.issubset(set(summary_frame["policy"])),
        }
        hard_failures = [key for key, passed in hard_checks.items() if not passed]
        warnings: list[str] = []
        if not at_least_one_mpc_intervention:
            warnings.append(
                "MPC/CEM executed but selected no intervention in every run. This may be rational under the current cost/prior contract, but reward and cost diagnostics need review before calling the policy useful."
            )
        if not mpc_rows.empty and not no_action_rows.empty:
            merged = mpc_rows.merge(no_action_rows, on="scenario", suffixes=("_mpc", "_noop"))
            if (merged["mean_cumulative_reward_mpc"] <= merged["mean_cumulative_reward_noop"]).all():
                warnings.append(
                    "MPC/CEM did not beat no-action mean return in any prior scenario. The run is still genuine MBRL, but the action priors/reward/budget or planner require diagnosis before headline evaluation."
                )

        status = "FAIL" if hard_failures else ("PASS_WITH_WARNINGS" if warnings or falsification_report["status"] == "PASS_WITH_WARNINGS" else "PASS")
        final_report = {
            "status": status,
            "script_version": SCRIPT_VERSION,
            "simulator_script_version": SIMULATOR_SCRIPT_VERSION,
            "generated_at_utc": dt.datetime.now(dt.timezone.utc),
            "elapsed_seconds": time.perf_counter() - started,
            "scientific_label": "FIRST_ACTUAL_MBRL_RUN_RISK_SENSITIVE_MPC_CEM_IN_ENGINEERING_PRIOR_SIMULATOR",
            "not_claimed": [
                "The intervention magnitudes are not identified causal effects.",
                "The policy is not validated for real-world deployment.",
                "No mapped work record is not treated as verified untreated/no action.",
                "This first run is not the final multi-seed ablation study."
            ],
            "parameters": vars(args),
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "joblib": joblib.__version__,
            },
            "inputs": {
                "contract": contract.manifest(),
                "model": model.manifest(),
                "panel": {"path": str(args.panel), "sha256": sha256_file(args.panel)},
                "transitions": {"path": str(args.transitions), "sha256": sha256_file(args.transitions)},
                "v31_report": v31_summary,
            },
            "residual_uncertainty": residual_summary,
            "falsification": {
                "status": falsification_report["status"],
                "hard_failure_count": falsification_report["hard_failure_count"],
                "warning_count": falsification_report["warning_count"],
                "maximum_clip_fraction": falsification_report["maximum_clip_fraction"],
            },
            "policy_summary": summary_rows,
            "action_frequency": action_frequency(summaries),
            "hard_checks": hard_checks,
            "hard_failures": hard_failures,
            "warnings": warnings,
            "first_mbrl_complete": not hard_failures and mpc_executed,
            "next_decision": (
                "Inspect policy actions, invalid-action counts, clipping, reward decomposition and low/central/high robustness before expanding to learned PPO/SAC or changing priors."
            ),
        }

        print("[5/5] Writing integrated report and output hashes", flush=True)
        final_report["output_files"] = {
            OUTPUT_NAMES[0]: file_manifest(contract_output),
            OUTPUT_NAMES[1]: file_manifest(falsification_output),
            OUTPUT_NAMES[2]: file_manifest(trajectory_output),
            OUTPUT_NAMES[3]: file_manifest(rollout_output),
        }
        atomic_json(report_path, final_report)
        print(f"status={status}", flush=True)
        print(f"output_dir={args.output_dir}", flush=True)

    except Exception as exc:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        failure = {
            "status": "FAIL",
            "script_version": SCRIPT_VERSION,
            "simulator_script_version": SIMULATOR_SCRIPT_VERSION,
            "generated_at_utc": dt.datetime.now(dt.timezone.utc),
            "elapsed_seconds": time.perf_counter() - started,
            "parameters": vars(args),
            "exception": {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            },
            "existing_outputs": {
                path.name: file_manifest(path)
                for path in args.output_dir.iterdir()
                if path.is_file() and path.name != OUTPUT_NAMES[-1]
            },
        }
        atomic_json(report_path, failure)
        print(f"status=FAIL: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise


if __name__ == "__main__":
    main()
