#!/usr/bin/env python3
"""Core utilities for the PeatSim Stage 5B spatial policy experiment.

The module deliberately reuses the already-passed scalar simulator, exact affine
world-model adapter, training-support diagnostic and exhaustive discrete planner.
It adds only the bounded changes agreed after Stage 5A.1:

* planner Monte Carlo seeds exclude the outer ecological scenario whenever the
  planner itself integrates over all low/central/high scenarios;
* active decisions stop after month 18, while the environment continues to month
  36 so the final decision receives its full 18-month response window;
* a small nested 128/512/2048-particle preflight chooses the Stage 5B planning
  particle count; and
* policy comparisons are paired by cell and stochastic replicate, then clustered
  at the cell level for bootstrap intervals.

The intervention effects remain engineering priors. This code does not convert
simulation results into causal or deployment claims.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from peat_sim_fast_cem_v3 import BatchEvaluation, FastFrozenLinearModelAdapter
from peat_sim_intervention_simulator_v2 import (
    ActionChoice,
    ActionContract,
    SimState,
    make_initial_state,
)
from peat_sim_stage5a_core_v1 import ControlledPeatlandSimulator, ExogenousDraws
from peat_sim_stage5a1_exhaustive_core_v1 import (
    ExhaustiveSequenceEvaluator,
    concatenate_evaluations,
    stable_context_seed,
)

SCRIPT_VERSION = "2026-08-04-peat-sim-stage5b-core-v1"


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if dataclasses.is_dataclass(value):
        return json_safe(dataclasses.asdict(value))
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, pd.Series):
        return json_safe(value.to_dict())
    if isinstance(value, pd.DataFrame):
        return json_safe(value.to_dict("records"))
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    return str(value)


def stable_hash(*parts: Any) -> str:
    payload = "|".join(str(part) for part in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def corrected_planner_seed(
    base_seed: int,
    cell_id: str,
    replicate: int,
    month_index: int,
) -> int:
    """Planner seed independent of the outer scenario.

    When the planner integrates over all prior scenarios, outer-scenario labels
    must not change its Monte Carlo panel before scenario-dependent states have
    diverged. State differences can still change the selected action later.
    """
    return stable_context_seed(
        int(base_seed),
        "robust_planner",
        str(cell_id),
        int(replicate),
        int(month_index),
    )


def paired_outer_seed(base_seed: int, cell_id: str, replicate: int) -> int:
    """Return one outer draw seed shared by all policies and scenarios."""
    return stable_context_seed(
        int(base_seed), "outer_draws", str(cell_id), int(replicate)
    )


def random_policy_seed(base_seed: int, cell_id: str, replicate: int) -> int:
    return stable_context_seed(
        int(base_seed), "random_policy", str(cell_id), int(replicate)
    )


def _evaluate_sequences_with_draws(
    evaluator: ExhaustiveSequenceEvaluator,
    simulator: ControlledPeatlandSimulator,
    state: SimState,
    forcing_sequence: Sequence[Mapping[str, float]],
    scenarios: Sequence[str],
    process: np.ndarray,
    efficacy: np.ndarray,
) -> BatchEvaluation:
    process_array = np.asarray(process, dtype=np.float64)
    efficacy_array = np.asarray(efficacy, dtype=np.float64)
    if process_array.shape != (
        evaluator.particles,
        evaluator.planning_horizon_months,
        len(simulator.state_names),
    ):
        raise ValueError(
            "Unexpected process-draw shape for exhaustive evaluation: "
            f"{process_array.shape}"
        )
    if efficacy_array.shape != (evaluator.particles, evaluator.decision_steps):
        raise ValueError(
            "Unexpected efficacy-draw shape for exhaustive evaluation: "
            f"{efficacy_array.shape}"
        )

    parts: list[BatchEvaluation] = []
    for start in range(0, len(evaluator.all_sequences), evaluator.batch_size):
        stop = min(start + evaluator.batch_size, len(evaluator.all_sequences))
        parts.append(
            evaluator._evaluate_sequences(
                simulator,
                state,
                evaluator.all_sequences[start:stop],
                forcing_sequence,
                scenarios,
                process_array,
                efficacy_array,
            )
        )
    return concatenate_evaluations(parts)


def nested_particle_benchmark(
    contract: ActionContract,
    simulator: ControlledPeatlandSimulator,
    state: SimState,
    forcing_sequence: Sequence[Mapping[str, float]],
    scenarios: Sequence[str],
    benchmark_seed: int,
    planning_horizon_months: int,
    decision_interval_months: int,
    risk_aversion: float,
    use_q10_term: bool,
    particle_counts: Sequence[int] = (128, 512, 2048),
    batch_size: int = 128,
) -> list[dict[str, Any]]:
    """Evaluate the same complete sequence space on nested particle prefixes."""
    counts = sorted({int(value) for value in particle_counts})
    if counts[0] < 2:
        raise ValueError("Particle counts must all be at least two")
    maximum = counts[-1]
    probe = ExhaustiveSequenceEvaluator(
        contract=contract,
        planning_horizon_months=planning_horizon_months,
        decision_interval_months=decision_interval_months,
        particles=maximum,
        risk_aversion=risk_aversion,
        seed=benchmark_seed,
        use_q10_term=use_q10_term,
        batch_size=batch_size,
    )
    rng = np.random.default_rng(int(benchmark_seed))
    process_full = rng.standard_normal(
        (maximum, planning_horizon_months, len(simulator.state_names))
    )
    efficacy_full = rng.standard_normal((maximum, probe.decision_steps))

    evaluations: dict[int, BatchEvaluation] = {}
    best_indices: dict[int, int] = {}
    orders: dict[int, np.ndarray] = {}
    evaluators: dict[int, ExhaustiveSequenceEvaluator] = {}
    for count in counts:
        evaluator = ExhaustiveSequenceEvaluator(
            contract=contract,
            planning_horizon_months=planning_horizon_months,
            decision_interval_months=decision_interval_months,
            particles=count,
            risk_aversion=risk_aversion,
            seed=benchmark_seed,
            use_q10_term=use_q10_term,
            batch_size=batch_size,
        )
        evaluation = _evaluate_sequences_with_draws(
            evaluator,
            simulator,
            state,
            forcing_sequence,
            scenarios,
            process_full[:count],
            efficacy_full[:count],
        )
        scores = np.asarray(evaluation.scores, dtype=np.float64)
        if not np.isfinite(scores).all():
            raise RuntimeError("Particle preflight produced non-finite scores")
        order = np.argsort(scores, kind="stable")[::-1]
        evaluators[count] = evaluator
        evaluations[count] = evaluation
        orders[count] = order
        best_indices[count] = int(order[0])

    reference_count = maximum
    reference_eval = evaluations[reference_count]
    reference_scores = np.asarray(reference_eval.scores, dtype=np.float64)
    reference_best = best_indices[reference_count]
    reference_evaluator = evaluators[reference_count]
    reference_sequence = reference_evaluator.all_sequences[reference_best]
    reference_first_choice = reference_evaluator.choices[int(reference_sequence[0])]

    rows: list[dict[str, Any]] = []
    for count in counts:
        evaluator = evaluators[count]
        evaluation = evaluations[count]
        best_index = best_indices[count]
        sequence = evaluator.all_sequences[best_index]
        first_choice = evaluator.choices[int(sequence[0])]
        reference_score_of_selected = float(reference_scores[best_index])
        regret = max(0.0, float(reference_scores[reference_best]) - reference_score_of_selected)
        relative_regret = regret / max(abs(float(reference_scores[reference_best])), 1e-12)
        second = int(orders[count][1])
        rows.append(
            {
                "particles": int(count),
                "benchmark_seed": int(benchmark_seed),
                "sequence_space_size": int(len(evaluator.all_sequences)),
                "best_sequence_index": int(best_index),
                "best_sequence_indices": json.dumps(list(map(int, sequence))),
                "best_first_action_id": int(first_choice.action_id),
                "best_first_action_dose": float(first_choice.dose),
                "best_score_on_own_panel": float(evaluation.scores[best_index]),
                "score_margin_to_second_on_own_panel": float(
                    evaluation.scores[best_index] - evaluation.scores[second]
                ),
                "reference_particles": int(reference_count),
                "reference_best_sequence_index": int(reference_best),
                "reference_best_first_action_id": int(reference_first_choice.action_id),
                "reference_best_first_action_dose": float(reference_first_choice.dose),
                "first_action_agrees_with_reference": bool(
                    int(first_choice.action_id) == int(reference_first_choice.action_id)
                    and math.isclose(
                        float(first_choice.dose),
                        float(reference_first_choice.dose),
                        rel_tol=0.0,
                        abs_tol=1e-12,
                    )
                ),
                "full_sequence_agrees_with_reference": bool(
                    np.array_equal(sequence, reference_sequence)
                ),
                "selected_sequence_score_on_reference_panel": reference_score_of_selected,
                "reference_best_score": float(reference_scores[reference_best]),
                "absolute_regret_on_reference_panel": float(regret),
                "relative_regret_on_reference_panel": float(relative_regret),
                "simulated_transitions": int(evaluation.simulated_transitions),
                "process_prefix_hash": hashlib.sha256(
                    np.ascontiguousarray(process_full[:count]).tobytes()
                ).hexdigest(),
                "efficacy_prefix_hash": hashlib.sha256(
                    np.ascontiguousarray(efficacy_full[:count]).tobytes()
                ).hexdigest(),
            }
        )
    return rows


def choose_particle_count(
    preflight: pd.DataFrame,
    candidate: int = 512,
    reference: int = 2048,
    minimum_action_agreement: float = 0.90,
    maximum_p95_relative_regret: float = 0.01,
) -> tuple[int, dict[str, Any]]:
    candidate_rows = preflight[pd.to_numeric(preflight["particles"]) == int(candidate)]
    if candidate_rows.empty:
        raise ValueError(f"No preflight rows for candidate particle count {candidate}")
    agreement = float(candidate_rows["first_action_agrees_with_reference"].mean())
    p95_regret = float(
        pd.to_numeric(
            candidate_rows["relative_regret_on_reference_panel"], errors="coerce"
        ).quantile(0.95)
    )
    passed = bool(
        agreement >= float(minimum_action_agreement)
        and p95_regret <= float(maximum_p95_relative_regret)
    )
    selected = int(candidate if passed else reference)
    return selected, {
        "candidate_particles": int(candidate),
        "reference_particles": int(reference),
        "minimum_action_agreement": float(minimum_action_agreement),
        "maximum_p95_relative_regret": float(maximum_p95_relative_regret),
        "observed_action_agreement": agreement,
        "observed_p95_relative_regret": p95_regret,
        "candidate_passed": passed,
        "selected_particles": selected,
    }


def reconstruct_state_from_rollout(
    panel: pd.DataFrame,
    rollout: pd.DataFrame,
    model: FastFrozenLinearModelAdapter,
    contract: ActionContract,
    state_std: Mapping[str, float],
    state_bounds: Mapping[str, tuple[float, float]],
    covariance: np.ndarray,
    climatology: Mapping[int, Mapping[str, float]],
    cell_id: str,
    scenario: str,
    evaluation_seed: int,
    target_month: int,
    initial_budget: float,
) -> SimState:
    """Replay an uploaded Stage 5A.1 exhaustive trajectory to a decision state."""
    dates = pd.to_datetime(panel["date"], errors="coerce")
    start_date = pd.to_datetime(rollout["date"], errors="coerce").min()
    start_rows = panel[
        (panel["cell_id"].astype(str) == str(cell_id)) & (dates == start_date)
    ]
    if len(start_rows) != 1:
        raise ValueError(
            f"Cannot recover initial row for {cell_id} at {start_date}: {len(start_rows)}"
        )
    state = make_initial_state(start_rows.iloc[0], initial_budget)
    simulator = ControlledPeatlandSimulator(
        model=model,
        contract=contract,
        state_std=state_std,
        state_bounds=state_bounds,
        residual_covariance=covariance,
        scenario=scenario,
        seed=evaluation_seed + 17,
    )
    draws = ExogenousDraws.generate(
        max(int(target_month), 1), len(model.target_names), int(evaluation_seed)
    )
    context = rollout[
        (rollout["policy"] == "exhaustive_mpc")
        & (rollout["cell_id"].astype(str) == str(cell_id))
        & (rollout["scenario"].astype(str) == str(scenario))
        & (pd.to_numeric(rollout["seed"], errors="coerce") == int(evaluation_seed))
    ].copy()
    if context.empty:
        raise ValueError(
            f"Missing exhaustive rollout for {cell_id}/{scenario}/{evaluation_seed}"
        )
    context["month_index"] = pd.to_numeric(context["month_index"], errors="raise").astype(int)
    context = context.set_index("month_index")
    from run_peat_sim_first_mbrl_v2 import make_forcing_sequence

    for month in range(int(target_month)):
        executed_row = context.loc[month + 1]
        if isinstance(executed_row, pd.DataFrame):
            raise ValueError("Duplicate rollout state while reconstructing preflight context")
        action_id = int(executed_row["action_id"])
        dose = float(executed_row["action_dose"])
        subtype = str(executed_row["action_subtype"])
        action = ActionChoice(action_id, dose, subtype)
        forcing = make_forcing_sequence(state, 1, climatology)[0]
        result, _ = simulator.step_controlled(
            state,
            action,
            forcing,
            draws.process_standard_normal[month],
            draws.efficacy_standard_normal[month],
        )
        state = result.state
    return state


def select_preflight_contexts(
    top_sequences: pd.DataFrame,
    count_per_stratum: int = 6,
) -> pd.DataFrame:
    """Choose low/median/high-margin exhaustive-policy contexts without outcomes."""
    frame = top_sequences[
        (top_sequences["context_policy"] == "exhaustive_mpc")
        & (pd.to_numeric(top_sequences["rank"], errors="coerce") <= 2)
    ].copy()
    frame["rank"] = pd.to_numeric(frame["rank"], errors="raise").astype(int)
    frame["score"] = pd.to_numeric(frame["score"], errors="raise")
    key_columns = ["cell_id", "scenario", "seed", "month_index"]
    pivot = frame.pivot_table(index=key_columns, columns="rank", values="score", aggfunc="first")
    if 1 not in pivot.columns or 2 not in pivot.columns:
        raise ValueError("Top-sequence file cannot recover rank-one/rank-two margins")
    contexts = pivot.reset_index()
    contexts["margin"] = contexts[1] - contexts[2]
    contexts = contexts.sort_values("margin").reset_index(drop=True)
    if len(contexts) < 3 * int(count_per_stratum):
        raise ValueError("Too few exhaustive contexts for particle preflight")

    median = float(contexts["margin"].median())
    small = contexts.head(int(count_per_stratum)).copy()
    large = contexts.tail(int(count_per_stratum)).copy()
    excluded = set(map(tuple, small[key_columns].to_numpy())) | set(
        map(tuple, large[key_columns].to_numpy())
    )
    middle_pool = contexts[
        ~contexts[key_columns].apply(tuple, axis=1).isin(excluded)
    ].copy()
    middle_pool["distance_to_median"] = (middle_pool["margin"] - median).abs()
    middle = middle_pool.nsmallest(int(count_per_stratum), "distance_to_median").copy()
    small["margin_stratum"] = "small"
    middle["margin_stratum"] = "median"
    large["margin_stratum"] = "large"
    selected = pd.concat([small, middle, large], ignore_index=True)
    selected = selected.sort_values(
        ["margin_stratum", "scenario", "cell_id", "seed", "month_index"]
    ).reset_index(drop=True)
    selected["preflight_context_index"] = np.arange(len(selected), dtype=int)
    return selected


def compute_cell_model_error(
    transitions: pd.DataFrame,
    model: FastFrozenLinearModelAdapter,
    state_std: Mapping[str, float],
    train_end: str = "2022-12-01",
) -> pd.DataFrame:
    date_column = "date_t1" if "date_t1" in transitions.columns else "date"
    frame = transitions.copy()
    frame[date_column] = pd.to_datetime(frame[date_column], errors="coerce")
    frame = frame[frame[date_column] <= pd.Timestamp(train_end)].copy()
    target_columns = [f"{name}_t1" for name in model.target_names]
    required = ["cell_id", *model.feature_names, *target_columns]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise KeyError(f"Cannot compute per-cell frozen-model error; missing {missing}")
    frame = frame.dropna(subset=target_columns)
    predictions = model.predict_matrix(frame[model.feature_names])
    truth = frame[target_columns].to_numpy(dtype=np.float64)
    scales = np.asarray([state_std[name] for name in model.target_names], dtype=np.float64)
    row_mse = np.mean(((truth - predictions) / np.maximum(scales, 1e-12)) ** 2, axis=1)
    errors = pd.DataFrame(
        {
            "cell_id": frame["cell_id"].astype(str).to_numpy(),
            "row_macro_normalised_squared_error": row_mse,
        }
    )
    grouped = (
        errors.groupby("cell_id", as_index=False)
        .agg(
            model_error_rows=("row_macro_normalised_squared_error", "size"),
            model_residual_nrmse=(
                "row_macro_normalised_squared_error",
                lambda values: float(np.sqrt(np.mean(values))),
            ),
        )
    )
    return grouped


def select_spatial_cells(
    panel: pd.DataFrame,
    model_errors: pd.DataFrame,
    simulator: ControlledPeatlandSimulator,
    start_date: str,
    count: int,
) -> pd.DataFrame:
    """Deterministic maximin selection over ecological and model-skill axes."""
    frame = panel.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    target = pd.Timestamp(start_date)
    dates = frame["date"].dropna().sort_values().unique()
    if len(dates) == 0:
        raise ValueError("Panel has no valid dates")
    nearest = pd.Timestamp(min(dates, key=lambda value: abs(pd.Timestamp(value) - target)))
    subset = frame[frame["date"] == nearest].copy()
    required = [
        "cell_id",
        *model_errors.columns[:1],
        "ndvi",
        "ndwi",
        "bare_peat_fraction",
        "drainage_fraction",
        "elevation_m",
        "slope_deg",
        "peat_depth_cm",
    ]
    missing = [
        column
        for column in [
            "cell_id",
            "ndvi",
            "ndwi",
            "bare_peat_fraction",
            "drainage_fraction",
            "elevation_m",
            "slope_deg",
            "peat_depth_cm",
        ]
        if column not in subset.columns
    ]
    if missing:
        raise KeyError(f"Panel is missing Stage 5B cell-selection columns: {missing}")
    subset["cell_id"] = subset["cell_id"].astype(str)
    subset = subset.merge(model_errors, on="cell_id", how="inner")
    subset = subset.dropna(
        subset=[
            "ndvi",
            "ndwi",
            "bare_peat_fraction",
            "drainage_fraction",
            "elevation_m",
            "slope_deg",
            "peat_depth_cm",
            "model_residual_nrmse",
        ]
    ).copy()
    if len(subset) < int(count):
        raise ValueError(
            f"Only {len(subset)} eligible cells are available for a {count}-cell matrix"
        )

    health_values: list[float] = []
    for _, row in subset.iterrows():
        state = make_initial_state(row, budget=1.0)
        health_values.append(float(simulator.health_score(state)))
    subset["initial_health"] = health_values
    subset["restoration_need"] = (
        subset["bare_peat_fraction"].rank(pct=True)
        + subset["drainage_fraction"].rank(pct=True)
        + (1.0 - subset["ndvi"].rank(pct=True))
        + (1.0 - subset["ndwi"].rank(pct=True))
        + (1.0 - subset["initial_health"].rank(pct=True))
    ) / 5.0

    feature_names = [
        "bare_peat_fraction",
        "drainage_fraction",
        "ndvi",
        "ndwi",
        "elevation_m",
        "slope_deg",
        "initial_health",
        "model_residual_nrmse",
    ]
    matrix = subset[feature_names].to_numpy(dtype=np.float64)
    median = np.median(matrix, axis=0)
    q25 = np.quantile(matrix, 0.25, axis=0)
    q75 = np.quantile(matrix, 0.75, axis=0)
    scale = q75 - q25
    fallback = np.std(matrix, axis=0, ddof=1)
    scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, fallback)
    scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.0)
    z = (matrix - median) / scale

    # Start near the multivariate median; repeatedly add the cell farthest from
    # the already-selected set. This is deterministic and outcome-blind.
    first = int(np.argmin(np.sum(z**2, axis=1)))
    selected = [first]
    minimum_distance = np.sum((z - z[first]) ** 2, axis=1)
    while len(selected) < int(count):
        minimum_distance[selected] = -np.inf
        next_index = int(np.argmax(minimum_distance))
        selected.append(next_index)
        distance = np.sum((z - z[next_index]) ** 2, axis=1)
        minimum_distance = np.minimum(minimum_distance, distance)

    chosen = subset.iloc[selected].copy().reset_index(drop=True)
    chosen["selection_rank"] = np.arange(1, len(chosen) + 1, dtype=int)
    chosen["selection_method"] = "deterministic_robust_scaled_maximin"
    chosen["selection_date"] = str(nearest.date())
    for feature in feature_names + ["restoration_need"]:
        reference = pd.to_numeric(subset[feature], errors="coerce").dropna().sort_values().to_numpy()
        chosen[f"{feature}_percentile"] = [
            float(np.searchsorted(reference, float(value), side="right") / max(len(reference), 1))
            for value in pd.to_numeric(chosen[feature], errors="coerce")
        ]
    return chosen[
        [
            "selection_rank",
            "selection_method",
            "selection_date",
            "cell_id",
            *feature_names,
            "restoration_need",
            "model_error_rows",
            *[f"{name}_percentile" for name in feature_names + ["restoration_need"]],
        ]
    ]


def cell_clustered_bootstrap(
    summary: pd.DataFrame,
    primary_policy: str,
    baselines: Sequence[str],
    metrics: Sequence[str],
    horizons: Sequence[int],
    scenarios: Sequence[str],
    replicates: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Bootstrap cell-level paired policy differences, averaging seeds per cell."""
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(int(seed))
    for scenario in scenarios:
        for horizon in horizons:
            current = summary[
                (summary["scenario"] == scenario)
                & (pd.to_numeric(summary["horizon_months"]) == int(horizon))
            ]
            for baseline in baselines:
                for metric in metrics:
                    pivot = current.pivot_table(
                        index=["cell_id", "replicate"],
                        columns="policy",
                        values=metric,
                        aggfunc="first",
                    )
                    if primary_policy not in pivot.columns or baseline not in pivot.columns:
                        continue
                    difference = (pivot[primary_policy] - pivot[baseline]).dropna()
                    cell_values = difference.groupby(level="cell_id").mean()
                    values = cell_values.to_numpy(dtype=np.float64)
                    if len(values) == 0:
                        continue
                    samples = rng.integers(0, len(values), size=(int(replicates), len(values)))
                    bootstrap_means = np.mean(values[samples], axis=1)
                    rows.append(
                        {
                            "scenario": scenario,
                            "horizon_months": int(horizon),
                            "primary_policy": primary_policy,
                            "baseline_policy": baseline,
                            "metric": metric,
                            "cells": int(len(values)),
                            "paired_cell_mean_difference": float(np.mean(values)),
                            "paired_cell_median_difference": float(np.median(values)),
                            "cell_win_fraction": float(np.mean(values > 0)),
                            "bootstrap_replicates": int(replicates),
                            "bootstrap_ci95_low": float(
                                np.quantile(bootstrap_means, 0.025)
                            ),
                            "bootstrap_ci95_high": float(
                                np.quantile(bootstrap_means, 0.975)
                            ),
                        }
                    )
    return rows
