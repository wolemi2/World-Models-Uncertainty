#!/usr/bin/env python3
"""Core utilities for PeatSim Stage 5A.1 exhaustive-MPC benchmarking.

The Stage 5A audit established exact scalar/vectorised simulator parity.  Stage
5A.1 asks a different question: with seven executable action choices and three
six-month decision positions, does stochastic CEM recover the global optimum of
the complete 7**3 = 343 sequence space?

This module does not alter the action contract, reward, world model, simulator,
uncertainty scenarios, or outer paired evaluation draws.  It evaluates every
sequence using the already-validated vectorised simulator and common random
numbers, then compares the Stage 5A CEM choice with the exhaustive optimum.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import math
import time
from typing import Any, Mapping, Sequence

import numpy as np

from peat_sim_fast_cem_v3 import BatchEvaluation, VectorizedCategoricalCEMPlanner
from peat_sim_intervention_simulator_v2 import ActionChoice, ActionContract, PeatlandSimulator, SimState

SCRIPT_VERSION = "2026-08-04-peat-sim-stage5a1-exhaustive-core-v1"


def stable_context_seed(base_seed: int, *parts: Any) -> int:
    """Create a deterministic 32-bit seed from an experiment context."""
    payload = "|".join([str(int(base_seed)), *[str(part) for part in parts]])
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**32 - 1)


def sequence_key(sequence: Sequence[int]) -> tuple[int, ...]:
    return tuple(int(value) for value in sequence)


def enumerate_sequences(n_actions: int, decision_steps: int) -> np.ndarray:
    if n_actions < 1 or decision_steps < 1:
        raise ValueError("n_actions and decision_steps must be positive")
    return np.asarray(
        list(itertools.product(range(int(n_actions)), repeat=int(decision_steps))),
        dtype=np.int64,
    )


def sequence_labels(sequence: Sequence[int], choices: Sequence[ActionChoice]) -> list[str]:
    return [choices[int(index)].label for index in sequence]


def sequence_actions(sequence: Sequence[int], choices: Sequence[ActionChoice]) -> list[dict[str, Any]]:
    return [dataclasses.asdict(choices[int(index)]) for index in sequence]


def action_sequence_to_indices(
    action_rows: Sequence[Mapping[str, Any]],
    choices: Sequence[ActionChoice],
) -> np.ndarray:
    """Map Stage 5A JSON action objects back to planner choice indices."""
    lookup: dict[tuple[int, float, str], int] = {}
    relaxed: dict[tuple[int, float], list[int]] = {}
    for index, choice in enumerate(choices):
        exact = (int(choice.action_id), round(float(choice.dose), 12), str(choice.subtype))
        lookup[exact] = int(index)
        relaxed.setdefault((exact[0], exact[1]), []).append(int(index))

    result: list[int] = []
    for row in action_rows:
        action_id = int(row["action_id"])
        dose = round(float(row.get("dose", 0.0)), 12)
        subtype = str(row.get("subtype", "default"))
        exact = (action_id, dose, subtype)
        if exact in lookup:
            result.append(lookup[exact])
            continue
        candidates = relaxed.get((action_id, dose), [])
        if len(candidates) == 1:
            result.append(candidates[0])
            continue
        raise KeyError(
            f"Could not uniquely map action object to planner choice: {dict(row)}; "
            f"candidate_indices={candidates}"
        )
    return np.asarray(result, dtype=np.int64)


def concatenate_evaluations(parts: Sequence[BatchEvaluation]) -> BatchEvaluation:
    if not parts:
        raise ValueError("No batch evaluations were supplied")
    return BatchEvaluation(
        scores=np.concatenate([part.scores for part in parts]),
        mean_returns=np.concatenate([part.mean_returns for part in parts]),
        std_returns=np.concatenate([part.std_returns for part in parts]),
        q10_returns=np.concatenate([part.q10_returns for part in parts]),
        valid_particle_fraction=np.concatenate(
            [part.valid_particle_fraction for part in parts]
        ),
        simulated_transitions=int(sum(part.simulated_transitions for part in parts)),
    )


class ExhaustiveSequenceEvaluator(VectorizedCategoricalCEMPlanner):
    """Evaluate the complete discrete sequence space with common particles."""

    def __init__(
        self,
        contract: ActionContract,
        planning_horizon_months: int,
        decision_interval_months: int,
        particles: int,
        risk_aversion: float,
        seed: int,
        use_q10_term: bool = False,
        batch_size: int = 128,
    ) -> None:
        # Parent sampling settings are not used, but its validated vectorised
        # transition/objective implementation is reused exactly.
        super().__init__(
            contract=contract,
            planning_horizon_months=planning_horizon_months,
            decision_interval_months=decision_interval_months,
            candidates=2,
            elites=1,
            iterations=1,
            particles=particles,
            risk_aversion=risk_aversion,
            seed=seed,
            min_iterations=1,
            warm_start=False,
            use_q10_term=use_q10_term,
        )
        self.batch_size = max(1, int(batch_size))
        self.all_sequences = enumerate_sequences(len(self.choices), self.decision_steps)

    def evaluate_all(
        self,
        simulator: PeatlandSimulator,
        state: SimState,
        forcing_sequence: Sequence[Mapping[str, float]],
        scenarios: Sequence[str],
        benchmark_seed: int,
    ) -> tuple[BatchEvaluation, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(int(benchmark_seed))
        process = rng.standard_normal(
            (
                self.particles,
                self.planning_horizon_months,
                len(simulator.state_names),
            )
        )
        efficacy = rng.standard_normal((self.particles, self.decision_steps))
        parts: list[BatchEvaluation] = []
        for start in range(0, len(self.all_sequences), self.batch_size):
            stop = min(start + self.batch_size, len(self.all_sequences))
            parts.append(
                self._evaluate_sequences(
                    simulator,
                    state,
                    self.all_sequences[start:stop],
                    forcing_sequence,
                    scenarios,
                    process,
                    efficacy,
                )
            )
        return concatenate_evaluations(parts), process, efficacy

    def benchmark(
        self,
        simulator: PeatlandSimulator,
        state: SimState,
        forcing_sequence: Sequence[Mapping[str, float]],
        scenarios: Sequence[str],
        benchmark_seed: int,
        comparator_sequence: Sequence[int] | None = None,
        top_k: int = 20,
    ) -> tuple[ActionChoice, dict[str, Any], list[dict[str, Any]]]:
        started = time.perf_counter()
        evaluation, process, efficacy = self.evaluate_all(
            simulator,
            state,
            forcing_sequence,
            scenarios,
            benchmark_seed,
        )
        scores = np.asarray(evaluation.scores, dtype=np.float64)
        if len(scores) != len(self.all_sequences) or not np.isfinite(scores).all():
            raise RuntimeError("Exhaustive sequence evaluation produced invalid scores")
        order = np.argsort(scores, kind="stable")[::-1]
        best_index = int(order[0])
        best_sequence = self.all_sequences[best_index]
        best_score = float(scores[best_index])
        second_score = float(scores[int(order[1])]) if len(order) > 1 else None

        comparator: dict[str, Any] | None = None
        if comparator_sequence is not None:
            key = sequence_key(comparator_sequence)
            lookup = {sequence_key(row): index for index, row in enumerate(self.all_sequences)}
            if key not in lookup:
                raise KeyError(f"Comparator sequence is outside the exhaustive space: {key}")
            comparator_index = int(lookup[key])
            comparator_score = float(scores[comparator_index])
            # Rank 1 is best. Ties receive the best rank among tied scores.
            rank = 1 + int(np.sum(scores > comparator_score + 1e-15))
            regret = max(0.0, best_score - comparator_score)
            comparator = {
                "sequence_indices": list(map(int, key)),
                "sequence_labels": sequence_labels(key, self.choices),
                "score": comparator_score,
                "rank": rank,
                "regret": regret,
                "relative_regret": regret / max(abs(best_score), 1e-12),
                "first_action_agrees": bool(int(key[0]) == int(best_sequence[0])),
                "full_sequence_agrees": bool(key == sequence_key(best_sequence)),
            }

        top_rows: list[dict[str, Any]] = []
        for rank_index, sequence_index in enumerate(order[: max(1, int(top_k))], start=1):
            index = int(sequence_index)
            standard_error = float(
                evaluation.std_returns[index] / math.sqrt(max(self.particles, 1))
            )
            sequence = self.all_sequences[index]
            top_rows.append(
                {
                    "rank": rank_index,
                    "sequence_index": index,
                    "sequence_indices": json.dumps(list(map(int, sequence))),
                    "sequence_labels": json.dumps(sequence_labels(sequence, self.choices)),
                    "first_action_id": int(self.choices[int(sequence[0])].action_id),
                    "first_action_dose": float(self.choices[int(sequence[0])].dose),
                    "score": float(scores[index]),
                    "score_regret_to_best": float(best_score - scores[index]),
                    "mean_return": float(evaluation.mean_returns[index]),
                    "return_std": float(evaluation.std_returns[index]),
                    "return_standard_error": standard_error,
                    "mean_return_ci95_low": float(
                        evaluation.mean_returns[index] - 1.96 * standard_error
                    ),
                    "mean_return_ci95_high": float(
                        evaluation.mean_returns[index] + 1.96 * standard_error
                    ),
                    "q10_return": float(evaluation.q10_returns[index]),
                    "valid_particle_fraction": float(
                        evaluation.valid_particle_fraction[index]
                    ),
                }
            )

        best_action = self.choices[int(best_sequence[0])]
        diagnostics = {
            "chosen_action": dataclasses.asdict(best_action),
            "best_sequence_indices": list(map(int, best_sequence)),
            "best_sequence_labels": sequence_labels(best_sequence, self.choices),
            "best_sequence_actions": sequence_actions(best_sequence, self.choices),
            "best_score": best_score,
            "second_best_score": second_score,
            "score_margin_to_second": (
                None if second_score is None else best_score - second_score
            ),
            "best_mean_return": float(evaluation.mean_returns[best_index]),
            "best_return_std": float(evaluation.std_returns[best_index]),
            "best_q10_return": float(evaluation.q10_returns[best_index]),
            "best_valid_particle_fraction": float(
                evaluation.valid_particle_fraction[best_index]
            ),
            "comparator": comparator,
            "sequence_space_size": int(len(self.all_sequences)),
            "choice_count": int(len(self.choices)),
            "decision_steps": int(self.decision_steps),
            "particles": int(self.particles),
            "scenarios": list(map(str, scenarios)),
            "benchmark_seed": int(benchmark_seed),
            "process_draw_hash": hashlib.sha256(process.tobytes()).hexdigest(),
            "efficacy_draw_hash": hashlib.sha256(efficacy.tobytes()).hexdigest(),
            "simulated_transitions": int(evaluation.simulated_transitions),
            "elapsed_seconds": float(time.perf_counter() - started),
            "use_q10_term": bool(self.use_q10_term),
            "risk_aversion": float(self.risk_aversion),
        }
        return best_action, diagnostics, top_rows


@dataclasses.dataclass
class ReplayComparison:
    maximum_absolute_difference: float
    categorical_mismatch_count: int
    compared_rows: int
    compared_numeric_fields: list[str]
    compared_categorical_fields: list[str]
    mismatches: list[dict[str, Any]]

    @property
    def status(self) -> str:
        return (
            "PASS"
            if self.categorical_mismatch_count == 0
            and self.maximum_absolute_difference <= 1e-10
            else "FAIL"
        )
