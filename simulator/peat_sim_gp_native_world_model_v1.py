#!/usr/bin/env python3
"""GP-native planning runtime for the repaired PeatSim observational world model.

This module deliberately contains no action-effect priors.  It supplies a history-aware
GP transition adapter that can be plugged into the existing Stage5B-v2.1 intervention
simulator.  The simulator/action contract remains responsible for g(a_t, ...), action
costs, efficacy uncertainty, dynamic bare peat, constraints and rewards.

Uncertainty modes
-----------------
mean_only
    Primary repaired GP-mean ensemble only.
gp_predictive
    Primary GP mean + calibrated probabilistic-GP transition uncertainty.
gp_plus_process
    As above + validation-estimated *excess* process variance not already explained by
    calibrated GP predictive variance.  This is intentionally zero or small when the GP
    likelihood already explains one-step residual variance.

The old Ridge residual covariance must NOT be supplied to the outer vectorised simulator
when this adapter is used.  Use a zero residual covariance there; cross-target dependence
is represented here through the validation residual correlation matrix.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch

try:
    import gpytorch
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("gpytorch is required for the GP-native runtime") from exc

SCRIPT_VERSION = "2026-08-12-peat-sim-gp-native-world-model-v1.1-scalar-bridge"
LAGS = (1, 3, 6, 12)
RADAR_NAMES = ("vv_asc_linear", "vh_asc_linear", "vv_desc_linear", "vh_desc_linear")
VALID_MODES = {"mean_only", "gp_predictive", "gp_plus_process"}


class GPNativeRuntimeError(RuntimeError):
    pass


@dataclass
class _ResidentMember:
    model: Any
    likelihood: Any
    x_mean: np.ndarray
    x_scale: np.ndarray
    target_mean: float
    target_std: float
    formulation: str


def _nearest_correlation(matrix: np.ndarray) -> np.ndarray:
    a = np.asarray(matrix, dtype=float)
    a = (a + a.T) / 2.0
    vals, vecs = np.linalg.eigh(a)
    vals = np.maximum(vals, 1e-8)
    a = (vecs * vals) @ vecs.T
    d = np.sqrt(np.maximum(np.diag(a), 1e-12))
    a = a / np.outer(d, d)
    np.fill_diagonal(a, 1.0)
    return (a + a.T) / 2.0


def _build_member(closure: Any, payload: Mapping[str, Any], checkpoint: str, device: torch.device) -> _ResidentMember:
    if payload.get("kind") != "svgp":
        raise GPNativeRuntimeError(f"Expected svgp payload, got {payload.get('kind')!r}")
    inducing = torch.from_numpy(np.asarray(payload["inducing"], dtype=np.float32)).to(device)
    model = closure.ClosureSVGP(
        inducing,
        int(payload["input_dim"]),
        str(payload["kernel"]),
        tuple(int(x) for x in payload["calendar_indices"]),
    ).to(device)
    likelihood = gpytorch.likelihoods.GaussianLikelihood().to(device)
    model.load_state_dict(payload[f"{checkpoint}_state"])
    likelihood.load_state_dict(payload[f"{checkpoint}_likelihood_state"])
    model.eval(); likelihood.eval()
    model.requires_grad_(False); likelihood.requires_grad_(False)
    return _ResidentMember(
        model=model,
        likelihood=likelihood,
        x_mean=np.asarray(payload["x_mean"], dtype=float),
        x_scale=np.asarray(payload["x_scale"], dtype=float),
        target_mean=float(payload["target_mean"]),
        target_std=float(payload["target_std"]),
        formulation=str(payload["formulation"]),
    )


def _member_predict(
    member: _ResidentMember,
    X: np.ndarray,
    baseline: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    Xs = ((np.asarray(X, dtype=float) - member.x_mean) / member.x_scale).astype(np.float32)
    means: list[np.ndarray] = []
    variances: list[np.ndarray] = []
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        for start in range(0, len(Xs), int(batch_size)):
            tensor = torch.from_numpy(Xs[start:start + int(batch_size)]).to(device)
            dist = member.likelihood(member.model(tensor))
            means.append(dist.mean.cpu().numpy().astype(float))
            variances.append(dist.variance.clamp_min(1e-10).cpu().numpy().astype(float))
    mean_s = np.concatenate(means)
    var_s = np.concatenate(variances)
    if member.formulation == "direct":
        baseline = np.zeros_like(mean_s)
    mean = np.asarray(baseline, dtype=float).reshape(-1) + mean_s * member.target_std + member.target_mean
    var = np.maximum(var_s * member.target_std**2, 1e-12)
    return mean, var


def _combine(means: list[np.ndarray], variances: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    stack = np.stack(means, axis=0)
    mean = stack.mean(axis=0)
    var = np.mean(np.stack(variances, axis=0) + stack**2, axis=0) - mean**2
    return mean, np.maximum(var, 1e-12)


def make_gp_native_adapter_class(v21: Any):
    """Return a class compatible with the existing v2.1 vectorised simulator type check."""

    class GPNativePlanningAdapter(v21.FastFrozenLinearModelAdapter):
        def __init__(
            self,
            *,
            closure: Any,
            device: torch.device,
            base_features: Sequence[str],
            full_features: Sequence[str],
            states: Sequence[str],
            forcing_names: Sequence[str],
            linear_bundles: Mapping[str, Any],
            gp_mean_payloads: Mapping[str, Sequence[Mapping[str, Any]]],
            gp_prob_payloads: Mapping[str, Sequence[Mapping[str, Any]]],
            one_step_variance_scales: Sequence[float],
            residual_correlation: np.ndarray,
            process_excess_sd: Sequence[float],
            prediction_batch_size: int = 4096,
            uncertainty_mode: str = "gp_plus_process",
            seed: int = 20260811,
        ) -> None:
            # Do not call the linear adapter constructor: this adapter owns the exact repaired GP assets.
            self.planner_name = "gp_repaired_native"
            self.kind = "gp_native"
            self.closure = closure
            self.device = device
            self.base_features = list(base_features)
            self.full_features = list(full_features)
            self.feature_names = list(base_features)  # retained for simulator compatibility only
            self.target_names = list(states)
            self.forcing_names = list(forcing_names)
            self.imputer_statistics = np.zeros(len(self.feature_names), dtype=float)
            self.report_metadata = {}
            self.linear_bundles = dict(linear_bundles)
            self.prediction_batch_size = int(prediction_batch_size)
            self.one_step_variance_scales = np.asarray(one_step_variance_scales, dtype=float)
            self.process_excess_sd = np.asarray(process_excess_sd, dtype=float)
            if self.one_step_variance_scales.shape != (len(self.target_names),):
                raise GPNativeRuntimeError("variance scale shape mismatch")
            if self.process_excess_sd.shape != (len(self.target_names),):
                raise GPNativeRuntimeError("process excess SD shape mismatch")
            if (self.one_step_variance_scales <= 0).any() or (self.process_excess_sd < 0).any():
                raise GPNativeRuntimeError("invalid uncertainty scale")
            self.residual_correlation = _nearest_correlation(np.asarray(residual_correlation, dtype=float))
            if self.residual_correlation.shape != (len(self.target_names), len(self.target_names)):
                raise GPNativeRuntimeError("residual correlation shape mismatch")
            self.residual_cholesky = np.linalg.cholesky(self.residual_correlation + np.eye(len(self.target_names))*1e-10)
            self.base_seed = int(seed)
            self.set_uncertainty_mode(uncertainty_mode)

            self._mean_runtime: dict[str, list[_ResidentMember]] = {}
            self._prob_runtime: dict[str, list[_ResidentMember]] = {}
            for target in self.target_names:
                mp = list(gp_mean_payloads[target])
                pp = list(gp_prob_payloads[target])
                if len(mp) != 3 or len(pp) != 3:
                    raise GPNativeRuntimeError(f"Expected three GP seeds for {target}")
                self._mean_runtime[target] = [_build_member(closure, p, "mean", device) for p in mp]
                self._prob_runtime[target] = [_build_member(closure, p, "prob", device) for p in pp]

            self._ctx_date = None
            self._ctx_month = 0
            self._ctx_particles = 1
            self._ctx_state_history: dict[Any, np.ndarray] = {}
            self._ctx_forcing_history: dict[Any, Mapping[str, float]] = {}
            self._ctx_forcing_sequence: list[Mapping[str, float]] = []
            self._ctx_static: dict[str, float] = {}
            self._ctx_generated: dict[Any, np.ndarray] = {}
            self._ctx_rng = np.random.default_rng(self.base_seed)

        def set_uncertainty_mode(self, mode: str) -> None:
            mode = str(mode)
            if mode not in VALID_MODES:
                raise GPNativeRuntimeError(f"Unknown uncertainty mode {mode!r}; expected {sorted(VALID_MODES)}")
            self.uncertainty_mode = mode

        def set_prediction_context(
            self,
            *,
            planning_date: Any,
            pre_state_history: Mapping[Any, np.ndarray],
            pre_forcing_history: Mapping[Any, Mapping[str, float]],
            forcing_sequence: Sequence[Mapping[str, float]],
            static: Mapping[str, float],
            particles: int,
            seed: int | None = None,
        ) -> None:
            import pandas as pd
            self._ctx_date = pd.Timestamp(planning_date)
            self._ctx_state_history = {pd.Timestamp(k): np.asarray(v, dtype=float).copy() for k, v in pre_state_history.items()}
            self._ctx_forcing_history = {
                pd.Timestamp(k): {str(a): float(b) for a, b in v.items()}
                for k, v in pre_forcing_history.items()
            }
            self._ctx_forcing_sequence = [dict(x) for x in forcing_sequence]
            self._ctx_static = {str(k): float(v) for k, v in static.items()}
            self._ctx_particles = int(particles)
            if self._ctx_particles < 1:
                raise GPNativeRuntimeError("particles must be positive")
            self._ctx_generated = {}
            self._ctx_month = 0
            s = self.base_seed if seed is None else int(seed)
            # Planning date is included only to avoid accidental identical streams across dates.
            s = (s + 104729 * int(self._ctx_date.toordinal())) % (2**63 - 1)
            self._ctx_rng = np.random.default_rng(s)

        def _feature_matrices_from_context(self, flat_state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            import pandas as pd
            if self._ctx_date is None:
                raise GPNativeRuntimeError("set_prediction_context must be called before recursive planner prediction")
            month = int(self._ctx_month)
            date = self._ctx_date + pd.DateOffset(months=month)
            particles = int(self._ctx_particles)
            flat_state = np.asarray(flat_state, dtype=float)
            nrows = len(flat_state)
            if nrows % particles:
                raise GPNativeRuntimeError("planner state batch is not divisible by particles")
            nc = nrows // particles
            current = flat_state.reshape(nc, particles, len(self.target_names))
            self._ctx_generated[pd.Timestamp(date)] = current.copy()
            values: dict[str, np.ndarray] = {}
            state_lookup = {s: i for i, s in enumerate(self.target_names)}
            for s, j in state_lookup.items():
                values[f"{s}_t"] = current[..., j]
            forcing_now = self._ctx_forcing_sequence[min(month, len(self._ctx_forcing_sequence)-1)]
            for f in self.forcing_names:
                values[f"{f}_t"] = np.full((nc, particles), float(forcing_now[f]))
            for name, val in self._ctx_static.items():
                values[name] = np.full((nc, particles), float(val))
            target_month = (date + pd.DateOffset(months=1)).month
            values["target_month_sin"] = np.full((nc, particles), math.sin(2*math.pi*target_month/12.0))
            values["target_month_cos"] = np.full((nc, particles), math.cos(2*math.pi*target_month/12.0))
            for lag in LAGS:
                lag_date = pd.Timestamp(date) - pd.DateOffset(months=lag)
                if lag_date in self._ctx_generated:
                    lag_state = self._ctx_generated[lag_date]
                elif lag_date in self._ctx_state_history:
                    v = np.asarray(self._ctx_state_history[lag_date], dtype=float)
                    lag_state = np.broadcast_to(v.reshape(1, 1, -1), (nc, particles, len(self.target_names)))
                else:
                    raise GPNativeRuntimeError(f"Missing state history at {lag_date.date()}")
                for s, j in state_lookup.items():
                    values[f"{s}_t_lag{lag}"] = lag_state[..., j]
                if lag_date >= self._ctx_date:
                    idx = int((lag_date.year-self._ctx_date.year)*12 + lag_date.month-self._ctx_date.month)
                    lag_forcing = self._ctx_forcing_sequence[idx]
                else:
                    if lag_date not in self._ctx_forcing_history:
                        raise GPNativeRuntimeError(f"Missing forcing history at {lag_date.date()}")
                    lag_forcing = self._ctx_forcing_history[lag_date]
                for f in self.forcing_names:
                    values[f"{f}_t_lag{lag}"] = np.full((nc, particles), float(lag_forcing[f]))
            for radar in RADAR_NAMES:
                for suffix in ("_t", *[f"_t_lag{lag}" for lag in LAGS]):
                    raw = f"{radar}{suffix}"
                    values[raw.replace("_linear", "_log10")] = np.log10(np.maximum(values[raw], 1e-8))
            try:
                Xfull = np.column_stack([values[c].reshape(-1) for c in self.full_features])
                Xbase = np.column_stack([values[c].reshape(-1) for c in self.base_features])
            except KeyError as exc:
                raise GPNativeRuntimeError(f"Cannot construct GP feature {exc}") from exc
            if not np.isfinite(Xfull).all() or not np.isfinite(Xbase).all():
                raise GPNativeRuntimeError("Non-finite history-aware GP feature")
            return Xbase, Xfull

        def predict_distribution_matrices(self, Xbase: np.ndarray, Xfull: np.ndarray) -> dict[str, np.ndarray]:
            n = len(Xbase)
            primary_mean = np.empty((n, len(self.target_names)), dtype=float)
            prob_mean = np.empty_like(primary_mean)
            prob_var = np.empty_like(primary_mean)
            for j, target in enumerate(self.target_names):
                bundle = self.linear_bundles[target]
                baseline = bundle.predict(Xbase if bundle.feature_set == "base13" else Xfull)
                mm: list[np.ndarray] = []
                mv: list[np.ndarray] = []
                for member in self._mean_runtime[target]:
                    m, v = _member_predict(member, Xfull, baseline, self.device, self.prediction_batch_size)
                    mm.append(m); mv.append(v)
                primary_mean[:, j], _ = _combine(mm, mv)
                pm: list[np.ndarray] = []
                pv: list[np.ndarray] = []
                for member in self._prob_runtime[target]:
                    m, v = _member_predict(member, Xfull, baseline, self.device, self.prediction_batch_size)
                    pm.append(m); pv.append(v)
                prob_mean[:, j], prob_var[:, j] = _combine(pm, pv)
            role_gap_var = (prob_mean - primary_mean)**2
            raw_gp_var = np.maximum(prob_var + role_gap_var, 1e-12)
            calibrated_gp_var = raw_gp_var * self.one_step_variance_scales[None, :]
            process_var = self.process_excess_sd[None, :]**2
            total_var = calibrated_gp_var + process_var
            return {
                "mean": primary_mean,
                "prob_mean": prob_mean,
                "prob_var_raw": prob_var,
                "role_gap_var": role_gap_var,
                "gp_var_calibrated": calibrated_gp_var,
                "process_excess_var": np.broadcast_to(process_var, calibrated_gp_var.shape).copy(),
                "total_var": np.maximum(total_var, 1e-12),
            }

        def predict_matrices(self, Xbase: np.ndarray, Xfull: np.ndarray, state_t: np.ndarray | None = None) -> np.ndarray:
            return self.predict_distribution_matrices(Xbase, Xfull)["mean"]

        def predict_one(self, features: Mapping[str, float]) -> dict[str, float]:
            """Scalar-simulator compatibility bridge.

            The v2 scalar simulator calls ``model.predict_one(feature_dict)`` while the
            GP-native planner uses ``predict_numpy``.  This adapter deliberately does not
            initialise the affine/Ridge fields of ``FastFrozenLinearModelAdapter``, so the
            inherited ``predict_one`` must not be used.  Reconstruct the current state from
            the simulator feature dictionary and delegate to the exact GP-native recursive
            prediction path instead.

            This is valid only for a scalar context (one particle); batched MPC continues to
            call ``predict_numpy`` directly.
            """
            if self._ctx_date is None:
                raise GPNativeRuntimeError(
                    "set_prediction_context must be called before scalar GP-native prediction"
                )
            if int(self._ctx_particles) != 1:
                raise GPNativeRuntimeError(
                    f"predict_one requires a scalar one-particle context; got {self._ctx_particles}"
                )
            missing = [f"{name}_t" for name in self.target_names if f"{name}_t" not in features]
            if missing:
                raise GPNativeRuntimeError(
                    f"Scalar simulator feature dictionary is missing current-state fields: {missing}"
                )
            state_t = np.asarray(
                [[float(features[f"{name}_t"]) for name in self.target_names]],
                dtype=float,
            )
            # ``predict_numpy`` intentionally rebuilds the full history/calendar GP features
            # from the active prediction context; its first argument is ignored by this adapter.
            dummy_features = np.zeros((1, len(self.base_features)), dtype=float)
            prediction = self.predict_numpy(dummy_features, state_t)[0]
            if not np.isfinite(prediction).all():
                raise GPNativeRuntimeError("Scalar GP-native prediction produced non-finite values")
            return {name: float(value) for name, value in zip(self.target_names, prediction)}

        def predict_numpy(self, features: np.ndarray, state_t: np.ndarray) -> np.ndarray:
            # `features` is ignored because the old vectorised simulator only knows base13;
            # exact history/calendar features are rebuilt from the context above.
            Xbase, Xfull = self._feature_matrices_from_context(np.asarray(state_t, dtype=float))
            dist = self.predict_distribution_matrices(Xbase, Xfull)
            mean = dist["mean"]
            if self.uncertainty_mode == "mean_only":
                out = mean
            else:
                nrows = len(mean)
                p = self._ctx_particles
                nc = nrows // p
                z_gp = self._ctx_rng.standard_normal((p, len(self.target_names))) @ self.residual_cholesky.T
                gp_noise = np.sqrt(np.maximum(dist["gp_var_calibrated"], 1e-12)).reshape(nc, p, -1) * z_gp[None, :, :]
                out3 = mean.reshape(nc, p, -1) + gp_noise
                if self.uncertainty_mode == "gp_plus_process" and np.any(self.process_excess_sd > 0):
                    z_pr = self._ctx_rng.standard_normal((p, len(self.target_names))) @ self.residual_cholesky.T
                    out3 = out3 + self.process_excess_sd[None, None, :] * z_pr[None, :, :]
                out = out3.reshape(nrows, -1)
            self._ctx_month += 1
            return np.asarray(out, dtype=float)

    return GPNativePlanningAdapter


def make_gp_native_evaluator_class(v21: Any):
    """Wrap the v2.1 exhaustive evaluator so every candidate batch gets identical GP CRNs."""

    class GPNativeExhaustiveEvaluator(v21.DynamicBarePeatExhaustiveEvaluator):
        def set_history_context(
            self,
            *,
            planning_date: Any,
            state_history: Mapping[Any, np.ndarray],
            forcing_history: Mapping[Any, Mapping[str, float]],
        ) -> None:
            self._history_date = planning_date
            self._state_history = dict(state_history)
            self._forcing_history = dict(forcing_history)

        def evaluate_all(self, simulator, state, forcing_sequence, scenarios, benchmark_seed):
            self._active_gp_seed = int(benchmark_seed) + 7_919
            return super().evaluate_all(simulator, state, forcing_sequence, scenarios, benchmark_seed)

        def _evaluate_sequences(
            self,
            simulator,
            initial_state,
            sequences,
            forcing_sequence,
            scenarios,
            noise_standard_normal,
            efficacy_standard_normal,
        ):
            simulator.model.set_prediction_context(
                planning_date=self._history_date,
                pre_state_history=self._state_history,
                pre_forcing_history=self._forcing_history,
                forcing_sequence=forcing_sequence,
                static=initial_state.static,
                particles=self.particles,
                seed=getattr(self, "_active_gp_seed", 20260811),
            )
            return super()._evaluate_sequences(
                simulator,
                initial_state,
                sequences,
                forcing_sequence,
                scenarios,
                noise_standard_normal,
                efficacy_standard_normal,
            )

    return GPNativeExhaustiveEvaluator
