#!/usr/bin/env python3
"""PeatSim intervention simulator and categorical CEM planner.

This module bridges the frozen observational world model and the first genuine
model-based RL run. It deliberately keeps intervention effects bounded,
scenario-based and explicit. Moor Mapping supplies action identity, timing,
subtypes and sequencing; it does not supply causal effect magnitudes.

The module is importable by ``run_peat_sim_first_mbrl_v1.py`` and also exposes a
small ``--inspect-model`` CLI for checking a frozen model bundle before the
full run.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import datetime as dt
import hashlib
import inspect
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd


SCRIPT_VERSION = "2026-08-03-peat-sim-intervention-simulator-v2-linearworldmodel-adapter"
DEFAULT_STATE_NAMES = [
    "ndvi",
    "ndwi",
    "vv_asc_linear",
    "vh_asc_linear",
    "vv_desc_linear",
    "vh_desc_linear",
]
DEFAULT_FEATURE_NAMES = [
    "ndvi_t",
    "ndwi_t",
    "vv_asc_linear_t",
    "vh_asc_linear_t",
    "vv_desc_linear_t",
    "vh_desc_linear_t",
    "rainfall_mm_t",
    "temperature_c_t",
    "peat_depth_cm",
    "bare_peat_fraction",
    "drainage_fraction",
    "slope_deg",
    "elevation_m",
]


def sha256_file(path: Path, block_size: int = 2**20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (pd.Timestamp, dt.datetime, dt.date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return [json_safe(item) for item in value.tolist()]
    if isinstance(value, pd.Series):
        return json_safe(value.to_dict())
    if isinstance(value, pd.DataFrame):
        return json_safe(value.to_dict("records"))
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    try:
        missing = pd.isna(value)
        if isinstance(missing, (bool, np.bool_)) and bool(missing):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return value


def _first_present(mapping: Mapping[str, Any], keys: Iterable[str]) -> Any | None:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _as_2d(array: Any) -> np.ndarray:
    result = np.asarray(array, dtype=float)
    if result.ndim == 1:
        result = result[:, None]
    if result.ndim != 2:
        raise ValueError(f"Expected 2D predictions, got shape {result.shape}")
    return result


class FrozenModelAdapter:
    """Load a frozen sklearn/joblib transition model without retraining it.

    Supported layouts:
    * an estimator or sklearn Pipeline exposing ``predict``;
    * a mapping containing ``pipeline``/``model``/``estimator``;
    * a mapping with shared imputer/scaler plus one estimator per target;
    * a mapping with a multi-output estimator and optional target scaler.

    Feature and target names are read from the closure report when supplied.
    """

    def __init__(
        self,
        model_path: Path,
        report_path: Path | None = None,
        feature_names: Sequence[str] | None = None,
        target_names: Sequence[str] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.report_path = Path(report_path) if report_path else None
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Frozen model not found: {self.model_path}")

        report: dict[str, Any] = {}
        if self.report_path:
            if not self.report_path.is_file():
                raise FileNotFoundError(f"Model report not found: {self.report_path}")
            report = load_json(self.report_path)
        metadata = report.get("model_metadata", {}) if isinstance(report, dict) else {}

        self.feature_names = list(
            feature_names
            or metadata.get("feature_names")
            or report.get("features")
            or DEFAULT_FEATURE_NAMES
        )
        self.target_names = list(
            target_names
            or metadata.get("state_names")
            or report.get("state_targets")
            or DEFAULT_STATE_NAMES
        )
        self.report_metadata = metadata
        self.bundle = joblib.load(self.model_path)
        self.bundle_description = self._describe_bundle(self.bundle)

    @staticmethod
    def _predict_signature(predictor: Any) -> str | None:
        if not hasattr(predictor, "predict"):
            return None
        try:
            return str(inspect.signature(predictor.predict))
        except (TypeError, ValueError):
            return None

    @classmethod
    def _describe_bundle(cls, bundle: Any) -> dict[str, Any]:
        description = {"type": type(bundle).__name__}
        if isinstance(bundle, Mapping):
            description["keys"] = sorted(map(str, bundle.keys()))
            for key, value in bundle.items():
                if hasattr(value, "predict"):
                    description.setdefault("predictive_objects", []).append(
                        {
                            "key": str(key),
                            "type": type(value).__name__,
                            "predict_signature": cls._predict_signature(value),
                        }
                    )
        elif hasattr(bundle, "predict"):
            description["has_predict"] = True
            description["predict_signature"] = cls._predict_signature(bundle)
        return description

    def _prepare_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        missing = [name for name in self.feature_names if name not in frame.columns]
        if missing:
            raise KeyError(f"Frozen-model input is missing features: {missing}")
        prepared = frame[self.feature_names].apply(pd.to_numeric, errors="coerce")
        if prepared.isna().any().any():
            statistics = self.report_metadata.get("imputer_statistics", {})
            for column in prepared.columns:
                if prepared[column].isna().any():
                    fill = statistics.get(column)
                    if fill is None or not np.isfinite(float(fill)):
                        fill = prepared[column].median()
                    prepared[column] = prepared[column].fillna(float(fill))
        if not np.isfinite(prepared.to_numpy(dtype=float)).all():
            raise ValueError("Frozen-model feature matrix contains non-finite values after imputation")
        return prepared

    @staticmethod
    def _apply_transform(transformer: Any, values: Any) -> Any:
        if transformer is None:
            return values
        if hasattr(transformer, "transform"):
            return transformer.transform(values)
        if callable(transformer):
            return transformer(values)
        raise TypeError(f"Unsupported transformer type: {type(transformer).__name__}")

    @staticmethod
    def _inverse_transform(transformer: Any, values: Any) -> Any:
        if transformer is None:
            return values
        if hasattr(transformer, "inverse_transform"):
            return transformer.inverse_transform(values)
        return values

    def _current_state_matrix(self, prepared: pd.DataFrame) -> np.ndarray:
        state_columns = [f"{target}_t" for target in self.target_names]
        missing = [column for column in state_columns if column not in prepared.columns]
        if missing:
            raise KeyError(
                "Frozen model predict() requires state_t, but the current-state "
                f"columns are missing: {missing}"
            )
        state_t = prepared[state_columns].to_numpy(dtype=float)
        if not np.isfinite(state_t).all():
            raise ValueError("Current-state matrix contains non-finite values")
        return state_t

    @staticmethod
    def _predict_requires_state_t(predictor: Any) -> bool:
        """Return true for custom models exposing predict(X, state_t).

        The frozen PeatSim ``LinearWorldModel`` uses the second argument to add
        the current state for delta formulations (and keeps the same interface
        for direct formulations). A normal sklearn estimator exposes only
        ``predict(X)``. We inspect the bound method instead of guessing from the
        class name, so this also supports future compatible wrappers.
        """
        try:
            signature = inspect.signature(predictor.predict)
        except (TypeError, ValueError):
            return False

        parameters = list(signature.parameters.values())
        if any(parameter.name == "state_t" for parameter in parameters):
            return True

        positional = [
            parameter
            for parameter in parameters
            if parameter.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        required = [
            parameter
            for parameter in positional
            if parameter.default is inspect.Parameter.empty
        ]
        # ``predict`` is a bound method here, so ``self`` is not present.
        return len(required) >= 2

    def _call_predictor(
        self,
        predictor: Any,
        predictor_input: Any,
        prepared: pd.DataFrame,
    ) -> np.ndarray:
        if not hasattr(predictor, "predict"):
            raise TypeError(f"Object {type(predictor).__name__} does not expose predict()")

        if self._predict_requires_state_t(predictor):
            state_t = self._current_state_matrix(prepared)
            predictions = predictor.predict(predictor_input, state_t)
        else:
            predictions = predictor.predict(predictor_input)
        return _as_2d(predictions)

    def _predict_mapping(self, bundle: Mapping[str, Any], prepared: pd.DataFrame) -> np.ndarray:
        pipeline = _first_present(bundle, ["pipeline", "model_pipeline", "predictor", "final_model"])
        if pipeline is not None and hasattr(pipeline, "predict"):
            return self._call_predictor(pipeline, prepared, prepared)

        model = _first_present(bundle, ["model", "estimator", "regressor", "ridge", "ols"])
        imputer = _first_present(bundle, ["imputer", "x_imputer", "feature_imputer"])
        x_scaler = _first_present(bundle, ["x_scaler", "feature_scaler", "scaler"])
        y_scaler = _first_present(bundle, ["y_scaler", "target_scaler", "output_scaler"])

        matrix: Any = prepared
        matrix = self._apply_transform(imputer, matrix)
        matrix = self._apply_transform(x_scaler, matrix)

        if model is not None and hasattr(model, "predict"):
            predictions = self._call_predictor(model, matrix, prepared)
            predictions = _as_2d(self._inverse_transform(y_scaler, predictions))
            return predictions

        per_target = _first_present(bundle, ["models", "estimators", "target_models"])
        if isinstance(per_target, Mapping):
            columns: list[np.ndarray] = []
            for target in self.target_names:
                estimator = per_target.get(target)
                if estimator is None:
                    raise KeyError(f"Per-target model mapping is missing {target}")
                prediction = self._call_predictor(estimator, matrix, prepared).reshape(-1)
                columns.append(prediction)
            predictions = np.column_stack(columns)
            predictions = _as_2d(self._inverse_transform(y_scaler, predictions))
            return predictions

        # Some bundles put an estimator directly under an arbitrary key.
        predictive = [value for value in bundle.values() if hasattr(value, "predict")]
        if len(predictive) == 1:
            predictions = self._call_predictor(predictive[0], prepared, prepared)
            return predictions

        raise TypeError(
            "Could not identify a predictive estimator in frozen model bundle. "
            f"Bundle description: {self.bundle_description}"
        )

    def predict_matrix(self, frame: pd.DataFrame) -> np.ndarray:
        prepared = self._prepare_frame(frame)
        if isinstance(self.bundle, Mapping):
            predictions = self._predict_mapping(self.bundle, prepared)
        elif hasattr(self.bundle, "predict"):
            predictions = self._call_predictor(self.bundle, prepared, prepared)
        else:
            raise TypeError(
                "Frozen model must expose predict(X), predict(X, state_t), or be a supported mapping; "
                f"got {type(self.bundle).__name__}"
            )

        if predictions.shape[1] != len(self.target_names):
            raise ValueError(
                f"Frozen model returned {predictions.shape[1]} targets, expected "
                f"{len(self.target_names)} ({self.target_names})"
            )
        if not np.isfinite(predictions).all():
            raise ValueError("Frozen model produced non-finite predictions")
        return predictions

    def predict_one(self, features: Mapping[str, float]) -> dict[str, float]:
        frame = pd.DataFrame([{name: features[name] for name in self.feature_names}])
        values = self.predict_matrix(frame)[0]
        return {target: float(value) for target, value in zip(self.target_names, values)}

    def manifest(self) -> dict[str, Any]:
        return {
            "model_path": str(self.model_path),
            "model_sha256": sha256_file(self.model_path),
            "report_path": str(self.report_path) if self.report_path else None,
            "report_sha256": sha256_file(self.report_path) if self.report_path else None,
            "feature_names": self.feature_names,
            "target_names": self.target_names,
            "bundle": self.bundle_description,
        }


@dataclasses.dataclass(frozen=True)
class ActionChoice:
    action_id: int
    dose: float
    subtype: str = "default"

    @property
    def label(self) -> str:
        return f"a{self.action_id}_d{self.dose:g}_{self.subtype}"


@dataclasses.dataclass
class Intervention:
    action_id: int
    dose: float
    subtype: str
    start_month_index: int
    efficacy: float
    cost: float


@dataclasses.dataclass
class SimState:
    cell_id: str
    month_index: int
    date: pd.Timestamp
    dynamic: dict[str, float]
    static: dict[str, float]
    latent: dict[str, float]
    budget_remaining: float
    interventions: list[Intervention]
    last_action_month: dict[int, int]
    cumulative_reward: float = 0.0
    invalid_action_count: int = 0
    clip_count: int = 0

    def clone(self) -> "SimState":
        return copy.deepcopy(self)


@dataclasses.dataclass
class StepResult:
    state: SimState
    reward: float
    action_valid: bool
    invalid_reason: str | None
    action_cost: float
    clipped_targets: list[str]
    base_prediction: dict[str, float]
    action_increment: dict[str, float]
    process_noise: dict[str, float]


class ActionContract:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.raw = load_json(self.path)
        self.catalogue = {
            int(key): value for key, value in self.raw["action_catalogue"].items()
        }
        self.state_names = list(self.raw["state"]["dynamic"])
        self.latent_names = list(self.raw["state"]["latent"])
        self.prior_scenarios = dict(self.raw["prior_scenarios"])
        self.reward = dict(self.raw["reward"])
        self.gates = dict(self.raw["falsification_gates"])
        self.first_run_doses = {
            int(key): [float(v) for v in values]
            for key, values in self.raw["first_run_action_doses"].items()
        }

    def action(self, action_id: int) -> dict[str, Any]:
        if action_id not in self.catalogue:
            raise KeyError(f"Unknown action ID {action_id}")
        return self.catalogue[action_id]

    def scenario(self, name: str) -> dict[str, float]:
        if name not in self.prior_scenarios:
            raise KeyError(f"Unknown prior scenario {name!r}")
        return {key: float(value) for key, value in self.prior_scenarios[name].items()}

    def enabled_choices(self, include_scenario_only: bool = False) -> list[ActionChoice]:
        choices: list[ActionChoice] = []
        for action_id, doses in self.first_run_doses.items():
            spec = self.action(action_id)
            enabled = bool(spec.get("enabled", False))
            if include_scenario_only:
                enabled = enabled or bool(spec.get("scenario_only", False))
            if not enabled:
                continue
            subtype = (spec.get("subtypes") or ["default"])[0]
            for dose in doses:
                choices.append(ActionChoice(action_id, float(dose), subtype))
        if not any(choice.action_id == 0 for choice in choices):
            choices.insert(0, ActionChoice(0, 0.0, "default"))
        return choices

    def manifest(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "sha256": sha256_file(self.path),
            "contract_version": self.raw.get("contract_version"),
            "status": self.raw.get("status"),
        }


def _safe_quantile(series: pd.Series, q: float, fallback: float) -> float:
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        return fallback
    return float(values.quantile(q))


def compute_state_statistics(
    panel: pd.DataFrame,
    state_names: Sequence[str],
    train_end: str = "2022-12-31",
) -> tuple[dict[str, float], dict[str, tuple[float, float]]]:
    frame = panel.copy()
    if "date" in frame.columns:
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        train = frame[frame["date"] <= pd.Timestamp(train_end)]
        if train.empty:
            train = frame
    else:
        train = frame

    std: dict[str, float] = {}
    bounds: dict[str, tuple[float, float]] = {}
    for name in state_names:
        values = pd.to_numeric(train[name], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if values.empty:
            raise ValueError(f"No finite panel values for state {name}")
        robust_std = float(values.std(ddof=1))
        if not np.isfinite(robust_std) or robust_std <= 0:
            robust_std = max(float(values.max() - values.min()) / 6.0, 1e-6)
        std[name] = robust_std
        low = float(values.quantile(0.001))
        high = float(values.quantile(0.999))
        padding = max(0.10 * (high - low), 0.25 * robust_std)
        low -= padding
        high += padding
        if name in {"ndvi", "ndwi"}:
            low = max(-1.0, low)
            high = min(1.0, high)
        else:
            low = max(0.0, low)
            high = max(high, low + 1e-9)
        bounds[name] = (low, high)
    return std, bounds


def _nearest_psd(covariance: np.ndarray, minimum_eigenvalue: float = 1e-12) -> np.ndarray:
    covariance = np.asarray(covariance, dtype=float)
    covariance = (covariance + covariance.T) / 2.0
    values, vectors = np.linalg.eigh(covariance)
    values = np.maximum(values, minimum_eigenvalue)
    return (vectors * values) @ vectors.T


def estimate_residual_covariance(
    transitions: pd.DataFrame,
    model: FrozenModelAdapter,
    train_end: str = "2022-12-01",
    max_rows: int = 100_000,
    seed: int = 20260803,
) -> tuple[np.ndarray, dict[str, Any]]:
    frame = transitions.copy()
    date_column = "date_t1" if "date_t1" in frame.columns else "date"
    if date_column in frame.columns:
        frame[date_column] = pd.to_datetime(frame[date_column], errors="coerce")
        frame = frame[frame[date_column] <= pd.Timestamp(train_end)]
    target_columns = [f"{target}_t1" for target in model.target_names]
    missing = [column for column in model.feature_names + target_columns if column not in frame.columns]
    if missing:
        raise KeyError(f"Transitions file cannot estimate frozen residual covariance; missing {missing}")

    frame = frame.dropna(subset=target_columns)
    if len(frame) > max_rows:
        frame = frame.sample(max_rows, random_state=seed)
    predictions = model.predict_matrix(frame[model.feature_names])
    truth = frame[target_columns].to_numpy(dtype=float)

    # Detect a target-scaling mistake early rather than feeding nonsense into RL.
    truth_scale = np.nanstd(truth, axis=0, ddof=1)
    median_abs_z = np.nanmedian(
        np.abs(predictions - truth) / np.maximum(truth_scale, 1e-9), axis=0
    )
    if np.any(median_abs_z > 20):
        bad = {
            target: float(value)
            for target, value in zip(model.target_names, median_abs_z)
            if value > 20
        }
        raise ValueError(
            "Frozen model predictions appear to be on the wrong scale. "
            f"Median absolute residual z-scores >20: {bad}. Bundle={model.bundle_description}"
        )

    residuals = truth - predictions
    clipped = residuals.copy()
    for index in range(clipped.shape[1]):
        lo, hi = np.nanquantile(clipped[:, index], [0.01, 0.99])
        clipped[:, index] = np.clip(clipped[:, index], lo, hi)
    covariance = _nearest_psd(np.cov(clipped, rowvar=False, ddof=1))
    summary = {
        "rows": int(len(frame)),
        "target_columns": target_columns,
        "residual_mean": {
            target: float(value)
            for target, value in zip(model.target_names, np.mean(residuals, axis=0))
        },
        "residual_std": {
            target: float(value)
            for target, value in zip(model.target_names, np.std(residuals, axis=0, ddof=1))
        },
        "winsorised_covariance": covariance.tolist(),
        "median_absolute_residual_z": {
            target: float(value)
            for target, value in zip(model.target_names, median_abs_z)
        },
    }
    return covariance, summary


def monthly_forcing_climatology(
    panel: pd.DataFrame,
    train_end: str = "2022-12-31",
) -> dict[int, dict[str, float]]:
    frame = panel.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    train = frame[frame["date"] <= pd.Timestamp(train_end)].copy()
    if train.empty:
        train = frame.copy()
    train["month"] = train["date"].dt.month
    result: dict[int, dict[str, float]] = {}
    for month in range(1, 13):
        subset = train[train["month"] == month]
        result[month] = {
            "rainfall_mm": float(pd.to_numeric(subset["rainfall_mm"], errors="coerce").median()),
            "temperature_c": float(pd.to_numeric(subset["temperature_c"], errors="coerce").median()),
        }
    return result


def select_representative_initial_rows(
    panel: pd.DataFrame,
    start_date: str,
    count: int,
    seed: int = 20260803,
    explicit_cell_ids: Sequence[str] | None = None,
) -> pd.DataFrame:
    frame = panel.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    target_date = pd.Timestamp(start_date)
    available_dates = frame["date"].dropna().sort_values().unique()
    if len(available_dates) == 0:
        raise ValueError("Panel has no parseable dates")
    nearest = pd.Timestamp(min(available_dates, key=lambda value: abs(pd.Timestamp(value) - target_date)))
    subset = frame[frame["date"] == nearest].copy()
    required = [
        "cell_id",
        *DEFAULT_STATE_NAMES,
        "peat_depth_cm",
        "bare_peat_fraction",
        "drainage_fraction",
        "slope_deg",
        "elevation_m",
    ]
    missing = [name for name in required if name not in subset.columns]
    if missing:
        raise KeyError(f"Panel is missing initial-state columns: {missing}")
    subset = subset.dropna(subset=required).copy()
    if explicit_cell_ids:
        wanted = set(map(str, explicit_cell_ids))
        chosen = subset[subset["cell_id"].astype(str).isin(wanted)].copy()
        absent = sorted(wanted - set(chosen["cell_id"].astype(str)))
        if absent:
            raise ValueError(f"Requested cells are unavailable at {nearest.date()}: {absent}")
        return chosen.sort_values("cell_id")

    # Select across the restoration-need distribution rather than taking only extremes.
    def z(column: str) -> pd.Series:
        values = pd.to_numeric(subset[column], errors="coerce")
        scale = values.std(ddof=1)
        return (values - values.mean()) / (scale if np.isfinite(scale) and scale > 0 else 1.0)

    subset["restoration_need_score"] = (
        z("bare_peat_fraction")
        + z("drainage_fraction")
        - 0.70 * z("ndvi")
        - 0.55 * z("ndwi")
    )
    count = min(max(1, int(count)), len(subset))
    quantiles = np.linspace(0.55, 0.98, count)
    selected_indices: list[int] = []
    rng = np.random.default_rng(seed)
    for quantile in quantiles:
        target = float(subset["restoration_need_score"].quantile(quantile))
        candidates = subset.loc[(subset["restoration_need_score"] - target).abs().sort_values().index]
        for index in candidates.index:
            if index not in selected_indices:
                selected_indices.append(int(index))
                break
    if len(selected_indices) < count:
        remaining = subset.index.difference(selected_indices)
        extra = rng.choice(remaining.to_numpy(), size=count - len(selected_indices), replace=False)
        selected_indices.extend(map(int, extra))
    return subset.loc[selected_indices].sort_values("restoration_need_score")


def initialise_latent_state(row: Mapping[str, Any]) -> dict[str, float]:
    bare = float(np.clip(float(row.get("bare_peat_fraction", 0.0)), 0.0, 1.0))
    drainage = float(np.clip(float(row.get("drainage_fraction", 0.0)), 0.0, 1.0))
    ndvi = float(np.clip((float(row.get("ndvi", 0.5)) + 0.1) / 0.9, 0.0, 1.0))
    ndwi = float(np.clip((float(row.get("ndwi", 0.1)) + 0.2) / 0.7, 0.0, 1.0))
    return {
        "hydrological_recovery": float(np.clip(0.55 * ndwi + 0.45 * (1.0 - min(1.0, drainage / 0.15)), 0.0, 1.0)),
        "surface_stability": float(np.clip(0.65 * (1.0 - min(1.0, bare / 0.10)) + 0.35 * ndvi, 0.0, 1.0)),
        "vegetation_establishment": ndvi,
        "sphagnum_establishment": float(np.clip(0.10 * ndvi + 0.15 * ndwi, 0.0, 0.30)),
        "vegetation_dominance": 0.50,
        "vascular_diversity": 0.20,
    }


def make_initial_state(row: Mapping[str, Any], budget: float = 1.0) -> SimState:
    date = pd.Timestamp(row["date"])
    return SimState(
        cell_id=str(row["cell_id"]),
        month_index=0,
        date=date,
        dynamic={name: float(row[name]) for name in DEFAULT_STATE_NAMES},
        static={
            name: float(row[name])
            for name in [
                "peat_depth_cm",
                "bare_peat_fraction",
                "drainage_fraction",
                "slope_deg",
                "elevation_m",
            ]
        },
        latent=initialise_latent_state(row),
        budget_remaining=float(budget),
        interventions=[],
        last_action_month={},
    )


class PeatlandSimulator:
    def __init__(
        self,
        model: FrozenModelAdapter,
        contract: ActionContract,
        state_std: Mapping[str, float],
        state_bounds: Mapping[str, tuple[float, float]],
        residual_covariance: np.ndarray,
        scenario: str = "central",
        seed: int = 20260803,
    ) -> None:
        self.model = model
        self.contract = contract
        self.state_names = list(model.target_names)
        self.state_std = {name: float(state_std[name]) for name in self.state_names}
        self.state_bounds = {
            name: (float(state_bounds[name][0]), float(state_bounds[name][1]))
            for name in self.state_names
        }
        self.residual_covariance = _nearest_psd(np.asarray(residual_covariance, dtype=float))
        if self.residual_covariance.shape != (len(self.state_names), len(self.state_names)):
            raise ValueError(
                f"Residual covariance has shape {self.residual_covariance.shape}; expected "
                f"{(len(self.state_names), len(self.state_names))}"
            )
        self.scenario_name = scenario
        self.scenario = contract.scenario(scenario)
        self.rng = np.random.default_rng(seed)

    def clone(self, seed: int | None = None, scenario: str | None = None) -> "PeatlandSimulator":
        return PeatlandSimulator(
            model=self.model,
            contract=self.contract,
            state_std=self.state_std,
            state_bounds=self.state_bounds,
            residual_covariance=self.residual_covariance,
            scenario=scenario or self.scenario_name,
            seed=int(seed if seed is not None else self.rng.integers(0, 2**31 - 1)),
        )

    def _feature_dict(self, state: SimState, forcing: Mapping[str, float]) -> dict[str, float]:
        values: dict[str, float] = {}
        for feature in self.model.feature_names:
            base = feature[:-2] if feature.endswith("_t") else feature
            if base in state.dynamic:
                values[feature] = float(state.dynamic[base])
            elif base in forcing:
                values[feature] = float(forcing[base])
            elif feature in state.static:
                values[feature] = float(state.static[feature])
            elif base in state.static:
                values[feature] = float(state.static[base])
            else:
                statistics = self.model.report_metadata.get("imputer_statistics", {})
                if feature in statistics:
                    values[feature] = float(statistics[feature])
                else:
                    raise KeyError(f"Cannot construct frozen-model feature {feature}")
        return values

    def predict_base(self, state: SimState, forcing: Mapping[str, float]) -> dict[str, float]:
        return self.model.predict_one(self._feature_dict(state, forcing))

    @staticmethod
    def _curve_value(age_months: int, curve: Mapping[str, Any]) -> float:
        delay = int(curve.get("delay_months", 0) or 0)
        rise = max(float(curve.get("rise_months", 1) or 1), 1e-6)
        plateau = curve.get("plateau_months")
        decay = curve.get("decay_months")
        if age_months < delay:
            return 0.0
        effective_age = age_months - delay + 1
        growth = 1.0 - math.exp(-effective_age / rise)
        if plateau is not None and decay is not None and age_months > int(plateau):
            growth *= math.exp(-(age_months - int(plateau)) / max(float(decay), 1e-6))
        return float(np.clip(growth, 0.0, 1.0))

    def _validate_action(self, state: SimState, choice: ActionChoice) -> tuple[bool, str | None, float]:
        if choice.action_id == 0 or choice.dose <= 0:
            return True, None, 0.0
        spec = self.contract.action(choice.action_id)
        if not bool(spec.get("enabled", False)):
            return False, "action_disabled_in_first_mbrl_contract", 0.0
        cost = float(spec.get("base_cost", 0.0)) * float(choice.dose)
        if state.budget_remaining + 1e-12 < cost:
            return False, "insufficient_budget", 0.0
        cooldown = int(spec.get("cooldown_months", 0) or 0)
        previous = state.last_action_month.get(choice.action_id)
        if previous is not None and state.month_index - previous < cooldown:
            return False, "action_cooldown_active", 0.0

        p = spec.get("preconditions", {}) or {}
        latent = state.latent
        static = state.static
        if "max_hydrological_recovery" in p and latent["hydrological_recovery"] > float(p["max_hydrological_recovery"]):
            return False, "hydrology_already_recovered", 0.0
        if p.get("minimum_drainage_fraction_or_low_recovery"):
            if static["drainage_fraction"] < 0.003 and latent["hydrological_recovery"] >= 0.65:
                return False, "no_material_drainage_problem", 0.0
        if "max_surface_stability" in p and latent["surface_stability"] > float(p["max_surface_stability"]):
            return False, "surface_already_stable", 0.0
        if p.get("minimum_bare_peat_fraction_or_low_stability"):
            if static["bare_peat_fraction"] < 0.0005 and latent["surface_stability"] >= 0.65:
                return False, "no_material_bare_or_unstable_surface", 0.0
        for key, latent_name in [
            ("minimum_surface_stability", "surface_stability"),
            ("minimum_hydrological_recovery", "hydrological_recovery"),
            ("minimum_vegetation_establishment", "vegetation_establishment"),
            ("minimum_vegetation_dominance", "vegetation_dominance"),
        ]:
            if key in p and latent[latent_name] < float(p[key]):
                return False, f"precondition_failed_{latent_name}", 0.0
        if "max_sphagnum_establishment" in p and latent["sphagnum_establishment"] > float(p["max_sphagnum_establishment"]):
            return False, "sphagnum_already_established", 0.0
        return True, None, cost

    def _register_action(self, state: SimState, choice: ActionChoice, cost: float) -> None:
        if choice.action_id == 0 or choice.dose <= 0:
            return
        efficacy_sd = float(self.scenario["intervention_efficacy_sd"])
        efficacy = float(np.clip(self.rng.normal(1.0, efficacy_sd), 0.0, 2.0))
        state.interventions.append(
            Intervention(
                action_id=choice.action_id,
                dose=float(choice.dose),
                subtype=choice.subtype,
                start_month_index=state.month_index,
                efficacy=efficacy,
                cost=cost,
            )
        )
        state.budget_remaining -= cost
        state.last_action_month[choice.action_id] = state.month_index

    def _intervention_increments(self, state: SimState) -> tuple[dict[str, float], dict[str, float]]:
        dynamic_increment = {name: 0.0 for name in self.state_names}
        latent_increment = {name: 0.0 for name in state.latent}
        multiplier = float(self.scenario["effect_multiplier"])
        for intervention in state.interventions:
            spec = self.contract.action(intervention.action_id)
            curve = spec.get("effect_curve", {})
            age = state.month_index - intervention.start_month_index
            previous = self._curve_value(max(age - 1, -1), curve) if age > 0 else 0.0
            current = self._curve_value(age, curve)
            delta_curve = max(0.0, current - previous)
            scale = intervention.dose * intervention.efficacy * multiplier * delta_curve
            for target, peak_sd in (spec.get("peak_effect_sd") or {}).items():
                if target in dynamic_increment:
                    dynamic_increment[target] += float(peak_sd) * self.state_std[target] * scale
            for latent_name, peak_change in (spec.get("latent_peak_changes") or {}).items():
                if latent_name in latent_increment:
                    latent_increment[latent_name] += float(peak_change) * scale
        return dynamic_increment, latent_increment

    def health_score(self, state: SimState) -> float:
        weights = self.contract.reward["state_change_weights"]
        values: dict[str, float] = {}
        for target in ["ndvi", "ndwi"]:
            low, high = self.state_bounds[target]
            values[target] = float(np.clip((state.dynamic[target] - low) / max(high - low, 1e-9), 0.0, 1.0))
        values.update(state.latent)
        return float(sum(float(weights.get(name, 0.0)) * float(values.get(name, 0.0)) for name in weights))

    def step(
        self,
        state: SimState,
        choice: ActionChoice,
        forcing: Mapping[str, float],
        stochastic: bool = True,
    ) -> StepResult:
        next_state = state.clone()
        before_health = self.health_score(next_state)
        valid, invalid_reason, action_cost = self._validate_action(next_state, choice)
        if valid:
            self._register_action(next_state, choice, action_cost)
        else:
            next_state.invalid_action_count += 1

        base_prediction = self.predict_base(next_state, forcing)
        action_increment, latent_increment = self._intervention_increments(next_state)
        noise_vector = np.zeros(len(self.state_names), dtype=float)
        if stochastic:
            multiplier = float(self.scenario["process_noise_multiplier"])
            noise_vector = self.rng.multivariate_normal(
                mean=np.zeros(len(self.state_names)),
                cov=self.residual_covariance * multiplier**2,
            )
        process_noise = {
            name: float(value) for name, value in zip(self.state_names, noise_vector)
        }

        clipped_targets: list[str] = []
        for target in self.state_names:
            value = base_prediction[target] + action_increment[target] + process_noise[target]
            low, high = self.state_bounds[target]
            clipped = float(np.clip(value, low, high))
            if not math.isclose(clipped, value, rel_tol=0.0, abs_tol=1e-15):
                clipped_targets.append(target)
            next_state.dynamic[target] = clipped
        next_state.clip_count += len(clipped_targets)

        for name, increment in latent_increment.items():
            next_state.latent[name] = float(np.clip(next_state.latent[name] + increment, 0.0, 1.0))

        # Weak natural relaxation keeps latent variables from becoming permanent
        # certainties while preserving the intended long response timescales.
        next_state.latent["vegetation_dominance"] = float(
            np.clip(next_state.latent["vegetation_dominance"] + 0.002, 0.0, 1.0)
        )
        for name in ["hydrological_recovery", "surface_stability", "vegetation_establishment", "sphagnum_establishment", "vascular_diversity"]:
            next_state.latent[name] = float(np.clip(next_state.latent[name] * 0.9995, 0.0, 1.0))

        next_state.month_index += 1
        next_state.date = next_state.date + pd.offsets.MonthBegin(1)
        after_health = self.health_score(next_state)
        reward_config = self.contract.reward
        reward = after_health - before_health
        reward -= float(reward_config["action_cost_weight"]) * action_cost
        if not valid:
            reward -= float(reward_config["invalid_action_penalty"])
        reward -= float(reward_config["state_clipping_penalty"]) * len(clipped_targets)
        next_state.cumulative_reward += reward

        return StepResult(
            state=next_state,
            reward=float(reward),
            action_valid=valid,
            invalid_reason=invalid_reason,
            action_cost=float(action_cost),
            clipped_targets=clipped_targets,
            base_prediction=base_prediction,
            action_increment=action_increment,
            process_noise=process_noise,
        )


class CategoricalCEMPlanner:
    """Risk-sensitive categorical CEM over discrete action-dose choices."""

    def __init__(
        self,
        contract: ActionContract,
        planning_horizon_months: int = 18,
        decision_interval_months: int = 3,
        candidates: int = 192,
        elites: int = 24,
        iterations: int = 4,
        particles: int = 12,
        risk_aversion: float = 0.35,
        smoothing: float = 0.25,
        seed: int = 20260803,
    ) -> None:
        if candidates <= elites:
            raise ValueError("CEM candidates must exceed elites")
        self.contract = contract
        self.choices = contract.enabled_choices(include_scenario_only=False)
        self.planning_horizon_months = int(planning_horizon_months)
        self.decision_interval_months = int(decision_interval_months)
        self.decision_steps = int(math.ceil(planning_horizon_months / decision_interval_months))
        self.candidates = int(candidates)
        self.elites = int(elites)
        self.iterations = int(iterations)
        self.particles = int(particles)
        self.risk_aversion = float(risk_aversion)
        self.smoothing = float(smoothing)
        self.rng = np.random.default_rng(seed)

    def _forcing_at(self, forcing_sequence: Sequence[Mapping[str, float]], index: int) -> Mapping[str, float]:
        if not forcing_sequence:
            raise ValueError("Forcing sequence is empty")
        return forcing_sequence[min(index, len(forcing_sequence) - 1)]

    def _evaluate_sequence(
        self,
        simulator: PeatlandSimulator,
        initial_state: SimState,
        sequence: np.ndarray,
        forcing_sequence: Sequence[Mapping[str, float]],
        scenarios: Sequence[str],
    ) -> tuple[float, dict[str, float]]:
        returns: list[float] = []
        valid_sequences = 0
        discount = float(self.contract.reward["discount"])
        for particle in range(self.particles):
            scenario = scenarios[particle % len(scenarios)]
            sim = simulator.clone(
                seed=int(self.rng.integers(0, 2**31 - 1)),
                scenario=scenario,
            )
            state = initial_state.clone()
            total = 0.0
            valid_count = 0
            month_cursor = 0
            for action_index in sequence:
                choice = self.choices[int(action_index)]
                for within in range(self.decision_interval_months):
                    active_choice = choice if within == 0 else ActionChoice(0, 0.0, "default")
                    result = sim.step(
                        state,
                        active_choice,
                        self._forcing_at(forcing_sequence, month_cursor),
                        stochastic=True,
                    )
                    state = result.state
                    total += (discount**month_cursor) * result.reward
                    if result.action_valid:
                        valid_count += 1
                    month_cursor += 1
                    if month_cursor >= self.planning_horizon_months:
                        break
                if month_cursor >= self.planning_horizon_months:
                    break
            total += (discount**month_cursor) * float(self.contract.reward["terminal_health_weight"]) * sim.health_score(state)
            returns.append(float(total))
            if valid_count > 0:
                valid_sequences += 1

        values = np.asarray(returns, dtype=float)
        mean = float(values.mean())
        std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        q10 = float(np.quantile(values, 0.10))
        score = mean - self.risk_aversion * std + 0.10 * q10
        return score, {
            "mean_return": mean,
            "return_std": std,
            "q10_return": q10,
            "valid_particle_fraction": valid_sequences / max(self.particles, 1),
        }

    def plan(
        self,
        simulator: PeatlandSimulator,
        state: SimState,
        forcing_sequence: Sequence[Mapping[str, float]],
        scenarios: Sequence[str] = ("low", "central", "high"),
    ) -> tuple[ActionChoice, dict[str, Any]]:
        n_actions = len(self.choices)
        probabilities = np.full((self.decision_steps, n_actions), 1.0 / n_actions, dtype=float)
        best_sequence: np.ndarray | None = None
        best_score = -np.inf
        best_diagnostics: dict[str, float] = {}
        iteration_rows: list[dict[str, Any]] = []

        for iteration in range(self.iterations):
            sequences = np.column_stack(
                [
                    self.rng.choice(n_actions, size=self.candidates, p=probabilities[step])
                    for step in range(self.decision_steps)
                ]
            )
            scores = np.empty(self.candidates, dtype=float)
            diagnostics: list[dict[str, float]] = []
            for index, sequence in enumerate(sequences):
                score, diag = self._evaluate_sequence(
                    simulator,
                    state,
                    sequence,
                    forcing_sequence,
                    scenarios,
                )
                scores[index] = score
                diagnostics.append(diag)
                if score > best_score:
                    best_score = float(score)
                    best_sequence = sequence.copy()
                    best_diagnostics = diag

            elite_indices = np.argpartition(scores, -self.elites)[-self.elites :]
            elites = sequences[elite_indices]
            updated = np.zeros_like(probabilities)
            for step in range(self.decision_steps):
                counts = np.bincount(elites[:, step], minlength=n_actions).astype(float)
                updated[step] = counts / counts.sum()
            probabilities = self.smoothing * probabilities + (1.0 - self.smoothing) * updated
            probabilities = np.clip(probabilities, 1e-4, 1.0)
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            iteration_rows.append(
                {
                    "iteration": iteration,
                    "best_score": float(np.max(scores)),
                    "median_score": float(np.median(scores)),
                    "elite_mean_score": float(np.mean(scores[elite_indices])),
                    "first_action_probabilities": {
                        self.choices[index].label: float(probabilities[0, index])
                        for index in range(n_actions)
                    },
                }
            )

        if best_sequence is None:
            raise RuntimeError("CEM failed to produce a candidate sequence")
        first = self.choices[int(best_sequence[0])]
        return first, {
            "chosen_action": dataclasses.asdict(first),
            "best_score": best_score,
            "best_return_diagnostics": best_diagnostics,
            "best_sequence": [dataclasses.asdict(self.choices[int(index)]) for index in best_sequence],
            "iterations": iteration_rows,
            "choice_catalogue": [dataclasses.asdict(choice) for choice in self.choices],
        }


def forcing_sequence_from_climatology(
    start_date: pd.Timestamp,
    months: int,
    climatology: Mapping[int, Mapping[str, float]],
) -> list[dict[str, float]]:
    sequence: list[dict[str, float]] = []
    date = pd.Timestamp(start_date)
    for _ in range(months):
        values = climatology[int(date.month)]
        sequence.append({
            "rainfall_mm": float(values["rainfall_mm"]),
            "temperature_c": float(values["temperature_c"]),
        })
        date = date + pd.offsets.MonthBegin(1)
    return sequence


def inspect_model(model_path: Path, report_path: Path | None) -> None:
    model = FrozenModelAdapter(model_path, report_path)
    print(json.dumps(json_safe(model.manifest()), indent=2, ensure_ascii=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect the frozen model used by the PeatSim intervention simulator.")
    parser.add_argument("--inspect-model", type=Path, required=True)
    parser.add_argument("--model-report", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    inspect_model(args.inspect_model, args.model_report)


if __name__ == "__main__":
    main()
