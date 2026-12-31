"""Read completed runs and compute comparable, seed-level statistics."""

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "adult": ("Adult", "binary", "roc_auc"),
    "covertype": ("Covertype", "multiclass", "accuracy"),
    "california_housing": ("California Housing", "regression", "rmse"),
}
MAIN_MODELS = (
    ("mlp", 1), ("hgb", 1), ("tabm", 1), ("tabm", 4), ("tabm", 8), ("tabm", 16)
)
CLASSIFICATION_METRICS = ("accuracy", "roc_auc", "macro_f1", "log_loss")
REGRESSION_METRICS = ("rmse", "mae", "r2")
EFFICIENCY_METRICS = (
    "n_parameters", "train_seconds", "inference_seconds",
    "inference_ms_per_sample", "peak_rss_mb", "peak_cuda_allocated_mb",
    "checkpoint_bytes", "best_epoch", "n_epochs",
)
MEMBER_METRICS = ("member_disagreement", "mean_error_correlation")
GROUP_KEYS = ["dataset", "model", "k"]


@dataclass
class Run:
    folder: Path
    record: dict


def add_analysis_args(parser: argparse.ArgumentParser, kind: str) -> None:
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results" / "main")
    parser.add_argument(f"--{kind}-dir", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--allow-partial", action="store_true",
                        help="Allow missing runs and label the output incomplete.")


def output_directory(results_dir: Path, chosen: Path | None, kind: str) -> Path:
    if chosen is not None:
        return chosen
    return (results_dir.parent if results_dir.name == "main" else results_dir) / kind


def model_label(model: str, k: int) -> str:
    return {
        "mlp": "MLP", "hgb": "HistGradientBoosting", "tabm": f"TabM k={k}",
        "mlp_ensemble": f"Independent MLPs k={k}", "constant": "Constant",
    }[model]


def primary_metric(dataset: str) -> str:
    return DATASETS[dataset][2]


def _metric_names(dataset: str) -> tuple[str, ...]:
    return REGRESSION_METRICS if DATASETS[dataset][1] == "regression" else CLASSIFICATION_METRICS


def load_runs(results_dir: Path, seeds: list[int], allow_partial: bool) -> tuple[list[Run], dict]:
    if len(set(seeds)) != len(seeds):
        raise ValueError("--seeds must contain distinct integers.")
    expected = {(d, m, k, s) for d in DATASETS for m, k in MAIN_MODELS for s in seeds}
    runs = {}
    failed = []
    for path in sorted(results_dir.rglob("metrics.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data["status"] != "ok":
                failed.append(str(path.relative_to(results_dir)))
                continue
            dataset, model, seed = data["dataset"], data["model"], int(data["seed"])
            k = 1 if model in {"mlp", "hgb", "constant"} else int(data["k"])
            is_extra = bool(data.get("is_extra", False))
            key = (dataset, model, k, seed)
            if key not in expected and not is_extra:
                continue
            if dataset not in DATASETS or model not in {"mlp", "hgb", "tabm", "constant", "mlp_ensemble"}:
                raise ValueError(f"Unsupported dataset or model for {key}.")
            if key in runs:
                raise ValueError(f"Duplicate run key {key}.")
            if is_extra and key in expected:
                raise ValueError(f"Main grid run {key} is marked extra.")
            data.update(dataset=dataset, model=model, k=k, seed=seed, is_extra=is_extra)
            for name in _metric_names(dataset):
                value = data.get(f"test_{name}")
                if value is not None and (not isinstance(value, (int, float)) or not np.isfinite(value)):
                    raise ValueError(f"Invalid test_{name} value {value!r}.")
            metric = primary_metric(dataset)
            if data.get(f"test_{metric}") is None:
                raise ValueError(f"The primary metric test_{metric} is missing.")
            runs[key] = Run(path.parent, data)
        except (KeyError, OSError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    if not runs:
        raise ValueError(f"No successful selected runs were found under {results_dir}.")
    profiles = {run.record.get("profile", "main") for run in runs.values()}
    if len(profiles) != 1:
        raise ValueError("Run profiles are mixed. Choose one --results-dir per profile.")
    missing = sorted(expected - set(runs))
    coverage = {
        "profile": profiles.pop(),
        "expected_main_runs": len(expected),
        "completed_main_runs": len(expected) - len(missing),
        "extra_runs": sum(run.record["is_extra"] for run in runs.values()),
        "seeds": sorted(seeds),
        "complete": not missing,
        "missing_main_runs": [
            dict(dataset=d, model=m, k=k, seed=s) for d, m, k, s in missing
        ],
        "unsuccessful_metric_files": failed,
    }
    if missing and not allow_partial:
        example = ", ".join(f"{d}/{m}/k={k}/seed={s}" for d, m, k, s in missing[:5])
        raise ValueError(
            f"Completed {coverage['completed_main_runs']}/{len(expected)} main runs. "
            f"Missing examples: {example}. Use --allow-partial for labeled partial results."
        )
    return [runs[key] for key in sorted(runs)], coverage


def run_frame(runs: list[Run]) -> pd.DataFrame:
    columns = ["dataset", "model", "k", "seed", "is_extra", "device"]
    metric_names = (*CLASSIFICATION_METRICS, *REGRESSION_METRICS)
    columns += [f"{split}_{name}" for split in ("val", "test") for name in metric_names]
    columns += list(EFFICIENCY_METRICS)
    values = [{name: run.record.get(name) for name in columns} for run in runs]
    frame = pd.DataFrame(values, columns=columns)
    frame["device"] = frame["device"].fillna("unrecorded")
    return frame


def aggregate(frame: pd.DataFrame, group_keys: list[str], metrics: tuple[str, ...]) -> pd.DataFrame:
    """Sample standard deviation across runs, with the actual n per metric."""
    values = frame.copy()
    for metric in metrics:
        values[metric] = pd.to_numeric(values[metric], errors="coerce").replace(
            [np.inf, -np.inf], np.nan)
    groups = values.groupby(group_keys, sort=True, dropna=False)
    out = groups["seed"].nunique().rename("n_seeds").to_frame()
    for metric in metrics:
        out = out.join(groups[metric].agg(
            **{f"{metric}_mean": "mean", f"{metric}_std": "std", f"{metric}_n": "count"}))
    return out.reset_index()


def member_error_matrix(run: Run) -> tuple[np.ndarray, float, str]:
    """Test-set pairwise correlations and prediction disagreement."""
    path = run.folder / "predictions.npz"
    with np.load(path, allow_pickle=False) as predictions:
        y_true = np.asarray(predictions["y_true"]).reshape(-1)
        members = np.asarray(predictions["member_predictions"])
    k = run.record["k"]
    if members.ndim not in (2, 3) or members.shape[:2] != (len(y_true), k):
        raise ValueError(f"{path}: unexpected member prediction shape {members.shape}.")
    if not len(y_true) or not np.isfinite(members).all() or not np.isfinite(y_true).all():
        raise ValueError(f"{path}: empty or non-finite test predictions.")
    is_regression = DATASETS[run.record["dataset"]][1] == "regression"
    if is_regression and members.ndim == 2:
        point_predictions = members
        errors = members - y_true[:, None]
        kind = "mean_pairwise_absolute_difference"
    elif not is_regression and members.ndim == 3 and members.shape[2] >= 2:
        point_predictions = members.argmax(axis=2)
        errors = point_predictions != y_true[:, None]
        kind = "pairwise_class_disagreement_rate"
    else:
        raise ValueError(f"{path}: member prediction shape does not match the task.")

    centered = np.array(errors, dtype=np.float64, copy=True)
    centered -= centered.mean(axis=0, keepdims=True)
    norm = np.linalg.norm(centered, axis=0)
    denominator = norm[:, None] * norm[None, :]
    correlation = np.full((k, k), np.nan)
    np.divide(centered.T @ centered, denominator, out=correlation, where=denominator > 0)
    np.clip(correlation, -1, 1, out=correlation)

    pair_disagreement = []
    for i in range(k):
        for j in range(i + 1, k):
            a, b = point_predictions[:, i], point_predictions[:, j]
            pair_disagreement.append(np.mean(np.abs(a - b)) if is_regression else np.mean(a != b))
    return correlation, float(np.mean(pair_disagreement)), kind


def load_member_records(runs: list[Run]) -> tuple[pd.DataFrame, list[str]]:
    rows = []
    missing = []
    for run in runs:
        data = run.record
        if data["model"] not in {"tabm", "mlp_ensemble"} or data["k"] < 2:
            continue
        if not (run.folder / "predictions.npz").is_file():
            missing.append(str(run.folder))
            continue
        correlation, disagreement, kind = member_error_matrix(run)
        pairs = correlation[np.triu_indices(data["k"], k=1)]
        defined = pairs[np.isfinite(pairs)]
        row = {key: data[key] for key in (*GROUP_KEYS, "seed", "is_extra")}
        rows.append(dict(
            row, disagreement_definition=kind,
            error_definition="residual" if DATASETS[data["dataset"]][1] == "regression" else "misclassification",
            member_disagreement=disagreement,
            mean_error_correlation=float(np.mean(defined)) if len(defined) else np.nan,
            pairs=len(pairs), defined_correlation_pairs=len(defined),
        ))
    columns = [*GROUP_KEYS, "seed", "is_extra", "disagreement_definition", "error_definition",
               *MEMBER_METRICS, "pairs", "defined_correlation_pairs"]
    if missing:
        warnings.warn(f"Missing predictions.npz for {len(missing)} ensemble runs.", stacklevel=2)
    return pd.DataFrame(rows, columns=columns), missing


def collect_failure_cases(runs: list[Run], limit: int = 10) -> tuple[pd.DataFrame, list[str]]:
    """Select actual test errors, preserving the row indices saved by training."""
    rows, missing = [], []
    for run in runs:
        path = run.folder / "predictions.npz"
        if not path.is_file():
            missing.append(str(run.folder))
            continue
        with np.load(path, allow_pickle=False) as artifacts:
            target = np.asarray(artifacts["y_true"]).reshape(-1)
            prediction = np.asarray(artifacts["prediction"])
            indices = np.asarray(artifacts["test_indices"]).reshape(-1)
        if len(target) != len(prediction) or len(target) != len(indices):
            raise ValueError(f"{path}: predictions, targets, and indices have different lengths.")
        if not np.isfinite(target).all() or not np.isfinite(prediction).all():
            raise ValueError(f"{path}: non-finite predictions or targets.")

        if DATASETS[run.record["dataset"]][1] == "regression":
            point = prediction.reshape(-1)
            if len(point) != len(target):
                raise ValueError(f"{path}: expected one prediction per test target.")
            score = np.abs(point - target)
            candidates = np.flatnonzero(score > 0)
            criterion = "absolute_error"
        else:
            if prediction.ndim != 2 or prediction.shape[1] < 2:
                raise ValueError(f"{path}: expected test probabilities by class.")
            point = prediction.argmax(axis=1)
            score = prediction.max(axis=1)
            candidates = np.flatnonzero(point != target)
            criterion = "incorrect_class_confidence"
        selected = candidates[np.argsort(-score[candidates], kind="stable")[:limit]]
        model_key = {key: run.record[key] for key in (*GROUP_KEYS, "seed", "is_extra")}
        rows.extend(dict(
            model_key, rank=int(rank), test_index=int(indices[position]), actual=target[position],
            predicted=point[position], ranking_measure=criterion, score=score[position],
        ) for rank, position in enumerate(selected, start=1))
    columns = [*GROUP_KEYS, "seed", "is_extra", "rank", "test_index", "actual",
               "predicted", "ranking_measure", "score"]
    return pd.DataFrame(rows, columns=columns), missing
