"""Create reproducible data splits and fit transformations on training rows only."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .dataset import RawDataset


@dataclass(frozen=True)
class PreparedDataset:
    name: str
    task: str
    n_classes: int
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    idx_train: np.ndarray
    idx_val: np.ndarray
    idx_test: np.ndarray
    feature_names: tuple[str, ...]
    class_names: tuple[str, ...] = ()
    source: str = ""
    split_path: Path | None = None
    fingerprint: str = ""


def _fingerprint(raw: RawDataset) -> str:
    """Tie saved row indices to the exact input rows, order, and source schema."""
    digest = sha256()
    schema = (raw.name, raw.task, tuple(raw.x.columns), tuple(raw.categorical_columns))
    digest.update(repr(schema).encode("utf-8"))
    rows = pd.util.hash_pandas_object(raw.x, index=False).to_numpy(dtype="<u8")
    y_dtype = "<f4" if raw.task == "regression" else "<i8"
    digest.update(rows.tobytes())
    digest.update(np.asarray(raw.y, dtype=y_dtype).tobytes())
    return digest.hexdigest()


def _sample_fold(
    indices: np.ndarray, population: int, labels: np.ndarray | None, rng: np.random.Generator,
) -> np.ndarray:
    if population == len(indices):
        return indices
    if labels is None:
        return rng.choice(indices, size=population, replace=False)

    _, membership, counts = np.unique(labels[indices], return_inverse=True, return_counts=True)
    if population < len(counts):
        raise ValueError("Smoke limit is too small to include each class in all three splits")
    ideal_counts = population * counts / counts.sum()
    quotas = np.maximum(np.floor(ideal_counts).astype(int), 1)
    # Preserve the empirical class proportions as closely as one sample per class permits.
    while quotas.sum() < population:
        scores = np.where(quotas < counts, ideal_counts - quotas, -np.inf)
        quotas[scores.argmax()] += 1
    while quotas.sum() > population:
        scores = np.where(quotas > 1, ideal_counts - quotas, np.inf)
        quotas[scores.argmin()] -= 1

    sample = np.concatenate([
        rng.choice(indices[membership == i], size=count, replace=False)
        for i, count in enumerate(quotas)
    ])
    return rng.permutation(sample)


def _new_splits(
    count: int, labels: np.ndarray | None, seed: int, subset_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train, held_out = train_test_split(
        np.arange(count), test_size=0.30, random_state=seed, stratify=labels,
    )
    held_out_labels = None if labels is None else labels[held_out]
    val, test = train_test_split(
        held_out, test_size=0.50, random_state=seed, stratify=held_out_labels,
    )
    if subset_count == count:
        return train, val, test

    train_size = subset_count * 7 // 10
    val_size = (subset_count - train_size) // 2
    test_size = subset_count - train_size - val_size
    rng = np.random.default_rng(seed)
    return (
        _sample_fold(train, train_size, labels, rng),
        _sample_fold(val, val_size, labels, rng),
        _sample_fold(test, test_size, labels, rng),
    )


def _load_or_create_splits(
    path: Path, count: int, labels: np.ndarray | None, seed: int, subset_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    keys = ("idx_train", "idx_val", "idx_test")
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as cached:
                folds = tuple(cached[name] for name in keys)
            if all(fold.ndim == 1 and fold.dtype.kind in "iu" and fold.size for fold in folds):
                all_indices = np.concatenate(folds)
                if (
                    len(all_indices) == subset_count
                    and all_indices.min() >= 0
                    and all_indices.max() < count
                    and np.unique(all_indices).size == subset_count
                ):
                    return folds
        except (OSError, ValueError, KeyError, BadZipFile):
            # Incomplete or damaged caches can be rebuilt deterministically.
            pass

    folds = _new_splits(count, labels, seed, subset_count)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            np.savez_compressed(handle, **dict(zip(keys, folds)))
        except Exception:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return folds


def _build_transformer(
    columns: pd.Index, categorical: tuple[str, ...],
) -> ColumnTransformer:
    numeric = [name for name in columns if name not in categorical]
    return ColumnTransformer(
        [
            ("numeric", make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
            ), numeric),
            ("categorical", make_pipeline(
                SimpleImputer(strategy="constant", fill_value="__MISSING__", keep_empty_features=True),
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32),
            ), list(categorical)),
        ],
        remainder="drop", sparse_threshold=0, verbose_feature_names_out=True,
    )


def prepare_dataset(
    raw: RawDataset, data_dir: Path | str, split_seed: int = 42, limit: int | None = None,
) -> PreparedDataset:
    """Return train, validation, and test arrays with a shared, train-only feature transform."""
    count = len(raw.y)
    if len(raw.x) != count or not count:
        raise ValueError("Features and targets must have the same nonzero row count")
    if limit is not None and limit < 7:
        raise ValueError("Smoke limit must be at least seven rows")
    labels = None if raw.task == "regression" else raw.y
    fraction = "full" if limit is None else f"smoke-{min(limit, count)}"
    fingerprint = _fingerprint(raw)
    path = Path(data_dir) / "splits" / raw.name / f"v1-seed{split_seed}-{fraction}-{fingerprint[:16]}.npz"
    idx_train, idx_val, idx_test = _load_or_create_splits(
        path, count, labels, split_seed, count if limit is None else min(limit, count),
    )

    frame = raw.x
    if raw.categorical_columns:
        frame = frame.copy()
        for column in raw.categorical_columns:
            values = frame[column].astype(object)
            frame[column] = values.where(values.notna(), np.nan)
    transformer = _build_transformer(frame.columns, raw.categorical_columns)
    x_train = transformer.fit_transform(frame.iloc[idx_train])
    x_val = transformer.transform(frame.iloc[idx_val])
    x_test = transformer.transform(frame.iloc[idx_test])
    y = np.asarray(raw.y, dtype=np.float32 if labels is None else np.int64)

    return PreparedDataset(
        name=raw.name,
        task=raw.task,
        n_classes=raw.n_classes,
        x_train=np.ascontiguousarray(x_train, dtype=np.float32),
        y_train=y[idx_train],
        x_val=np.ascontiguousarray(x_val, dtype=np.float32),
        y_val=y[idx_val],
        x_test=np.ascontiguousarray(x_test, dtype=np.float32),
        y_test=y[idx_test],
        idx_train=idx_train,
        idx_val=idx_val,
        idx_test=idx_test,
        feature_names=tuple(transformer.get_feature_names_out()),
        class_names=raw.class_names,
        source=raw.source,
        split_path=path,
        fingerprint=fingerprint,
    )
