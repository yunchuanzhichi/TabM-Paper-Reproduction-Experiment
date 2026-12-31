"""Load the public benchmarks in fixed source row order."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import tarfile
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing, fetch_covtype, fetch_openml


DATASET_NAMES = ("adult", "covertype", "california_housing")
ADULT_COLUMNS = (
    "age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
    "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
    "hours-per-week", "native-country", "income",
)
ADULT_NUMERIC = ("age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week")
ADULT_CLASSES = ("<=50K", ">50K")
UCI_ADULT = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult"
UCI_COVERTYPE = "https://archive.ics.uci.edu/ml/machine-learning-databases/covtype/covtype.data.gz"
COVERTYPE_COLUMNS = (
    "Elevation", "Aspect", "Slope", "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology", "Horizontal_Distance_To_Roadways",
    "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm", "Horizontal_Distance_To_Fire_Points",
    *(f"Wilderness_Area_{n}" for n in range(4)),
    *(f"Soil_Type_{n}" for n in range(40)),
)
CALIFORNIA_COLUMNS = (
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
)


@dataclass(frozen=True)
class RawDataset:
    name: str
    task: str
    x: pd.DataFrame
    y: np.ndarray
    categorical_columns: tuple[str, ...] = ()
    class_names: tuple[str, ...] = ()
    source: str = ""

    @property
    def n_classes(self) -> int:
        return len(self.class_names)


def _download(url: str, path: Path, offline: bool) -> Path:
    if path.is_file():
        return path
    if offline:
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with urlopen(url, timeout=30) as incoming:
            with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                temporary = Path(handle.name)
                shutil.copyfileobj(incoming, handle)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def _adult_from_frame(frame: pd.DataFrame, source: str) -> RawDataset:
    if frame.shape != (48_842, 15):
        raise ValueError(f"Unexpected Adult dimensions: {frame.shape}")
    frame = frame.copy()
    target = frame.pop("income").astype("string").str.strip().str.rstrip(".")
    if set(target.unique()) != set(ADULT_CLASSES):
        raise ValueError("Adult targets must be <=50K or >50K")
    categorical = tuple(name for name in frame if name not in ADULT_NUMERIC)
    for name in categorical:
        frame[name] = frame[name].astype("string").str.strip().replace("?", pd.NA)
    labels = target.map({label: idx for idx, label in enumerate(ADULT_CLASSES)}).to_numpy(
        dtype=np.int64,
    )
    return RawDataset("adult", "binary", frame, labels, categorical, ADULT_CLASSES, source)


def _load_adult(raw_dir: Path, sklearn_dir: Path, offline: bool) -> RawDataset:
    directory = raw_dir / "adult"
    openml_csv = directory / "openml_1590.csv.gz"
    files = ("adult.data", "adult.test")
    if openml_csv.is_file() and not all((directory / name).is_file() for name in files):
        return _adult_from_frame(pd.read_csv(openml_csv), "OpenML Adult #1590")
    try:
        frames = []
        for filename in files:
            path = _download(f"{UCI_ADULT}/{filename}", directory / filename, offline)
            frames.append(pd.read_csv(
                path, header=None, names=ADULT_COLUMNS, comment="|",
                skipinitialspace=True, na_values="?",
            ))
        return _adult_from_frame(
            pd.concat(frames, ignore_index=True), "UCI Adult (adult.data then adult.test)",
        )
    except (OSError, ValueError) as uci_error:
        try:
            if openml_csv.exists():
                return _adult_from_frame(pd.read_csv(openml_csv), "OpenML Adult #1590")
            if offline:
                raise FileNotFoundError(openml_csv)
            bunch = fetch_openml(data_id=1590, as_frame=True, data_home=sklearn_dir, n_retries=1)
            if bunch.data.shape[1] != len(ADULT_COLUMNS) - 1:
                raise ValueError("OpenML Adult has an unexpected schema")
            # OpenML #1590 uses the UCI field order with different punctuation in names.
            frame = bunch.data.set_axis(ADULT_COLUMNS[:-1], axis=1).copy()
            frame["income"] = bunch.target
            result = _adult_from_frame(frame, "OpenML Adult #1590")
            directory.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=directory, suffix=".csv.gz", delete=False) as handle:
                temporary = Path(handle.name)
            try:
                frame.to_csv(temporary, index=False)
                temporary.replace(openml_csv)
            finally:
                temporary.unlink(missing_ok=True)
            return result
        except (OSError, ValueError) as openml_error:
            raise RuntimeError(
                f"Adult unavailable. Place adult.data and adult.test in {directory}. "
                f"UCI: {uci_error}. OpenML: {openml_error}"
            ) from openml_error


def _read_covertype_archive(path: Path) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_csv(path, header=None, dtype=np.float32)
    return frame.iloc[:, :-1].to_numpy(copy=False), frame.iloc[:, -1].to_numpy(dtype=np.int64)


def _read_covertype_sklearn(path: Path, download: bool) -> tuple[np.ndarray, np.ndarray]:
    data, labels = fetch_covtype(
        data_home=path, shuffle=False, download_if_missing=download,
        n_retries=1, return_X_y=True,
    )
    return np.asarray(data, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def _load_covertype(raw_dir: Path, sklearn_dir: Path, offline: bool) -> RawDataset:
    local = raw_dir / "covertype" / "covtype.data.gz"
    if local.is_file():
        features, target = _read_covertype_archive(local)
    else:
        try:
            features, target = _read_covertype_sklearn(sklearn_dir, download=False)
        except (OSError, ValueError) as cache_error:
            if offline:
                raise RuntimeError(
                    f"Covertype unavailable offline. Place the official covtype.data.gz at {local}."
                ) from cache_error
            try:
                features, target = _read_covertype_archive(_download(UCI_COVERTYPE, local, offline))
            except (OSError, ValueError) as uci_error:
                try:
                    features, target = _read_covertype_sklearn(sklearn_dir, download=True)
                except (OSError, ValueError) as sklearn_error:
                    raise RuntimeError(
                        f"Covertype unavailable. Place the official covtype.data.gz at {local}. "
                        f"UCI: {uci_error}. scikit-learn: {sklearn_error}"
                    ) from sklearn_error
    if features.shape != (581_012, 54) or tuple(np.unique(target)) != tuple(range(1, 8)):
        raise ValueError("Covertype must have 581012 rows, 54 features, and original labels 1–7")
    return RawDataset(
        "covertype", "multiclass", pd.DataFrame(features, columns=COVERTYPE_COLUMNS),
        target - 1, class_names=tuple(str(n) for n in range(1, 8)),
        source="UCI Covertype (original row order)",
    )


def _read_california_archive(path: Path) -> tuple[np.ndarray, np.ndarray]:
    # Read only the named data member and do not extract the archive.
    with tarfile.open(path, mode="r:gz") as archive:
        member = archive.extractfile("CaliforniaHousing/cal_housing.data")
        if member is None:
            raise ValueError("Missing CaliforniaHousing/cal_housing.data archive member")
        with member:
            rows = np.loadtxt(member, delimiter=",")
    if rows.shape != (20_640, 9):
        raise ValueError(f"Unexpected California Housing archive dimensions: {rows.shape}")
    longitude, latitude, age, rooms, bedrooms, population, households, income, value = rows.T
    if np.any(households <= 0):
        raise ValueError("The raw California Housing data must have positive household counts")
    x = np.column_stack((
        income, age, rooms / households, bedrooms / households,
        population, population / households, latitude, longitude,
    ))
    return x, value / 100_000.0


def _load_california(raw_dir: Path, sklearn_dir: Path, offline: bool) -> RawDataset:
    local = raw_dir / "california_housing" / "cal_housing.tgz"
    if local.is_file():
        features, target = _read_california_archive(local)
    else:
        try:
            features, target = fetch_california_housing(
                data_home=sklearn_dir, return_X_y=True,
                download_if_missing=not offline, n_retries=1,
            )
        except (OSError, ValueError) as error:
            raise RuntimeError(
                "California Housing unavailable. Place scikit-learn's original "
                f"cal_housing.tgz archive at {local}. Fetch error: {error}"
            ) from error
    if features.shape != (20_640, 8) or not np.all(np.isfinite(target)):
        raise ValueError("California Housing must have 20640 rows, 8 features, and finite targets")
    return RawDataset(
        "california_housing", "regression",
        pd.DataFrame(features.astype(np.float32), columns=CALIFORNIA_COLUMNS),
        np.asarray(target, dtype=np.float32), source="StatLib / scikit-learn California Housing",
    )


_LOADERS = {
    "adult": _load_adult,
    "covertype": _load_covertype,
    "california_housing": _load_california,
}


def load_dataset(name: str, data_dir: Path | str, *, offline: bool = False) -> RawDataset:
    """Load a benchmark. Local raw files and prior downloads support offline reuse."""
    if name not in _LOADERS:
        raise ValueError(f"Unknown dataset {name!r}; choose from {DATASET_NAMES}")
    base = Path(data_dir)
    return _LOADERS[name](base / "raw", base / "sklearn", offline)
