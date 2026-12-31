"""Run reproducible experiment grids and commit completed results atomically."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import platform
import sys
import tempfile
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml
from filelock import FileLock, Timeout


@dataclass(frozen=True)
class Run:
    dataset: str
    model: str
    k: int
    seed: int
    is_extra: bool = False

    @property
    def relative_path(self) -> Path:
        label = f"{self.model}_k{self.k:02d}" if self.model in {"tabm", "mlp_ensemble"} else self.model
        return Path(self.dataset) / label / f"seed-{self.seed}"


def run_grid(config: dict, args: argparse.Namespace) -> list[Run]:
    smoke = args.profile == "smoke"
    seeds = args.seeds or (config["smoke"]["seeds"] if smoke else config["seeds"])
    datasets = args.datasets or config["datasets"]
    runs = []
    models = [(m, False) for m in config["models"]]
    if args.include_extras:
        models += [(m, True) for m in config.get("extras", [])]
    for dataset in datasets:
        for spec, is_extra in models:
            model = spec["id"]
            k = int(spec["k"])
            if dataset not in spec.get("datasets", datasets):
                continue
            if args.models and model not in args.models:
                continue
            if model == "tabm" and args.k and k not in args.k:
                continue
            for seed in seeds:
                if seed in spec.get("seeds", seeds):
                    runs.append(Run(dataset, model, k, seed, is_extra))
    return list(dict.fromkeys(runs))


def version_info() -> dict:
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for distribution in ("numpy", "pandas", "scikit-learn", "torch", "tabm", "PyYAML"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = None
    return versions


def json_write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def signature(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def run_one(run: Run, train_run, data, root: Path, settings: dict) -> str:
    final = root / run.relative_path
    final.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(final.with_suffix(".lock")), timeout=0)
    try:
        with lock:
            run_settings = {
                **settings,
                "dataset": run.dataset,
                "model": run.model,
                "k": run.k,
                "seed": run.seed,
                "is_extra": run.is_extra,
            }
            fingerprint = signature(run_settings)
            if final.exists():
                result_path = final / "metrics.json"
                persisted = json.loads(result_path.read_text(encoding="utf-8"))
                if persisted.get("status") != "ok" or persisted.get("run_signature") != fingerprint:
                    raise ValueError(f"Existing result at {final} uses different settings. Select another --results-dir.")
                return "resumed"

            attempt = Path(tempfile.mkdtemp(prefix=f".{final.name}-", dir=final.parent))
            try:
                with (attempt / "run.log").open("w", encoding="utf-8", buffering=1) as log:
                    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                        print(f"Training {run.relative_path.as_posix()} with {settings['requested_device']}")
                        output = train_run(data, run.model, run.k, run.seed, settings["options"], settings["requested_device"], attempt)
                        print(f"Completed in {output['train_seconds']:.3f} seconds on {output['device']}")
                json_write(attempt / "metrics.json", {
                    **run_settings,
                    **output,
                    "schema_version": 1,
                    "run_signature": fingerprint,
                    "status": "ok",
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                })
                attempt.rename(final)
            except Exception as error:
                failure_dir = root / "failures" / run.relative_path.parent
                failure_dir.mkdir(parents=True, exist_ok=True)
                (attempt / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                failed_path = failure_dir / attempt.name.lstrip(".")
                attempt.rename(failed_path)
                print(f"[ERROR] {run.relative_path}: {error}. Log: {failed_path / 'error.txt'}", flush=True)
                return "failed"
            return "completed"
    except Timeout:
        print(f"[BUSY] {run.relative_path} is running in another process", flush=True)
        return "busy"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--profile", choices=("main", "smoke"), default="main")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--datasets", nargs="+", choices=("adult", "covertype", "california_housing"))
    parser.add_argument("--models", nargs="+", choices=("mlp", "hgb", "tabm", "constant", "mlp_ensemble"))
    parser.add_argument("--k", type=int, nargs="+", help="restrict the TabM configs")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--include-extras", action="store_true")
    parser.add_argument("--list", action="store_true", help="print the run matrix without loading data or training")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    runs = run_grid(config, args)
    if not runs:
        parser.error("No runs match the current selectors (extras need --include-extras).")
    if args.list:
        for run in runs:
            print(f"{run.relative_path.as_posix()}{' [extra]' if run.is_extra else ''}")
        print(f"{len(runs)} runs ({sum(run.is_extra for run in runs)} extra)")
        return 0

    from src.dataset import load_dataset
    from src.preprocess import prepare_dataset
    from src.train import train_run

    root = (args.results_dir or ROOT / "results" / args.profile).resolve()
    data_dir = args.data_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    versions = version_info()
    smoke = config["smoke"] if args.profile == "smoke" else {}
    limit = smoke.get("limit")
    split_seed = int(config["split_seed"])
    counts = dict(completed=0, resumed=0, failed=0, busy=0)
    print(f"Profile={args.profile} device={args.device} runs={len(runs)} results={root}", flush=True)
    for dataset in dict.fromkeys(run.dataset for run in runs):
        dataset_runs = [run for run in runs if run.dataset == dataset]
        try:
            data = prepare_dataset(load_dataset(dataset, data_dir), data_dir, split_seed=split_seed, limit=limit)
        except Exception as error:
            print(f"[DATA ERROR] {dataset}: {error}", file=sys.stderr, flush=True)
            counts["failed"] += len(dataset_runs)
            continue
        options = {**config["training"], **config.get("dataset_options", {}).get(dataset, {}), **smoke.get("training", {})}
        split_file = Path(data.split_path)
        settings = {
            "profile": args.profile,
            "limit": limit,
            "split_seed": split_seed,
            "split_sha256": hashlib.sha256(split_file.read_bytes()).hexdigest(),
            "data_fingerprint": data.fingerprint,
            "dataset_source": str(data.source),
            "task": data.task,
            "n_train": len(data.y_train),
            "n_val": len(data.y_val),
            "n_test": len(data.y_test),
            "requested_device": args.device,
            "versions": versions,
            "options": options,
        }
        for run in dataset_runs:
            print(f"[START] {run.relative_path.as_posix()}", flush=True)
            try:
                status = run_one(run, train_run, data, root, settings)
            except (OSError, ValueError) as error:
                print(f"[ERROR] {error}", file=sys.stderr, flush=True)
                status = "failed"
            counts[status] += 1
            print(f"[{status.upper()}] {run.relative_path.as_posix()} {sum(counts.values())}/{len(runs)}", flush=True)
    print(f"Summary: {counts}", flush=True)
    return int(counts["failed"] + counts["busy"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
