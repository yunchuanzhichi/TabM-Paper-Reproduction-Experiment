"""Generate experiment figures from completed runs and saved predictions."""

import argparse
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis_common import (
    DATASETS, GROUP_KEYS, MAIN_MODELS, add_analysis_args, aggregate, load_runs,
    member_error_matrix, model_label, output_directory, primary_metric, run_frame,
)

METRIC_LABELS = {"roc_auc": "ROC-AUC", "accuracy": "Accuracy", "rmse": "RMSE"}
COLORS = {
    ("mlp", 1): "#45636f", ("hgb", 1): "#ac6240",
    ("tabm", 1): "#77a5be", ("tabm", 4): "#498baa",
    ("tabm", 8): "#266d93", ("tabm", 16): "#10445e",
    ("mlp_ensemble", 4): "#936d96", ("constant", 1): "#898d91",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbc8cc",
    "axes.labelcolor": "#203840", "text.color": "#203840", "xtick.color": "#344c53",
    "ytick.color": "#344c53", "savefig.facecolor": "white",
})


def panels(title, coverage, subtitle=None):
    if coverage["profile"] == "smoke":
        title += "  ·  smoke test"
    if not coverage["complete"]:
        title += (f"  ·  partial: {coverage['completed_main_runs']}/"
                  f"{coverage['expected_main_runs']} main runs")
    if subtitle:
        title += f"\n{subtitle}"
    figure, axes = plt.subplots(1, 3, figsize=(14.2, 4.7), layout="constrained")
    figure.suptitle(title, fontsize=14, fontweight="bold")
    for axis, (_, (name, _, _)) in zip(axes, DATASETS.items()):
        axis.set_title(name, fontsize=12)
    return figure, axes


def unavailable(axis, text="No completed data"):
    axis.text(0.5, 0.5, text, ha="center", va="center", transform=axis.transAxes, color="#526a71")
    axis.set_xticks([])
    axis.set_yticks([])
    axis.spines[["left", "bottom"]].set_visible(False)


def color(model, k):
    return COLORS.get((model, k), "#486a72")


def spread(value):
    return float(value) if pd.notna(value) else None


def ordered(frame):
    priority = {key: index for index, key in enumerate(MAIN_MODELS)}
    return sorted(frame.itertuples(index=False),
                  key=lambda row: (priority.get((row.model, row.k), len(priority)), row.model, row.k))


def performance(frame, coverage):
    figure, axes = panels("Model comparison", coverage, "Mean ± sample standard deviation across seeds")
    for axis, dataset in zip(axes, DATASETS):
        metric = primary_metric(dataset)
        key = f"test_{metric}"
        values = aggregate(frame[frame["dataset"] == dataset], GROUP_KEYS, (key,))
        rows = ordered(values)
        if not rows:
            unavailable(axis)
            continue
        labels = []
        for index, row in enumerate(rows):
            labels.append(model_label(row.model, row.k).replace("HistGradientBoosting", "HistGB"))
            axis.errorbar(index, getattr(row, f"{key}_mean"), yerr=spread(getattr(row, f"{key}_std")),
                          fmt="o", color=color(row.model, row.k), capsize=4, markersize=6)
        axis.set_xticks(range(len(labels)), labels, rotation=32, ha="right")
        axis.set_ylabel(METRIC_LABELS[metric] + (" ↓" if metric == "rmse" else " ↑"))
        axis.grid(axis="y", alpha=.24)
        axis.set_xlim(-.5, len(labels) - .5)
    return figure


def ensemble_size(frame, coverage):
    figure, axes = panels("TabM ensemble-size ablation", coverage,
                         "Mean ± sample standard deviation across seeds")
    for axis, dataset in zip(axes, DATASETS):
        metric = primary_metric(dataset)
        key = f"test_{metric}"
        subset = frame[(frame["dataset"] == dataset) & (frame["model"] == "tabm")]
        values = aggregate(subset, GROUP_KEYS, (key,)).sort_values("k")
        if values.empty:
            unavailable(axis)
            continue
        axis.plot(values["k"], values[f"{key}_mean"], color="#498baa", lw=1.7)
        for row in values.itertuples(index=False):
            axis.errorbar(row.k, getattr(row, f"{key}_mean"), yerr=spread(getattr(row, f"{key}_std")),
                          fmt="o", color=color(row.model, row.k), capsize=4)
        axis.set_xticks([1, 4, 8, 16])
        axis.set_xlabel("Ensemble members (k)")
        axis.set_ylabel(METRIC_LABELS[metric] + (" ↓" if metric == "rmse" else " ↑"))
        axis.grid(axis="y", alpha=.24)
    return figure


def learning_curves(runs, coverage):
    figure, axes = panels("Training loss", coverage,
                         "Each epoch averages the runs that reached it")
    traces = []
    for run in runs:
        data = run.record
        path = run.folder / "history.csv"
        if data["is_extra"] or data["model"] not in {"mlp", "tabm"} or not path.is_file():
            continue
        trace = pd.read_csv(path, usecols=["epoch", "train_loss"])
        trace["train_loss"] = pd.to_numeric(trace["train_loss"], errors="coerce")
        trace = trace[np.isfinite(trace["train_loss"])]
        trace = trace.groupby("epoch", as_index=False)["train_loss"].mean()
        traces.append(trace.assign(**{key: data[key] for key in (*GROUP_KEYS, "seed")}))
    if not traces:
        for axis in axes:
            unavailable(axis, "No saved training traces")
        return figure
    mean_trace = pd.concat(traces).groupby([*GROUP_KEYS, "epoch"], as_index=False)["train_loss"].mean()
    for axis, dataset in zip(axes, DATASETS):
        subset = mean_trace[mean_trace["dataset"] == dataset]
        if subset.empty:
            unavailable(axis, "No saved training traces")
            continue
        for (model, k), selected in subset.groupby(["model", "k"], sort=True):
            axis.plot(selected["epoch"], selected["train_loss"], marker="." if len(selected) == 1 else None,
                      color=color(model, k), label=model_label(model, k), linewidth=1.7)
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Training objective")
        axis.grid(axis="y", alpha=.24)
        axis.legend(frameon=False, fontsize=8)
    return figure


def training_time(frame, coverage):
    figure, axes = panels("Training time", coverage,
                         "Mean ± sample standard deviation across seeds · device shown for each model")
    for axis, dataset in zip(axes, DATASETS):
        subset = frame[(frame["dataset"] == dataset) & (frame["model"] != "constant")]
        values = aggregate(subset, [*GROUP_KEYS, "device"], ("train_seconds",))
        rows = ordered(values[values["train_seconds_mean"].notna()])
        if not rows:
            unavailable(axis, "No recorded training times")
            continue
        labels = []
        for index, row in enumerate(rows):
            label = model_label(row.model, row.k).replace("HistGradientBoosting", "HistGB")
            labels.append(f"{label} · {row.device}")
            axis.errorbar(row.train_seconds_mean, index, xerr=spread(row.train_seconds_std), fmt="o",
                          color=color(row.model, row.k), capsize=3)
        axis.set_yticks(range(len(labels)), labels)
        axis.invert_yaxis()
        axis.set_xlabel("Seconds")
        axis.grid(axis="x", alpha=.24)
    return figure


def parameter_efficiency(frame, coverage):
    figure, axes = panels("Parameter cost and predictive performance", coverage,
                         "Models with a recorded trainable parameter count · log scale")
    for axis, dataset in zip(axes, DATASETS):
        metric = primary_metric(dataset)
        key = f"test_{metric}"
        values = aggregate(frame[frame["dataset"] == dataset], GROUP_KEYS, ("n_parameters", key))
        rows = ordered(values[values["n_parameters_mean"] > 0])
        if not rows:
            unavailable(axis, "No recorded neural parameter counts")
            continue
        for row in rows:
            axis.errorbar(row.n_parameters_mean, getattr(row, f"{key}_mean"),
                          yerr=spread(getattr(row, f"{key}_std")), color=color(row.model, row.k),
                          fmt="o", markersize=6, capsize=3, label=model_label(row.model, row.k))
        axis.set_xscale("log")
        axis.set_xlabel("Trainable parameters")
        axis.set_ylabel(METRIC_LABELS[metric] + (" ↓" if metric == "rmse" else " ↑"))
        axis.grid(alpha=.24)
        axis.legend(frameon=False, fontsize=8)
    return figure


def error_correlation(runs, coverage):
    figure, axes = panels("TabM member error correlation", coverage,
                         "Largest available k and its lowest completed seed · test set")
    cmap = plt.colormaps["RdBu_r"].copy()
    cmap.set_bad("#eef1f2")
    heatmap = None
    for axis, dataset in zip(axes, DATASETS):
        candidates = [
            run for run in runs
            if run.record["dataset"] == dataset and run.record["model"] == "tabm"
            and run.record["k"] > 1 and (run.folder / "predictions.npz").is_file()
        ]
        if not candidates:
            unavailable(axis, "No test member predictions")
            continue
        chosen = min(candidates, key=lambda run: (-run.record["k"], run.record["seed"]))
        matrix, _, _ = member_error_matrix(chosen)
        heatmap = axis.imshow(np.ma.masked_invalid(matrix), cmap=cmap, vmin=-1, vmax=1)
        k, seed = chosen.record["k"], chosen.record["seed"]
        target = "residuals" if DATASETS[dataset][1] == "regression" else "error indicators"
        axis.set_title(f"{DATASETS[dataset][0]}\nk={k}, seed={seed} · {target}", fontsize=10)
        ticks = np.unique(np.linspace(0, k - 1, min(k, 5), dtype=int))
        axis.set_xticks(ticks, ticks + 1)
        axis.set_yticks(ticks, ticks + 1)
        axis.set_xlabel("Member")
        axis.set_ylabel("Member")
    if heatmap is not None:
        figure.colorbar(heatmap, ax=axes, fraction=.025, pad=.025, label="Pearson correlation")
    return figure


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_analysis_args(parser, "figures")
    args = parser.parse_args()
    try:
        runs, coverage = load_runs(args.results_dir, args.seeds, args.allow_partial)
        frame = run_frame(runs)
        main_runs = frame[~frame["is_extra"]]
        plots = [
            ("01_model_performance.png", performance, main_runs),
            ("02_tabm_k_ablation.png", ensemble_size, main_runs),
            ("03_training_loss.png", learning_curves, runs),
            ("04_training_time.png", training_time, frame),
            ("05_parameter_efficiency.png", parameter_efficiency, frame),
            ("06_member_error_correlation.png", error_correlation, runs),
        ]
        dest = output_directory(args.results_dir, args.figures_dir, "figures")
        dest.mkdir(parents=True, exist_ok=True)
        for name, draw, data in plots:
            figure = draw(data, coverage)
            figure.savefig(dest / name, dpi=180)
            plt.close(figure)
    except (OSError, TypeError, ValueError, KeyError) as exc:
        print(f"Plot generation failed: {exc}", file=sys.stderr)
        return 1
    print(f"Generated {len(plots)} figures from completed runs in {dest}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
