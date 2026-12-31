"""Summarize observed TabM project runs without imputing missing results."""

import argparse
import json
import sys

import pandas as pd

from analysis_common import (
    CLASSIFICATION_METRICS, EFFICIENCY_METRICS, GROUP_KEYS, MEMBER_METRICS, REGRESSION_METRICS,
    add_analysis_args, aggregate, collect_failure_cases, load_member_records, load_runs,
    output_directory, primary_metric, run_frame,
)


def k_ablation(frame: pd.DataFrame, metrics: tuple[str, ...]) -> pd.DataFrame:
    tabm = frame[frame["model"] == "tabm"]
    summary = aggregate(tabm, GROUP_KEYS, metrics)
    summary["primary_metric"] = summary["dataset"].map(primary_metric)
    gains = []
    for (dataset, k), runs in tabm.groupby(["dataset", "k"], sort=True):
        metric = primary_metric(dataset)
        column = f"test_{metric}"
        reference = tabm[(tabm["dataset"] == dataset) & (tabm["k"] == 1)]
        paired = runs[["seed", column]].merge(
            reference[["seed", column]], on="seed", suffixes=("_current", "_k1"),
            validate="one_to_one",
        )
        diff = paired[f"{column}_current"] - paired[f"{column}_k1"]
        if metric == "rmse":
            diff = -diff
        gains.append(dict(
            dataset=dataset, k=k, paired_seeds=int(diff.count()),
            improvement_vs_k1_mean=diff.mean(), improvement_vs_k1_std=diff.std(ddof=1),
        ))
    gains_frame = pd.DataFrame(gains, columns=[
        "dataset", "k", "paired_seeds", "improvement_vs_k1_mean", "improvement_vs_k1_std",
    ])
    return summary.merge(gains_frame, on=["dataset", "k"], how="left", validate="one_to_one")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_analysis_args(parser, "tables")
    args = parser.parse_args()
    try:
        runs, coverage = load_runs(args.results_dir, args.seeds, args.allow_partial)
        frame = run_frame(runs)
        main_runs = frame[~frame["is_extra"]]
        metric_names = (*CLASSIFICATION_METRICS, *REGRESSION_METRICS)
        test_metrics = tuple(f"test_{name}" for name in metric_names)
        member_runs, missing = load_member_records(runs)
        coverage["missing_member_prediction_runs"] = missing
        error_cases, missing_errors = collect_failure_cases(runs)
        coverage["missing_error_prediction_runs"] = missing_errors

        tables = {
            "runs.csv": frame,
            "model_comparison.csv": aggregate(main_runs, GROUP_KEYS, test_metrics),
            "k_ablation.csv": k_ablation(main_runs, test_metrics),
            "efficiency.csv": aggregate(frame, [*GROUP_KEYS, "device"], EFFICIENCY_METRICS),
            "error_cases.csv": error_cases,
            "member_per_run.csv": member_runs,
            "member_analysis.csv": aggregate(
                member_runs, [*GROUP_KEYS, "disagreement_definition", "error_definition"],
                MEMBER_METRICS,
            ),
        }
        if frame["is_extra"].any():
            tables["extra_model_comparison.csv"] = aggregate(
                frame[frame["is_extra"]], GROUP_KEYS, test_metrics,
            )
        dest = output_directory(args.results_dir, args.tables_dir, "tables")
        dest.mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            table.to_csv(dest / name, index=False, float_format="%.8g")
        (dest / "coverage.json").write_text(
            json.dumps(coverage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
    except (OSError, TypeError, ValueError, KeyError) as exc:
        print(f"Summary failed: {exc}", file=sys.stderr)
        return 1
    print(f"Summarized {coverage['completed_main_runs']}/{coverage['expected_main_runs']} main runs "
          f"and {coverage['extra_runs']} extra runs in {dest}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
