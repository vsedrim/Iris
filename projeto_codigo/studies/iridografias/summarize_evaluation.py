"""Turn the local output of ``evaluate`` into the aggregate files kept in the repository.

Writes ``<name>_summary.csv`` (mean and standard deviation over folds and seeds for every
model, feature set and photometric variant) and ``<name>_overview.json`` (counts, accuracy with
a 95% interval obtained by resampling people, and the change under each photometric variant).
Per-sample predictions stay where ``evaluate`` wrote them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ("accuracy", "sensitivity", "specificity", "precision", "f1")
BOOTSTRAP_REPLICATES = 2000


def person_interval(predictions: pd.DataFrame, rng: np.random.Generator) -> list[float]:
    """95% interval of the pooled accuracy when people are resampled with replacement."""
    hit = (predictions["label"] == predictions["prediction"]).astype(float)
    per_person = pd.DataFrame({"person": predictions["person_id"], "hit": hit}).groupby("person")
    correct = per_person["hit"].sum().to_numpy()
    total = per_person["hit"].count().to_numpy()
    draw = rng.integers(0, len(correct), size=(BOOTSTRAP_REPLICATES, len(correct)))
    accuracy = correct[draw].sum(axis=1) / total[draw].sum(axis=1)
    return [round(float(value), 4) for value in np.percentile(accuracy, [2.5, 97.5])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    summary = pd.read_csv(args.results / "summary.csv")
    predictions = pd.read_csv(args.results / "predictions.csv")
    config = json.loads((args.results / "run_config.json").read_text(encoding="utf-8"))
    samples = predictions.drop_duplicates("sample_id")
    rng = np.random.default_rng(20261216)

    columns = ["model", "feature_set", "variant", "evaluations"]
    columns += [f"{metric}_{kind}" for metric in METRICS for kind in ("mean", "std")]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary[columns].round(4).to_csv(args.output_dir / f"{args.name}_summary.csv", index=False)

    original = summary[summary["variant"] == "original"]
    rows = []
    for record in original.to_dict("records"):
        chosen = predictions[
            (predictions["variant"] == "original")
            & (predictions["model"] == record["model"])
            & (predictions["feature_set"] == record["feature_set"])
        ]
        row = {"feature_set": record["feature_set"], "model": record["model"]}
        for metric in METRICS:
            row[f"{metric}_mean"] = round(float(record[f"{metric}_mean"]), 4)
            row[f"{metric}_std"] = round(float(record[f"{metric}_std"]), 4)
        row["accuracy_interval_95_by_person"] = person_interval(chosen, rng)
        rows.append(row)

    by_feature_set = {}
    for feature_set, group in original.groupby("feature_set"):
        best = group.loc[group["accuracy_mean"].idxmax()]
        by_feature_set[feature_set] = {
            "mean_over_models": round(float(group["accuracy_mean"].mean()), 4),
            "lowest_model": round(float(group["accuracy_mean"].min()), 4),
            "highest_model": round(float(group["accuracy_mean"].max()), 4),
            "highest_model_name": str(best["model"]),
        }

    baseline = original.set_index(["model", "feature_set"])["accuracy_mean"]
    variants = summary[summary["variant"] != "original"].copy()
    variants["change"] = [
        row["accuracy_mean"] - baseline[(row["model"], row["feature_set"])]
        for row in variants.to_dict("records")
    ]
    photometric = {
        variant: {
            "mean_change": round(float(group["change"].mean()), 4),
            "largest_drop": round(float(group["change"].min()), 4),
            "largest_gain": round(float(group["change"].max()), 4),
        }
        for variant, group in variants.groupby("variant")
    }

    positives = float(samples["label"].mean())
    overview = {
        "name": args.name,
        "photographs": int(len(samples)),
        "photographs_by_label": {str(k): int((samples["label"] == k).sum()) for k in (0, 1)},
        "people_by_label": {
            str(k): int(samples.loc[samples["label"] == k, "person_id"].nunique()) for k in (0, 1)
        },
        "seeds": config["seeds"],
        "folds": config["n_splits"],
        "majority_class_accuracy": round(max(positives, 1.0 - positives), 4),
        "clinical_label_status": config["dataset_metadata"]["clinical_label_status"],
        "original": rows,
        "accuracy_by_feature_set": by_feature_set,
        "accuracy_change_under_photometric_variants": photometric,
    }
    (args.output_dir / f"{args.name}_overview.json").write_text(
        json.dumps(overview, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: overview[key] for key in overview if key != "original"}, indent=2))


if __name__ == "__main__":
    main()
