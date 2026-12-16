"""Controls for what a classifier can learn from this base without looking at the iris.

Three descriptors with no iris tissue in them are measured on each prepared photograph and
evaluated on the same people, folds and seeds as the main evaluation:

- ``exposure``: mean and spread of each colour channel over the whole photograph, and the
  shares of saturated and of dark pixels;
- ``background``: the same statistics outside the iris disc (sclera, lids, skin);
- ``pupil``: mean colour inside the pupil.

If these reach the accuracy of the iris descriptors, that accuracy cannot be credited to the
iris. Three further controls ask where the accuracy comes from:

- the look of the photograph: photographs are separated into bright and dark by Otsu's
  threshold on the whole-photograph brightness, without the label. The hit rate of the main
  evaluation is reported for each group and look, next to the rule "bright means DM2";
- bright photographs only: the evaluation repeated where both groups have the same look;
- women only: the evaluation repeated among women, because every participant of the DM2 group
  is a woman.

Only aggregate numbers are written.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
from skimage.filters import threshold_otsu
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score

from iris_dm2.data import IrisDataset
from iris_dm2.evaluation import (
    METRIC_COLUMNS,
    MODEL_NAMES,
    classification_metrics,
    evaluate_feature_tables,
)
from iris_dm2.features import FeatureTable

REDUCTION = 4
STATISTICS = ("red_mean", "green_mean", "blue_mean", "red_std", "green_std", "blue_std",
              "saturated_share", "dark_share")
CONTROL_SETS = ("exposure", "background", "pupil")


def region_statistics(pixels: np.ndarray) -> list[float]:
    values = pixels.reshape(-1, 3).astype(np.float32)
    return [
        *values.mean(axis=0),
        *values.std(axis=0),
        float((values.min(axis=1) >= 250).mean()),
        float((values.max(axis=1) <= 20).mean()),
    ]


def control_descriptors(dataset: IrisDataset, circles: pd.DataFrame) -> FeatureTable:
    rows = []
    for sample_id, path in zip(dataset.sample_ids, dataset.source_image_paths, strict=True):
        image = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)
        if image is None:
            raise FileNotFoundError(path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        circle = circles.loc[str(sample_id)] / REDUCTION
        grid_y, grid_x = np.mgrid[: image.shape[0], : image.shape[1]]
        outside = np.hypot(grid_x - circle["iris_x"], grid_y - circle["iris_y"]) > (
            1.05 * circle["iris_radius"]
        )
        pupil = np.hypot(grid_x - circle["pupil_x"], grid_y - circle["pupil_y"]) <= (
            0.7 * circle["pupil_radius"]
        )
        rows.append(
            [
                *region_statistics(image),
                *region_statistics(image[outside]),
                *image[pupil].reshape(-1, 3).mean(axis=0),
            ]
        )
    names = (
        [f"exposure_{name}" for name in STATISTICS]
        + [f"background_{name}" for name in STATISTICS]
        + ["pupil_red_mean", "pupil_green_mean", "pupil_blue_mean"]
    )
    groups = ["exposure"] * len(STATISTICS) + ["background"] * len(STATISTICS) + ["pupil"] * 3
    return FeatureTable(
        values=np.asarray(rows, dtype=np.float32),
        names=np.asarray(names),
        groups=np.asarray(groups),
        sample_ids=dataset.sample_ids.copy(),
    )


def evaluate(dataset, table: FeatureTable, feature_sets, settings) -> dict[str, object]:
    """Summary rows of one evaluation and the number of MLP fits that hit the iteration limit.

    With three to eight descriptors the MLP of the package often stops at its 600 iterations
    before converging. scikit-learn warns once per fit; the fits are counted instead of printed.
    """
    models, seeds, folds = settings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        result = evaluate_feature_tables(
            dataset, {"original": table}, models, tuple(feature_sets), seeds, folds
        )
    records = []
    for row in result.summary.to_dict("records"):
        record = {"feature_set": row["feature_set"], "model": row["model"],
                  "evaluations": int(row["evaluations"])}
        for metric in METRIC_COLUMNS:
            record[f"{metric}_mean"] = round(float(row[f"{metric}_mean"]), 4)
            record[f"{metric}_std"] = round(float(row[f"{metric}_std"]), 4)
        records.append(record)
    return {
        "results": records,
        "mlp_fits_at_iteration_limit": sum(
            issubclass(item.category, ConvergenceWarning) for item in caught
        ),
    }


def subset(dataset, table: FeatureTable, keep: np.ndarray):
    people = SimpleNamespace(
        labels=dataset.labels[keep],
        person_ids=dataset.person_ids[keep],
        sample_ids=dataset.sample_ids[keep],
    )
    rows = FeatureTable(
        values=table.values[keep],
        names=table.names,
        groups=table.groups,
        sample_ids=table.sample_ids[keep],
        variant=table.variant,
    )
    return people, rows


def counts(labels: np.ndarray, person_ids: np.ndarray) -> dict[str, dict[str, int]]:
    return {
        "photographs_by_label": {str(k): int((labels == k).sum()) for k in (0, 1)},
        "people_by_label": {
            str(k): int(len(np.unique(person_ids[labels == k]))) for k in (0, 1)
        },
    }


def restricted(dataset, iris: FeatureTable, controls: FeatureTable, keep: np.ndarray,
               feature_sets, settings) -> dict[str, object]:
    """The evaluation of the iris descriptors and of the controls on part of the photographs."""
    people, iris_rows = subset(dataset, iris, keep)
    _, control_rows = subset(dataset, controls, keep)
    summary: dict[str, object] = counts(people.labels, people.person_ids)
    share = float(people.labels.mean())
    summary["majority_class_accuracy"] = round(max(share, 1.0 - share), 4)
    if min(summary["people_by_label"].values()) < settings[2]:
        summary["skipped"] = "fewer people than folds in one of the groups"
        return summary
    summary["iris_descriptors"] = evaluate(people, iris_rows, feature_sets, settings)
    summary["controls"] = evaluate(people, control_rows, CONTROL_SETS, settings)
    return summary


def measure_by_label(values: np.ndarray, labels: np.ndarray, bins: int = 16) -> dict[str, object]:
    edges = np.linspace(float(values.min()), float(values.max()), bins + 1)
    return {
        "mean_by_label": {str(k): round(float(values[labels == k].mean()), 2) for k in (0, 1)},
        "sd_by_label": {str(k): round(float(values[labels == k].std()), 2) for k in (0, 1)},
        "auc_dm2_versus_control": round(float(roc_auc_score(labels, values)), 4),
        "histogram": {
            "edges": [round(float(edge), 2) for edge in edges],
            **{str(k): np.histogram(values[labels == k], bins=edges)[0].tolist() for k in (0, 1)},
        },
    }


def look_of_photograph(labels: np.ndarray, bright: np.ndarray, threshold: float,
                       sample_ids: np.ndarray, predictions: pd.DataFrame | None):
    """Does a classifier follow the look of the photograph instead of the diagnosis?"""
    rule = classification_metrics(labels, bright.astype(int))
    summary: dict[str, object] = {
        "definition": "whole-photograph brightness above Otsu's threshold (label not used)",
        "threshold": round(threshold, 2),
        "photographs": {
            name: {str(k): int(((labels == k) & (bright == flag)).sum()) for k in (0, 1)}
            for name, flag in (("bright", True), ("dark", False))
        },
        "rule_bright_means_dm2": {key: round(float(rule[key]), 4) for key in METRIC_COLUMNS},
    }
    if predictions is None:
        return summary
    look = pd.Series(np.where(bright, "bright", "dark"), index=[str(s) for s in sample_ids])
    chosen = predictions[predictions["variant"] == "original"].copy()
    chosen["look"] = chosen["sample_id"].astype(str).map(look)
    chosen["hit"] = (chosen["label"] == chosen["prediction"]).astype(float)
    cells = chosen.groupby(["feature_set", "model", "label", "look"])["hit"].mean().unstack(
        ["label", "look"]
    )
    cells = cells.reindex(columns=pd.MultiIndex.from_product([(0, 1), ("bright", "dark")]))
    names = {
        (0, "bright"): "specificity_bright_controls",
        (0, "dark"): "specificity_dark_controls",
        (1, "bright"): "sensitivity_bright_dm2",
        (1, "dark"): "sensitivity_dark_dm2",
    }
    summary["hit_rate_by_look"] = [
        {
            "feature_set": feature_set,
            "model": model,
            **{name: None if pd.isna(row[cell]) else round(float(row[cell]), 4)
               for cell, name in names.items()},
        }
        for (feature_set, model), row in cells.iterrows()
    ]
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--segmentation", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--sex", type=Path, help="CSV with sample_id and sex (F or M)")
    parser.add_argument("--predictions", type=Path, help="predictions.csv of the main evaluation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--feature-sets", nargs="+",
                        default=["classic", "vascular", "morphology", "geometry", "all"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2025])
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    dataset = IrisDataset.load(args.dataset)
    circles = pd.read_csv(args.segmentation).set_index("sample_id")[
        ["pupil_x", "pupil_y", "pupil_radius", "iris_x", "iris_y", "iris_radius"]
    ]
    controls = control_descriptors(dataset, circles)
    iris = FeatureTable.load(args.features / "features_original.npz")
    settings = (tuple(args.models), tuple(args.seeds), args.folds)
    labels = dataset.labels

    brightness = controls.values[:, :3].mean(axis=1)
    pupil_tint = controls.values[:, -1] - controls.values[:, -3]
    threshold = float(threshold_otsu(brightness))
    bright = brightness > threshold
    predictions = pd.read_csv(args.predictions) if args.predictions else None

    summary: dict[str, object] = {
        **counts(labels, dataset.person_ids),
        "whole_photograph_brightness": measure_by_label(brightness, labels),
        "pupil_blue_minus_red": measure_by_label(pupil_tint, labels),
        "controls": evaluate(dataset, controls, CONTROL_SETS, settings),
        "look_of_photograph": look_of_photograph(
            labels, bright, threshold, dataset.sample_ids, predictions
        ),
        "bright_only": restricted(dataset, iris, controls, bright, args.feature_sets, settings),
    }
    if args.sex:
        sex = pd.read_csv(args.sex).set_index("sample_id")["sex"].reindex(
            [str(value) for value in dataset.sample_ids]
        )
        summary["sex_by_label"] = {
            str(k): {s: int(((sex == s).to_numpy() & (labels == k)).sum()) for s in ("F", "M")}
            for k in (0, 1)
        }
        summary["women_only"] = restricted(
            dataset, iris, controls, (sex == "F").to_numpy(), args.feature_sets, settings
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
