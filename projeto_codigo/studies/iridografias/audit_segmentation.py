"""Agreement between measured circles and reference circles, in aggregate.

``--measured`` is a per-photograph CSV (``segmentation.csv`` of ``preprocess``, ``quality.csv``
of ``curate`` or the output of ``measure_committed_segmenter.py``) and ``--reference`` holds the
circles of the photographs whose geometry was checked, with the same six columns.

A photograph agrees with the reference when the radius error and the centre error of both
circles are each within 10% of the reference iris radius. The photographs in which a circle is
off by more than 25% are counted too: errors of that size are the ones the blind reading of
``visual_review.py`` finds most often, so that count does not lean on what the reading cannot
see. Only counts are written.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TOLERANCE = 0.10
GROSS = 0.25
CIRCLE_COLUMNS = ["pupil_x", "pupil_y", "pupil_radius", "iris_x", "iris_y", "iris_radius"]
CRITERIA = ("limbus_radius", "limbus_centre", "pupil_radius", "pupil_centre")


def errors(measured: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    scale = reference["iris_radius"]
    return pd.DataFrame(
        {
            "limbus_radius": (measured["iris_radius"] - reference["iris_radius"]).abs() / scale,
            "limbus_centre": np.hypot(
                measured["iris_x"] - reference["iris_x"], measured["iris_y"] - reference["iris_y"]
            )
            / scale,
            "pupil_radius": (measured["pupil_radius"] - reference["pupil_radius"]).abs() / scale,
            "pupil_centre": np.hypot(
                measured["pupil_x"] - reference["pupil_x"],
                measured["pupil_y"] - reference["pupil_y"],
            )
            / scale,
        }
    )


def agreement(table: pd.DataFrame) -> dict[str, object]:
    if table.empty:
        return {"photographs": 0}
    within = table[list(CRITERIA)] <= TOLERANCE
    summary: dict[str, object] = {"photographs": int(len(table))}
    for criterion in CRITERIA:
        summary[f"{criterion}_within_10_percent"] = round(float(within[criterion].mean()), 4)
    summary["all_four_within_10_percent"] = round(float(within.all(axis=1).mean()), 4)
    summary["all_four_count"] = int(within.all(axis=1).sum())
    summary["pupil_within_10_percent_count"] = int(
        (within["pupil_radius"] & within["pupil_centre"]).sum()
    )
    beyond = table[list(CRITERIA)] > GROSS
    summary["pupil_beyond_25_percent_count"] = int(
        (beyond["pupil_radius"] | beyond["pupil_centre"]).sum()
    )
    summary["limbus_beyond_25_percent_count"] = int(
        (beyond["limbus_radius"] | beyond["limbus_centre"]).sum()
    )
    summary["any_beyond_25_percent_count"] = int(beyond.any(axis=1).sum())
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--measured", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--accepted-column", default="accepted")
    parser.add_argument("--label", default="", help="Name of the measured method in the output")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    measured = pd.read_csv(args.measured).set_index("sample_id")
    reference = pd.read_csv(args.reference).set_index("sample_id")[CIRCLE_COLUMNS]
    labels = pd.read_csv(args.manifest).set_index("sample_id")["label"]
    measured = measured.reindex(labels.index)
    accepted = measured[args.accepted_column].fillna(False).astype(bool)
    located = measured[CIRCLE_COLUMNS].notna().all(axis=1)
    has_reference = measured.index.isin(reference.index)

    comparable = measured.index[located & has_reference]
    table = errors(measured.loc[comparable, CIRCLE_COLUMNS], reference.loc[comparable])
    right = pd.Series(False, index=measured.index)
    right.loc[comparable] = (table[list(CRITERIA)] <= TOLERANCE).all(axis=1)

    def counts(mask: pd.Series) -> dict[str, int]:
        return {
            "all": int(mask.sum()),
            **{str(label): int((mask & (labels == label)).sum()) for label in sorted(set(labels))},
        }

    summary = {
        "method": args.label,
        "tolerance": TOLERANCE,
        "photographs": counts(pd.Series(True, index=measured.index)),
        "photographs_with_reference": counts(pd.Series(has_reference, index=measured.index)),
        "located": counts(located),
        "accepted": counts(accepted),
        "accepted_and_right": counts(accepted & right),
        "accepted_without_reference": counts(accepted & ~has_reference),
        "right_among_accepted": round(float((accepted & right).sum() / max(accepted.sum(), 1)), 4),
        "right_among_all": round(float(right.sum() / len(measured)), 4),
        "right": counts(right),
        "agreement_located_with_reference": agreement(table),
        "agreement_accepted_with_reference": agreement(table.loc[accepted.loc[comparable]]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
