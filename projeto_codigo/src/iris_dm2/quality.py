"""What the pipeline needs from a photograph, and the curation of a raw-image manifest.

A photograph is usable when the pupil and the iris can be located with enough evidence and the
iris ring is really visible: inside the frame, not washed out by glare, not covered by the
reflection of the light source. The rules are fixed in advance, read the photograph only
(never the label) and every exclusion is recorded with its reasons.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from iris_dm2.data import DatasetValidationError, sha256_file
from iris_dm2.preprocessing import (
    MIN_IRIS_IN_FRAME,
    manifest_image_path,
    read_raw_manifest,
    segmentation_record,
    validate_segmentation,
)
from iris_dm2.segmentation import (
    DEFAULT_IRIS_RADIUS_RANGE,
    MIN_SEGMENTATION_QUALITY,
    WASHED_OUT_LEVEL,
    locate_iris,
)

# Share of the iris ring that may be washed out by glare or covered by reflections.
MAX_WASHED_OUT_FRACTION = 0.20
MAX_REFLECTION_FRACTION = 0.25
# Share of the directions in which each boundary must show an edge.
MIN_PUPIL_EDGE_COVERAGE = 0.60
MIN_LIMBUS_EDGE_COVERAGE = 0.50

REASONS = {
    "unreadable_image": "the image file cannot be read",
    "duplicate_image": "the image file is identical to that of another sample",
    "not_located": "no pupil with an iris of the expected size around it was found",
    "weak_edges": "the pupil or the iris boundary has too little contrast",
    "iris_cut_by_frame": "too little of the iris is inside the photograph",
    "implausible_geometry": "the two boundaries do not form an iris ring",
    "glare_over_iris": "too much of the iris ring is washed out by glare",
    "reflection_over_iris": "too much of the iris ring is covered by reflections",
    "pupil_edge_hidden": "the pupil edge shows in too few directions",
    "limbus_edge_hidden": "the iris boundary shows in too few lateral directions",
}


def requirement_thresholds() -> dict[str, float]:
    return {
        "min_segmentation_quality": MIN_SEGMENTATION_QUALITY,
        "min_iris_fraction_in_frame": MIN_IRIS_IN_FRAME,
        "max_washed_out_fraction": MAX_WASHED_OUT_FRACTION,
        "washed_out_level": float(WASHED_OUT_LEVEL),
        "max_reflection_fraction": MAX_REFLECTION_FRACTION,
        "min_pupil_edge_coverage": MIN_PUPIL_EDGE_COVERAGE,
        "min_limbus_edge_coverage": MIN_LIMBUS_EDGE_COVERAGE,
    }


def _validation_reason(message: str) -> str:
    if "quality" in message:
        return "weak_edges"
    if "inside the image" in message or "image bounds" in message:
        return "iris_cut_by_frame"
    return "implausible_geometry"


def assess_photograph(
    image_rgb: np.ndarray,
    iris_radius_range: tuple[float, float] = DEFAULT_IRIS_RADIUS_RANGE,
) -> tuple[list[str], dict[str, float]]:
    """Requirements a photograph does not meet (empty when usable) and its measurements."""
    try:
        segmentation = locate_iris(image_rgb, iris_radius_range)
    except DatasetValidationError:
        return ["not_located"], {}
    unmet: list[str] = []
    try:
        validate_segmentation(segmentation, image_rgb.shape[:2])
    except DatasetValidationError as error:
        unmet.append(_validation_reason(str(error)))
    diagnostics = segmentation.diagnostics
    if diagnostics["washed_out_fraction"] > MAX_WASHED_OUT_FRACTION:
        unmet.append("glare_over_iris")
    if diagnostics["reflection_fraction"] > MAX_REFLECTION_FRACTION:
        unmet.append("reflection_over_iris")
    if diagnostics["pupil_edge_coverage"] < MIN_PUPIL_EDGE_COVERAGE:
        unmet.append("pupil_edge_hidden")
    if diagnostics["limbus_edge_coverage"] < MIN_LIMBUS_EDGE_COVERAGE:
        unmet.append("limbus_edge_hidden")
    return unmet, segmentation_record(segmentation)


def _assess_file(job: tuple[str, tuple[float, float]]) -> tuple[list[str], dict[str, float], str]:
    path, iris_radius_range = job
    image_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if image_bgr is None:
        return ["unreadable_image"], {}, ""
    unmet, measurements = assess_photograph(
        cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), iris_radius_range
    )
    return unmet, measurements, sha256_file(Path(path))


def curate_manifest(
    manifest_path: Path,
    output_dir: Path,
    iris_radius_range: tuple[float, float] = DEFAULT_IRIS_RADIUS_RANGE,
    workers: int = 1,
) -> dict[str, object]:
    """Assess every photograph of a manifest and write the curated manifest.

    Writes ``quality.csv`` (one row per photograph with its measurements and unmet
    requirements), ``curated_manifest.csv`` (the usable rows, ready for ``preprocess``) and
    ``curation_summary.json`` (counts only).
    """
    manifest, _ = read_raw_manifest(manifest_path)
    if "sample_id" not in manifest:
        manifest["sample_id"] = [f"sample-{index:04d}" for index in range(len(manifest))]
    paths = [str(manifest_image_path(manifest_path, value)) for value in manifest["image_path"]]
    jobs = [(path, tuple(iris_radius_range)) for path in paths]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            assessed = list(pool.map(_assess_file, jobs, chunksize=2))
    else:
        assessed = [_assess_file(job) for job in jobs]

    rows: list[dict[str, object]] = []
    first_sample_of_hash: dict[str, str] = {}
    for (_, row), path, (unmet, measurements, image_hash) in zip(
        manifest.iterrows(), paths, assessed, strict=True
    ):
        reasons = list(unmet)
        duplicate_of = first_sample_of_hash.get(image_hash, "") if image_hash else ""
        if duplicate_of:
            reasons = ["duplicate_image"]
        elif image_hash:
            first_sample_of_hash[image_hash] = str(row["sample_id"])
        rows.append(
            {
                "sample_id": row["sample_id"],
                "person_id": row["person_id"],
                "label": int(row["label"]),
                "eye": row["eye"],
                "image_path": path,
                "usable": not reasons,
                "reasons": ";".join(reasons),
                "duplicate_of": duplicate_of,
                **measurements,
            }
        )
    quality = pd.DataFrame(rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    quality.to_csv(output_dir / "quality.csv", index=False)
    curated = manifest.loc[quality["usable"].to_numpy()].copy()
    curated["image_path"] = quality.loc[quality["usable"], "image_path"].to_numpy()
    curated["diagnosis_verified"] = curated["diagnosis_verified"].map(
        {True: "true", False: "false"}
    )
    curated.to_csv(output_dir / "curated_manifest.csv", index=False)

    def by_label(mask: pd.Series) -> dict[str, int]:
        return {
            str(label): int((mask & (quality["label"] == label)).sum())
            for label in sorted(quality["label"].unique())
        }

    everything = pd.Series(True, index=quality.index)
    reason_lists = quality["reasons"].str.split(";")
    summary: dict[str, object] = {
        "manifest_sha256": sha256_file(manifest_path),
        "iris_radius_range": [float(value) for value in iris_radius_range],
        "thresholds": requirement_thresholds(),
        "photographs": int(len(quality)),
        "photographs_by_label": by_label(everything),
        "usable": int(quality["usable"].sum()),
        "usable_by_label": by_label(quality["usable"]),
        "people": int(quality["person_id"].nunique()),
        "people_with_usable_photograph": int(
            quality.loc[quality["usable"], "person_id"].nunique()
        ),
        "people_with_usable_photograph_by_label": {
            str(label): int(
                quality.loc[quality["usable"] & (quality["label"] == label), "person_id"].nunique()
            )
            for label in sorted(quality["label"].unique())
        },
        "unmet_requirements": {
            reason: {
                "description": description,
                "photographs": int(reason_lists.apply(lambda items, r=reason: r in items).sum()),
                "by_label": by_label(reason_lists.apply(lambda items, r=reason: r in items)),
            }
            for reason, description in REASONS.items()
        },
    }
    (output_dir / "curation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
