from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import pandas as pd
from synthetic import CENTER, ring_light_photo

from iris_dm2.preprocessing import prepare_raw_manifest
from iris_dm2.quality import REASONS, assess_photograph, curate_manifest


def test_clean_photograph_meets_every_requirement() -> None:
    unmet, measurements = assess_photograph(ring_light_photo())

    assert unmet == []
    assert measurements["quality"] >= 0.30
    assert {"pupil_radius", "iris_radius", "washed_out_fraction"} <= set(measurements)


def test_glare_over_the_iris_is_a_reason_for_exclusion() -> None:
    unmet, _ = assess_photograph(ring_light_photo(glare_from_x=CENTER[0] + 80))

    assert "glare_over_iris" in unmet


def test_iris_cut_by_the_frame_is_a_reason_for_exclusion() -> None:
    unmet, measurements = assess_photograph(ring_light_photo(center=(320, 150)))

    assert unmet == ["iris_cut_by_frame"]
    assert measurements["iris_in_frame"] < 0.95


def test_curation_writes_usable_rows_reasons_and_counts(tmp_path: Path) -> None:
    cv2.imwrite(str(tmp_path / "control.png"), ring_light_photo()[..., ::-1])
    cv2.imwrite(
        str(tmp_path / "dm2.png"),
        ring_light_photo(iris_color=(140, 100, 60))[..., ::-1],
    )
    cv2.imwrite(
        str(tmp_path / "glare.png"),
        ring_light_photo(glare_from_x=CENTER[0] + 80)[..., ::-1],
    )
    shutil.copyfile(tmp_path / "control.png", tmp_path / "copy.png")
    pd.DataFrame(
        {
            "sample_id": ["control", "dm2", "glare", "copy"],
            "image_path": ["control.png", "dm2.png", "glare.png", "copy.png"],
            "person_id": ["p1", "p2", "p3", "p4"],
            "label": [0, 1, 1, 0],
            "eye": ["L", "L", "R", "L"],
            "diagnosis_source": ["clinical_record"] * 4,
            "diagnosis_verified": [True] * 4,
        }
    ).to_csv(tmp_path / "manifest.csv", index=False)

    summary = curate_manifest(tmp_path / "manifest.csv", tmp_path / "curation")

    quality = pd.read_csv(tmp_path / "curation" / "quality.csv").set_index("sample_id")
    curated = pd.read_csv(tmp_path / "curation" / "curated_manifest.csv")
    saved = json.loads((tmp_path / "curation" / "curation_summary.json").read_text())
    assert saved == summary
    assert summary["photographs"] == 4
    assert summary["usable"] == 2
    assert summary["usable_by_label"] == {"0": 1, "1": 1}
    assert summary["people_with_usable_photograph"] == 2
    assert set(summary["unmet_requirements"]) == set(REASONS)
    assert summary["unmet_requirements"]["glare_over_iris"]["photographs"] == 1
    assert summary["unmet_requirements"]["duplicate_image"]["by_label"] == {"0": 1, "1": 0}
    assert quality.loc["copy", "reasons"] == "duplicate_image"
    assert quality.loc["copy", "duplicate_of"] == "control"
    assert "glare_over_iris" in quality.loc["glare", "reasons"]
    assert curated["sample_id"].tolist() == ["control", "dm2"]

    dataset = prepare_raw_manifest(tmp_path / "curation" / "curated_manifest.csv", tmp_path / "out")

    assert dataset.sample_ids.tolist() == ["control", "dm2"]
