from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from iris_dm2.data import (
    PROVIDED_IDENTITY_STATUS,
    UNVERIFIED_CLINICAL_LABEL_STATUS,
    VERIFIED_CLINICAL_LABEL_STATUS,
    DatasetValidationError,
    IrisDataset,
    sha256_file,
)
from iris_dm2.segmentation import (
    DEFAULT_IRIS_RADIUS_RANGE,
    MIN_SEGMENTATION_QUALITY,
    Circle,
    SegmentationResult,
    locate_iris,
)

MIN_ANNULUS_WIDTH_PIXELS = 3.0
# Share of the area inside the iris boundary that must be in the photograph. Close-up cameras
# often cut the top or the bottom of the iris, where the lids cover it anyway.
MIN_IRIS_IN_FRAME = 0.95
CLINICAL_GEOMETRY_COLUMNS = ("pupil_diameter_mm", "iris_thickness_mm")

GEOMETRY_FEATURE_NAMES = np.asarray(
    [
        "pupil_diameter_px",
        "iris_diameter_px",
        "pupil_iris_diameter_ratio",
        "pupil_iris_area_ratio",
        "center_offset_normalized",
        "pupil_circularity",
        "iris_circularity",
        "pupil_radial_std",
        "pupil_radial_max_abs",
        "pupil_border_high_frequency_energy",
        "pupil_border_lobe_count",
        "iris_radial_std",
        "iris_radial_max_abs",
        "iris_border_high_frequency_energy",
        "iris_border_lobe_count",
        "iris_annulus_width_mean_px",
        "iris_annulus_width_std_px",
        "iris_annulus_width_mean_normalized",
        "segmentation_quality",
    ]
)


def _contour_circularity(contour: np.ndarray) -> float:
    area = cv2.contourArea(contour.astype(np.float32))
    perimeter = cv2.arcLength(contour.astype(np.float32), True)
    if area <= 0 or perimeter <= 0:
        return 0.0
    return float(np.clip(4 * np.pi * area / (perimeter * perimeter), 0.0, 1.0))


def segment_iris(
    image_rgb: np.ndarray,
    iris_radius_range: tuple[float, float] = DEFAULT_IRIS_RADIUS_RANGE,
) -> SegmentationResult:
    """Locate the pupil and the limbus and apply the quality controls."""
    segmentation = locate_iris(image_rgb, iris_radius_range)
    validate_segmentation(segmentation, image_rgb.shape[:2])
    return segmentation


def rubber_sheet_normalize(
    image_rgb: np.ndarray,
    segmentation: SegmentationResult,
    output_shape: tuple[int, int] = (201, 720),
) -> np.ndarray:
    validate_segmentation(segmentation, image_rgb.shape[:2])
    height, width = image_rgb.shape[:2]
    radial_count, angular_count = output_shape
    angles = np.linspace(0, 2 * np.pi, angular_count, endpoint=False, dtype=np.float32)
    radial = np.linspace(0, 1, radial_count, dtype=np.float32)[:, None]
    pupil_radii = _contour_radius_profile(
        segmentation.pupil_contour, segmentation.pupil, angles
    )
    iris_radii = _contour_radius_profile(
        segmentation.iris_contour, segmentation.iris, angles
    )
    pupil_x = segmentation.pupil.x + pupil_radii * np.cos(angles)
    pupil_y = segmentation.pupil.y + pupil_radii * np.sin(angles)
    # Where the photograph cuts the iris, the strip ends at the border of the photograph.
    iris_x = np.clip(segmentation.iris.x + iris_radii * np.cos(angles), 0, width - 1)
    iris_y = np.clip(segmentation.iris.y + iris_radii * np.sin(angles), 0, height - 1)
    map_x = (1.0 - radial) * pupil_x + radial * iris_x
    map_y = (1.0 - radial) * pupil_y + radial * iris_y
    return cv2.remap(
        image_rgb,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def iris_fraction_in_frame(contour: np.ndarray, image_shape: tuple[int, int]) -> float:
    """Share of the area enclosed by a contour that lies inside the photograph."""
    height, width = image_shape
    points = contour.reshape(-1, 2).astype(np.float32)
    area = cv2.contourArea(points)
    if area <= 0:
        return 0.0
    clipped = np.column_stack(
        [np.clip(points[:, 0], 0, width - 1), np.clip(points[:, 1], 0, height - 1)]
    )
    return float(np.clip(cv2.contourArea(clipped) / area, 0.0, 1.0))


def validate_segmentation(
    segmentation: SegmentationResult, image_shape: tuple[int, int]
) -> None:
    if segmentation.quality < MIN_SEGMENTATION_QUALITY:
        raise DatasetValidationError(
            f"segmentation quality {segmentation.quality:.3f} is below "
            f"{MIN_SEGMENTATION_QUALITY:.3f}"
        )
    if segmentation.pupil.radius <= 0 or segmentation.iris.radius <= segmentation.pupil.radius:
        raise DatasetValidationError("segmentation radii do not define an iris annulus")

    iris_contour = segmentation.iris_contour.astype(np.float32)
    pupil_points = segmentation.pupil_contour.reshape(-1, 2)
    outside_count = sum(
        cv2.pointPolygonTest(iris_contour, tuple(map(float, point)), False) < 0
        for point in pupil_points
    )
    if outside_count:
        raise DatasetValidationError(
            f"pupil contour crosses iris boundary at {outside_count} points"
        )

    angles = np.linspace(0, 2 * np.pi, 720, endpoint=False, dtype=np.float32)
    pupil_radii = _contour_radius_profile(
        segmentation.pupil_contour, segmentation.pupil, angles
    )
    iris_radii = _contour_radius_profile(
        segmentation.iris_contour, segmentation.iris, angles
    )
    pupil_points_angular = np.column_stack(
        [
            segmentation.pupil.x + pupil_radii * np.cos(angles),
            segmentation.pupil.y + pupil_radii * np.sin(angles),
        ]
    )
    iris_points_angular = np.column_stack(
        [
            segmentation.iris.x + iris_radii * np.cos(angles),
            segmentation.iris.y + iris_radii * np.sin(angles),
        ]
    )
    annulus_width = np.linalg.norm(iris_points_angular - pupil_points_angular, axis=1)
    minimum_width = max(MIN_ANNULUS_WIDTH_PIXELS, segmentation.pupil.radius * 0.10)
    if float(np.min(annulus_width)) < minimum_width:
        raise DatasetValidationError(
            f"iris annulus is thinner than {minimum_width:.2f} pixels"
        )

    height, width = image_shape
    if (
        np.any(pupil_points_angular[:, 0] < 0)
        or np.any(pupil_points_angular[:, 0] > width - 1)
        or np.any(pupil_points_angular[:, 1] < 0)
        or np.any(pupil_points_angular[:, 1] > height - 1)
    ):
        raise DatasetValidationError("pupil contour leaves the image bounds")
    in_frame = iris_fraction_in_frame(iris_points_angular, image_shape)
    if in_frame < MIN_IRIS_IN_FRAME:
        raise DatasetValidationError(
            f"only {in_frame:.0%} of the iris is inside the image bounds "
            f"(minimum {MIN_IRIS_IN_FRAME:.0%})"
        )


def _contour_radius_profile(
    contour: np.ndarray, circle: Circle, target_angles: np.ndarray
) -> np.ndarray:
    contour_points = contour.reshape(-1, 2).astype(np.float64)
    centered = contour_points - np.asarray([circle.x, circle.y])
    contour_angles = np.mod(np.arctan2(centered[:, 1], centered[:, 0]), 2 * np.pi)
    contour_radii = np.linalg.norm(centered, axis=1)
    order = np.argsort(contour_angles)
    sorted_angles = contour_angles[order]
    sorted_radii = contour_radii[order]
    unique_angles, unique_indices = np.unique(sorted_angles, return_index=True)
    unique_radii = sorted_radii[unique_indices]
    periodic_angles = np.concatenate(
        [unique_angles[-1:] - 2 * np.pi, unique_angles, unique_angles[:1] + 2 * np.pi]
    )
    periodic_radii = np.concatenate(
        [unique_radii[-1:], unique_radii, unique_radii[:1]]
    )
    return np.interp(target_angles, periodic_angles, periodic_radii).astype(np.float32)


def _radial_deviation_features(contour: np.ndarray, circle: Circle) -> tuple[float, ...]:
    angles = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    distances = _contour_radius_profile(contour, circle, angles)
    radial_deviation = (distances - circle.radius) / circle.radius
    centered = radial_deviation - radial_deviation.mean()
    spectrum = np.abs(np.fft.rfft(centered)) ** 2
    high_frequency_energy = float(spectrum[3:].sum() / (spectrum.sum() + 1e-12))
    peaks, _ = find_peaks(np.abs(centered), prominence=max(float(np.std(centered)), 1e-4))
    return (
        float(np.std(radial_deviation)),
        float(np.max(np.abs(radial_deviation))),
        high_frequency_energy,
        float(len(peaks)),
    )


def geometric_features(segmentation: SegmentationResult) -> np.ndarray:
    pupil_deviation = _radial_deviation_features(
        segmentation.pupil_contour, segmentation.pupil
    )
    iris_deviation = _radial_deviation_features(
        segmentation.iris_contour, segmentation.iris
    )
    center_offset = np.hypot(
        segmentation.pupil.x - segmentation.iris.x,
        segmentation.pupil.y - segmentation.iris.y,
    )
    diameter_ratio = segmentation.pupil.radius / segmentation.iris.radius
    pupil_area = cv2.contourArea(segmentation.pupil_contour.astype(np.float32))
    iris_area = cv2.contourArea(segmentation.iris_contour.astype(np.float32))
    if pupil_area <= 0 or iris_area <= pupil_area:
        raise DatasetValidationError("segmentation contours do not define valid annular areas")
    area_ratio = pupil_area / iris_area
    angles = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    pupil_radii = _contour_radius_profile(
        segmentation.pupil_contour, segmentation.pupil, angles
    )
    iris_radii = _contour_radius_profile(
        segmentation.iris_contour, segmentation.iris, angles
    )
    pupil_points = np.column_stack(
        [
            segmentation.pupil.x + pupil_radii * np.cos(angles),
            segmentation.pupil.y + pupil_radii * np.sin(angles),
        ]
    )
    iris_points = np.column_stack(
        [
            segmentation.iris.x + iris_radii * np.cos(angles),
            segmentation.iris.y + iris_radii * np.sin(angles),
        ]
    )
    annulus_width = np.linalg.norm(iris_points - pupil_points, axis=1)
    return np.asarray(
        [
            2 * segmentation.pupil.radius,
            2 * segmentation.iris.radius,
            diameter_ratio,
            area_ratio,
            center_offset / segmentation.iris.radius,
            _contour_circularity(segmentation.pupil_contour),
            _contour_circularity(segmentation.iris_contour),
            *pupil_deviation,
            *iris_deviation,
            float(annulus_width.mean()),
            float(annulus_width.std()),
            float(annulus_width.mean() / segmentation.iris.radius),
            segmentation.quality,
        ],
        dtype=np.float32,
    )


def segmentation_record(segmentation: SegmentationResult) -> dict[str, float]:
    """Circles, quality and diagnostics of one photograph, as a flat row."""
    return {
        "pupil_x": segmentation.pupil.x,
        "pupil_y": segmentation.pupil.y,
        "pupil_radius": segmentation.pupil.radius,
        "iris_x": segmentation.iris.x,
        "iris_y": segmentation.iris.y,
        "iris_radius": segmentation.iris.radius,
        "quality": segmentation.quality,
        **segmentation.diagnostics,
    }


def read_raw_manifest(manifest_path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Read and validate a raw-image manifest; returns it with its clinical geometry columns."""
    manifest = pd.read_csv(manifest_path)
    required_columns = {
        "image_path",
        "person_id",
        "label",
        "eye",
        "diagnosis_source",
        "diagnosis_verified",
    }
    missing = required_columns - set(manifest.columns)
    if missing:
        raise DatasetValidationError(f"raw manifest is missing columns: {sorted(missing)}")
    if manifest.empty:
        raise DatasetValidationError("raw manifest cannot be empty")
    if manifest[list(required_columns)].isna().any().any():
        raise DatasetValidationError("raw manifest required fields cannot be null")

    for column in ("image_path", "person_id", "eye", "diagnosis_source"):
        manifest[column] = manifest[column].astype(str).str.strip()
        if manifest[column].str.lower().isin({"", "nan", "none", "null", "<na>"}).any():
            raise DatasetValidationError(f"raw manifest column {column!r} has missing values")
    manifest["label"] = pd.to_numeric(manifest["label"], errors="raise")
    if not manifest["label"].isin([0, 1]).all():
        raise DatasetValidationError("raw manifest labels must be 0 (control) or 1 (DM2)")
    manifest["label"] = manifest["label"].astype(np.uint8)
    inconsistent_people = manifest.groupby("person_id")["label"].nunique()
    if (inconsistent_people > 1).any():
        people = inconsistent_people[inconsistent_people > 1].index.tolist()
        raise DatasetValidationError(f"people have conflicting labels: {people}")
    manifest["eye"] = manifest["eye"].str.upper()
    if not manifest["eye"].isin(["L", "R"]).all():
        raise DatasetValidationError("raw manifest eye values must be L or R")
    verification_values = manifest["diagnosis_verified"].astype(str).str.strip().str.lower()
    if not verification_values.isin(["true", "false"]).all():
        raise DatasetValidationError(
            "raw manifest diagnosis_verified values must be true or false"
        )
    manifest["diagnosis_verified"] = verification_values == "true"
    clinical_geometry_columns = [
        column for column in CLINICAL_GEOMETRY_COLUMNS if column in manifest.columns
    ]
    if clinical_geometry_columns:
        if "ocular_measurement_source" not in manifest.columns:
            raise DatasetValidationError(
                "clinical ocular measurements require ocular_measurement_source"
            )
        manifest["ocular_measurement_source"] = (
            manifest["ocular_measurement_source"].astype(str).str.strip()
        )
        if manifest["ocular_measurement_source"].str.lower().isin(
            {"", "nan", "none", "null", "<na>"}
        ).any():
            raise DatasetValidationError("ocular_measurement_source cannot contain missing values")
        for column in clinical_geometry_columns:
            manifest[column] = pd.to_numeric(manifest[column], errors="raise")
            if not np.all(np.isfinite(manifest[column])) or (manifest[column] <= 0).any():
                raise DatasetValidationError(f"{column} must contain positive measurements")
    if "sample_id" in manifest:
        if manifest["sample_id"].isna().any():
            raise DatasetValidationError("raw manifest sample_id cannot be null")
        manifest["sample_id"] = manifest["sample_id"].astype(str).str.strip()
        if not manifest["sample_id"].is_unique:
            raise DatasetValidationError("raw manifest sample_id values must be unique")
    return manifest, clinical_geometry_columns


def manifest_image_path(manifest_path: Path, value: str) -> Path:
    image_path = Path(str(value))
    return image_path if image_path.is_absolute() else manifest_path.parent / image_path


def prepare_raw_manifest(
    manifest_path: Path,
    output_dir: Path,
    iris_radius_range: tuple[float, float] = DEFAULT_IRIS_RADIUS_RANGE,
) -> IrisDataset:
    manifest, clinical_geometry_columns = read_raw_manifest(manifest_path)

    images: list[np.ndarray] = []
    labels: list[int] = []
    sample_ids: list[str] = []
    person_ids: list[str] = []
    eyes: list[str] = []
    geometry: list[np.ndarray] = []
    diagnosis_sources: list[str] = []
    diagnosis_verified: list[bool] = []
    source_image_paths: list[str] = []
    source_image_hashes: list[str] = []
    ocular_measurement_sources: list[str] = []
    exclusions: list[dict[str, str]] = []
    records: list[dict[str, object]] = []
    first_sample_of_hash: dict[str, str] = {}
    duplicate_count = 0

    for row_index, row in manifest.iterrows():
        image_path = manifest_image_path(manifest_path, row["image_path"])
        sample_id = str(row.get("sample_id", f"sample-{row_index:04d}"))
        record: dict[str, object] = {"sample_id": sample_id, "accepted": False, "reason": ""}
        try:
            image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                raise DatasetValidationError("image could not be read")
            image_hash = sha256_file(image_path)
            if image_hash in first_sample_of_hash:
                duplicate_count += 1
                raise DatasetValidationError(
                    f"image file is identical to that of sample {first_sample_of_hash[image_hash]}"
                )
            first_sample_of_hash[image_hash] = sample_id
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            segmentation = locate_iris(image_rgb, iris_radius_range)
            record.update(segmentation_record(segmentation))
            validate_segmentation(segmentation, image_rgb.shape[:2])
            images.append(rubber_sheet_normalize(image_rgb, segmentation))
            geometric_row = geometric_features(segmentation)
            if clinical_geometry_columns:
                clinical_values = np.asarray(
                    [float(row[column]) for column in clinical_geometry_columns],
                    dtype=np.float32,
                )
                geometric_row = np.concatenate([geometric_row, clinical_values])
            geometry.append(geometric_row)
            labels.append(int(row["label"]))
            sample_ids.append(sample_id)
            person_ids.append(str(row["person_id"]))
            eyes.append(str(row["eye"]))
            diagnosis_sources.append(str(row["diagnosis_source"]))
            diagnosis_verified.append(bool(row["diagnosis_verified"]))
            source_image_paths.append(str(image_path.resolve()))
            source_image_hashes.append(image_hash)
            if clinical_geometry_columns:
                ocular_measurement_sources.append(str(row["ocular_measurement_source"]))
            record["accepted"] = True
        except (DatasetValidationError, OSError, ValueError) as error:
            record["reason"] = str(error)
            exclusions.append(
                {"sample_id": sample_id, "image_path": str(image_path), "reason": str(error)}
            )
        records.append(record)

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(output_dir / "segmentation.csv", index=False)
    (output_dir / "exclusions.json").write_text(json.dumps(exclusions, indent=2), encoding="utf-8")
    if not images:
        raise DatasetValidationError("no raw image passed preprocessing")
    dataset = IrisDataset(
        images=np.stack(images),
        labels=np.asarray(labels, dtype=np.uint8),
        sample_ids=np.asarray(sample_ids),
        person_ids=np.asarray(person_ids),
        eyes=np.asarray(eyes),
        diagnosis_sources=np.asarray(diagnosis_sources),
        diagnosis_verified=np.asarray(diagnosis_verified, dtype=np.bool_),
        source_image_paths=np.asarray(source_image_paths),
        source_image_hashes=np.asarray(source_image_hashes),
        ocular_measurement_sources=np.asarray(ocular_measurement_sources),
        geometry=np.stack(geometry),
        geometry_names=np.concatenate(
            [GEOMETRY_FEATURE_NAMES, np.asarray(clinical_geometry_columns)]
        ),
        metadata={
            "source_manifest": str(manifest_path.resolve()),
            "source_manifest_sha256": sha256_file(manifest_path),
            "sample_count": len(images),
            "excluded_count": len(exclusions),
            "duplicate_image_count": duplicate_count,
            "geometry_available": True,
            "person_identity_status": PROVIDED_IDENTITY_STATUS,
            "clinical_label_status": (
                VERIFIED_CLINICAL_LABEL_STATUS
                if all(diagnosis_verified)
                else UNVERIFIED_CLINICAL_LABEL_STATUS
            ),
            "positive_label_name": "dm2",
            "negative_label_name": "control",
            "diagnosis_sources": sorted(set(diagnosis_sources)),
            "clinical_geometry_columns": clinical_geometry_columns,
            "ocular_measurement_sources": (
                sorted(manifest["ocular_measurement_source"].unique().tolist())
                if clinical_geometry_columns
                else []
            ),
            "segmentation_method": (
                "dark-disc pupil candidates in the red channel, pupil edge refined along rays, "
                "limbus on lateral arcs anchored on the pupil"
            ),
            "iris_radius_range": [float(value) for value in iris_radius_range],
            "minimum_iris_fraction_in_frame": MIN_IRIS_IN_FRAME,
            "normalization": "Daugman-style rubber sheet, 201x720 RGB",
        },
    )
    dataset.save(output_dir)
    return dataset
