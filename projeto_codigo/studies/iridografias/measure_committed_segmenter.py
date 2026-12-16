"""Measure every photograph of a manifest with the segmenter as it was at a given commit.

The module is read from Git, so this baseline does not change with the working tree. Each
photograph is read at full resolution, as ``prepare_raw_manifest`` did at that commit, and the
circles are recorded even when the commit's own quality controls reject the photograph.

The output has one row per photograph: keep it outside the repository.
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import pandas as pd

REPOSITORY = Path(__file__).resolve().parents[3]
MODULE_PATH = "projeto_codigo/src/iris_dm2/preprocessing.py"
_committed = None


def committed_module(source: str):
    global _committed
    if _committed is None:
        spec = importlib.util.spec_from_file_location("committed_preprocessing", source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module  # dataclasses look the module up while it is defined
        spec.loader.exec_module(module)
        _committed = module
    return _committed


def measure(job: tuple[str, str, str]) -> dict[str, object]:
    source, sample_id, image_path = job
    old = committed_module(source)
    row: dict[str, object] = {"sample_id": sample_id, "accepted": False, "reason": ""}
    try:
        image_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise old.DatasetValidationError("image could not be read")
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        pupil, pupil_contour, pupil_quality = old._detect_pupil(gray)
        row.update(pupil_x=pupil.x, pupil_y=pupil.y, pupil_radius=pupil.radius)
        iris, iris_contour, iris_quality = old._detect_iris(gray, pupil)
        quality = float(min(1.0, max(0.0, (pupil_quality + iris_quality) / 2.0)))
        row.update(iris_x=iris.x, iris_y=iris.y, iris_radius=iris.radius, quality=quality)
        if iris.radius <= pupil.radius:
            raise old.DatasetValidationError("segmented iris must be larger than pupil")
        old.validate_segmentation(
            old.SegmentationResult(pupil, iris, pupil_contour, iris_contour, quality),
            image.shape[:2],
        )
        row["accepted"] = True
    except (old.DatasetValidationError, OSError, ValueError) as error:
        row["reason"] = str(error)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--commit", default="0efbcc8")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    source = args.output.parent / f"committed_preprocessing_{args.commit}.py"
    source.write_bytes(
        subprocess.run(
            ["git", "-C", str(REPOSITORY), "show", f"{args.commit}:{MODULE_PATH}"],
            check=True,
            capture_output=True,
        ).stdout
    )
    manifest = pd.read_csv(args.manifest)
    base = args.manifest.parent
    jobs = [
        (
            str(source),
            str(sample_id),
            str(path if Path(path).is_absolute() else base / path),
        )
        for sample_id, path in zip(manifest["sample_id"], manifest["image_path"], strict=True)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(measure, jobs, chunksize=2))
    table = pd.DataFrame(rows)
    table.to_csv(args.output, index=False)
    print(
        f"commit {args.commit}: {len(table)} photographs, "
        f"{int(table['iris_radius'].notna().sum())} with both circles, "
        f"{int(table['accepted'].sum())} accepted by the commit's quality controls"
    )


if __name__ == "__main__":
    main()
