"""Write the raw-image manifest of the iridologist's photographs.

Expected layout (as received): ``<root>/Control/<number>/{leye,reye}*.jpg`` and
``<root>/DiabetesTipo2/<number>/{leye,reye}*.jpg``, one photograph per eye.

The two groups reuse folder numbers, so person identifiers carry the group (``C001``, ``D001``).
Folders that hold a byte-identical file are given the same ``person_id``: either they are the
same person filed twice or a filing mistake, and in both cases the two folders must not be
split between training and test. The repeated files themselves stay in the manifest; the
pipeline excludes the later copy and counts it.

The manifest holds paths and identifiers of people. It is written outside the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd

GROUPS = {"Control": (0, "C"), "DiabetesTipo2": (1, "D")}
DIAGNOSIS_SOURCE = "iridologist_spreadsheet"
COLUMNS = [
    "sample_id",
    "image_path",
    "person_id",
    "label",
    "eye",
    "diagnosis_source",
    "diagnosis_verified",
]


def eye_of(name: str) -> str:
    stem = name.lower()
    if stem.startswith(("leye", "leey")):
        return "L"
    if stem.startswith(("reye", "reey")):
        return "R"
    raise ValueError(f"cannot read the eye from the file name {name!r}")


def read_folders(dataset_root: Path) -> pd.DataFrame:
    rows = []
    for group, (label, prefix) in GROUPS.items():
        folders = sorted(
            (path for path in (dataset_root / group).iterdir() if path.is_dir()),
            key=lambda path: int(path.name),
        )
        for folder in folders:
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue
                folder_id = f"{prefix}{int(folder.name):03d}"
                rows.append(
                    {
                        "sample_id": f"{folder_id}-{eye_of(path.name)}",
                        "image_path": str(path.resolve()),
                        "folder_id": folder_id,
                        "label": label,
                        "eye": eye_of(path.name),
                        "diagnosis_source": DIAGNOSIS_SOURCE,
                        "diagnosis_verified": "false",
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    }
                )
    return pd.DataFrame(rows)


def merge_folders_sharing_a_file(manifest: pd.DataFrame) -> pd.Series:
    """Person of each row: folders with an identical file are one person (smallest name)."""
    person = {folder: folder for folder in manifest["folder_id"].unique()}

    def root(folder: str) -> str:
        while person[folder] != folder:
            folder = person[folder]
        return folder

    for _, rows in manifest.groupby("sha256"):
        folders = sorted({root(folder) for folder in rows["folder_id"]})
        for folder in folders[1:]:
            person[folder] = folders[0]
    return manifest["folder_id"].map(root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, help="Optional JSON with aggregate counts")
    args = parser.parse_args()

    manifest = read_folders(args.dataset_root)
    manifest["person_id"] = merge_folders_sharing_a_file(manifest)
    folders = manifest.drop_duplicates("folder_id")
    later_copy = manifest.duplicated("sha256", keep="first")

    def by_label(values: pd.Series) -> dict[str, int]:
        return {str(label): int(values[manifest["label"] == label].sum()) for label in (0, 1)}

    summary = {
        "photographs": int(len(manifest)),
        "photographs_by_label": {str(k): int(v) for k, v in Counter(manifest["label"]).items()},
        "folders_by_label": {
            str(label): int((folders["label"] == label).sum()) for label in (0, 1)
        },
        "people_by_label": {
            str(label): int(manifest.loc[manifest["label"] == label, "person_id"].nunique())
            for label in (0, 1)
        },
        "eyes": {str(k): int(v) for k, v in Counter(manifest["eye"]).items()},
        "repeated_files": int(later_copy.sum()),
        "repeated_files_by_label": by_label(later_copy),
        "folders_sharing_a_file": int(
            manifest.loc[manifest.duplicated("sha256", keep=False), "folder_id"].nunique()
        ),
        "folders_merged_into_another_person": int(
            (folders["folder_id"] != folders["person_id"]).sum()
        ),
        "diagnosis_source": DIAGNOSIS_SOURCE,
        "diagnosis_verified": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest[COLUMNS].to_csv(args.output, index=False)
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
