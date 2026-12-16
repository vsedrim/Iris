"""Keep, from a prepared dataset and its feature tables, the samples listed in a manifest.

The curated photographs are by definition a subset of those ``preprocess`` accepts, so their
normalized strips and descriptors are the same arrays. Taking the subset avoids segmenting
and extracting them a second time; ``preprocess`` on the curated manifest gives the same data.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from iris_dm2.data import DatasetValidationError, IrisDataset, sha256_file
from iris_dm2.features import FeatureTable


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    dataset = IrisDataset.load(args.dataset)
    wanted = set(pd.read_csv(args.manifest)["sample_id"].astype(str))
    keep = np.asarray([str(sample_id) in wanted for sample_id in dataset.sample_ids])
    missing = wanted - {str(sample_id) for sample_id in dataset.sample_ids}
    if missing:
        raise DatasetValidationError(
            f"{len(missing)} samples of the manifest are not in the prepared dataset"
        )

    def rows(values: np.ndarray) -> np.ndarray:
        return values[keep] if len(values) == len(keep) else values

    subset = IrisDataset(
        images=dataset.images[keep],
        labels=dataset.labels[keep],
        sample_ids=dataset.sample_ids[keep],
        person_ids=dataset.person_ids[keep],
        eyes=dataset.eyes[keep],
        diagnosis_sources=rows(dataset.diagnosis_sources),
        diagnosis_verified=rows(dataset.diagnosis_verified),
        source_image_paths=rows(dataset.source_image_paths),
        source_image_hashes=rows(dataset.source_image_hashes),
        ocular_measurement_sources=rows(dataset.ocular_measurement_sources),
        geometry=dataset.geometry[keep],
        geometry_names=dataset.geometry_names,
        metadata={
            **dataset.metadata,
            "sample_count": int(keep.sum()),
            "subset_of_dataset_sha256": sha256_file(args.dataset),
            "subset_manifest_sha256": sha256_file(args.manifest),
        },
    )
    subset.save(args.output)
    for path in sorted(args.features.glob("features_*.npz")):
        table = FeatureTable.load(path)
        np.testing.assert_array_equal(table.sample_ids, dataset.sample_ids)
        FeatureTable(
            values=table.values[keep],
            names=table.names,
            groups=table.groups,
            sample_ids=table.sample_ids[keep],
            variant=table.variant,
        ).save(args.output / "features" / path.name)
    print(f"kept {int(keep.sum())} of {len(keep)} samples in {args.output}")


if __name__ == "__main__":
    main()
