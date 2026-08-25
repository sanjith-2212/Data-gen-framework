"""Build one master_meta_data_all_languages.csv for a dataset version."""
from __future__ import annotations

import argparse

from master_metadata import rebuild_combined_master_csv


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export one combined master metadata CSV from S3 sidecars.")
    p.add_argument("--dataset-version", default=None, help="Override DATASET_VERSION for the exported CSV")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    kwargs = {}
    if args.dataset_version:
        kwargs["dataset_version"] = args.dataset_version
    uri = rebuild_combined_master_csv(**kwargs)
    print(uri)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
