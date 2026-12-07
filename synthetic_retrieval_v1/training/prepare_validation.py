"""Prepare the fixed held-out validation bundle, without loading any model."""

from __future__ import annotations

import argparse
from pathlib import Path

from .dataset import DatasetIntegrityError
from .validation import PROJECT_ROOT, build_validation_bundle


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--project-root", default=PROJECT_ROOT, type=Path)
    args = parser.parse_args()
    try:
        result = build_validation_bundle(args.output_dir, project_root=args.project_root)
    except (DatasetIntegrityError, OSError, ValueError) as error:
        parser.exit(1, f"Cannot prepare validation: {error}\n")
    print(f"Prepared validation bundle: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
