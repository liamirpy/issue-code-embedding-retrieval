"""Prepare fixed final-evaluation data without loading or scoring a model."""

from __future__ import annotations

import argparse
from pathlib import Path

from .dataset import DatasetIntegrityError, require
from .validation import PROJECT_ROOT, _build_issue_bundle, _load_issue_bundle

FINAL_PARTITIONS = ("familiar_evaluation", "unseen_evaluation")


def build_evaluation_bundle(output_dir, *, partition, project_root=PROJECT_ROOT, split_path=None):
    """Reuse validation candidate/label rules for one explicit final partition."""
    require(partition in FINAL_PARTITIONS, "Expected a final-evaluation partition")
    return _build_issue_bundle(output_dir, project_root=project_root,
                               split_path=split_path, partition=partition)


def load_evaluation_bundle(bundle_dir, *, partition, split_path=None):
    """Verify a final bundle against the original fixed split."""
    require(partition in FINAL_PARTITIONS, "Expected a final-evaluation partition")
    return _load_issue_bundle(bundle_dir, split_path=split_path, partition=partition)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition", required=True, choices=FINAL_PARTITIONS)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--project-root", default=PROJECT_ROOT, type=Path)
    args = parser.parse_args()
    try:
        path = build_evaluation_bundle(args.output_dir, partition=args.partition,
                                       project_root=args.project_root)
        bundle = load_evaluation_bundle(path, partition=args.partition)
    except (DatasetIntegrityError, OSError, ValueError) as error:
        parser.exit(1, f"Cannot prepare evaluation: {error}\n")
    covered = sum(bool(task.positive_indices) for task in bundle.tasks)
    print(f"Prepared {args.partition}: {path}", flush=True)
    print(f"Tasks: {len(bundle.tasks)}; tasks with mapped positives: {covered}; "
          f"candidate rows: {sum(len(task.candidate_ids) for task in bundle.tasks)}", flush=True)
    print("No model loaded or scored.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
