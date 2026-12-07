"""Freeze a completed generation export for portable, reproducible training.

This command never invokes Gemma or starts training. It refuses a live runner
and never overwrites a destination. The automatic quality status is preserved.
"""

from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import tempfile

from .dataset import (DatasetIntegrityError, FrozenQueryDataset, QUALITY_STATUS,
                      completed_batch, json_object, jsonl, object_field, relative_file, require, sha256)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _publish_bundle(staging: Path, output: Path) -> None:
    """Linux atomic directory rename with no replacement, even in a race."""
    rename = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    require(rename is not None, "Atomic no-replace rename requires Linux renameat2")
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    # AT_FDCWD=-100; RENAME_NOREPLACE=1. No overwrite fallback is allowed.
    if rename(-100, os.fsencode(staging), -100, os.fsencode(output), 1) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(output))


def freeze_dataset(batch_dir: str | Path, output_dir: str | Path, *, project_root: str | Path = PROJECT_ROOT) -> Path:
    """Copy verified inputs under the runner lock; publish only a valid bundle.

    ``project_root`` resolves the original logical paths. All files needed by
    the resulting loader are inside ``output_dir`` and can move to a server.
    No production freeze is done merely by importing this module.
    """
    root = Path(project_root).resolve()
    batch_dir = Path(batch_dir).resolve()
    output = Path(output_dir).absolute()
    require(not output.exists() and not output.is_symlink(), "Output already exists; choose a new bundle directory")
    # Opening read-only does not create or truncate the running batch's lock.
    try:
        with (batch_dir / ".runner.lock").open("rb") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise DatasetIntegrityError("Generation batch is running; wait for completion before freezing") from None
            return _freeze_locked(batch_dir, output, root)
    except DatasetIntegrityError:
        raise
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise DatasetIntegrityError(f"Cannot freeze dataset: {error}") from error


def _freeze_locked(batch_dir: Path, output: Path, root: Path) -> Path:
    batch_bytes = (batch_dir / "batch.json").read_bytes()
    progress_bytes = (batch_dir / "progress.json").read_bytes()
    batch = json_object(batch_bytes, "batch.json")
    progress = json_object(progress_bytes, "progress.json")
    completed_batch(batch, progress)
    export_dir = relative_file(root, batch["data_directory"] + "/manifest.json").parent
    # Refuse destinations inside any source directory (including nonexistent
    # paths reached through a symlink) before creating a temporary directory.
    inventory_path = relative_file(root, batch["inventory_path"])
    for protected in (batch_dir, export_dir, inventory_path.parent):
        require(not output.resolve().is_relative_to(protected), "Output overlaps generation/inventory artifacts")
    export_bytes = (export_dir / "manifest.json").read_bytes()
    export = json_object(export_bytes, "export manifest")
    require(export.get("batch_id") == batch["batch_id"], "Export batch identity mismatch")
    require(export.get("quality_status") == QUALITY_STATUS, "Unexpected export quality status")
    inventory_bytes = inventory_path.read_bytes()
    require(sha256(inventory_bytes) == batch["inventory_sha256"], "Pinned inventory hash mismatch")
    inventory = jsonl(inventory_bytes, "inventory.jsonl")
    training_bytes = (export_dir / "training.jsonl").read_bytes()
    require(sha256(training_bytes) == object_field(export["file_sha256"], "export hashes")["training.jsonl"],
            "Training export hash mismatch")
    # Copy every eligible candidate, including functions without accepted queries.
    # Full source/graph archives and original generation run logs remain local audit artifacts.
    payloads = {"training.jsonl": training_bytes, "inventory.jsonl": inventory_bytes,
                "source_export.json": export_bytes, "source_batch.json": batch_bytes,
                "source_progress.json": progress_bytes}
    embedding_files = {}
    for logical in sorted({entry["embedding"]["path"] for entry in inventory}):
        data = relative_file(root, logical).read_bytes()
        require(sha256(data) == object_field(batch["input_sha256"], "pinned inputs").get(logical),
                f"Pinned NPZ hash mismatch: {logical}")
        local = "embeddings/" + Path(logical).name
        require(local not in payloads, "Embedding filename collision")
        embedding_files[logical] = local
        payloads[local] = data
    manifest = {
        "schema_version": 1, "kind": "synthetic_retrieval_training_bundle",
        "created_at": datetime.now(timezone.utc).isoformat(), "quality_status": QUALITY_STATUS,
        "training_rows": export["training_rows"], "candidate_functions": len(inventory),
        "embedding_files": embedding_files,
        "files": {name: sha256(data) for name, data in sorted(payloads.items())},
        "provenance": {"batch_id": batch["batch_id"], "source_batch_directory": str(batch_dir),
                       "source_export_directory": str(export_dir),
                       "note": "Frozen automatic acceptances; no additional semantic or human review."},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent))
    try:
        for name, data in payloads.items():
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        FrozenQueryDataset(staging)
        require(not output.exists() and not output.is_symlink(), "Output appeared while freezing; choose a new directory")
        # Staging is on the destination filesystem; publication is one rename.
        _publish_bundle(staging, output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()
    try:
        output = freeze_dataset(args.batch_dir, args.output_dir, project_root=args.project_root)
    except DatasetIntegrityError as error:
        parser.exit(1, f"Cannot freeze: {error}\n")
    print(f"Frozen training bundle: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
