"""Read a saved, source-bound inventory and expand the frozen source selector.

This adapter never imports snapshot code, reads real issues, extracts archives,
or calls a model. Historical implementation hashes describe the inventory's
creation; source and artifact hashes are checked against the files read now.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

import yaml

from .build_inventory import (
    deduplicate_identities, group_code_duplicates, inspect_repository,
)
from .prepare_context import project_path, sha256_file


TRAINING_REPOSITORIES = frozenset({"fastapi/fastapi", "psf/requests", "encode/httpx"})
ARTIFACT_NAMES = frozenset({
    "inventory.jsonl", "inventory.csv", "excluded.jsonl", "duplicate_groups.json",
})


def _relative(path: Path, root: Path) -> str:
    path = path.resolve()
    if not path.is_relative_to(root):
        raise ValueError("Inventory input leaves the project: " + str(path))
    return path.relative_to(root).as_posix()


def _validate_source_config(config: dict[str, Any], config_path: Path, root: Path) -> None:
    if not isinstance(config, dict) or config.get("schema_version") != 1:
        raise ValueError("Expected a version-1 inventory source configuration")
    if (config_path.parent / config["project_root_from_config_directory"]).resolve() != root:
        raise ValueError("Source configuration resolves to a different project root")
    if set(config.get("training_source_repositories", [])) != TRAINING_REPOSITORIES:
        raise ValueError("Only the agreed FastAPI, Requests and HTTPX training sources are supported")
    if "Textualize/rich" not in config.get("excluded_from_generation_and_training", []):
        raise ValueError("Rich must remain excluded from generation and training")
    policy = config.get("context", {})
    if (policy.get("allow_real_issue_text_or_hints") is not False
            or policy.get("allow_reference_patch_or_test_patch") is not False
            or config.get("selection", {}).get("uses_real_issue_text_or_reference_fixes") is not False):
        raise ValueError("Real issues, hints and reference/test patches must stay explicitly disabled")
    if config.get("real_issue_split", {}).get("status") != "fixed_assignment":
        raise ValueError("The fixed real-issue assignment must be preserved")
    repositories = config.get("repositories")
    if not isinstance(repositories, list) or not repositories:
        raise ValueError("Expected configured training repository snapshots")
    names = [repo["repo"] for repo in repositories]
    if len(names) != len(set(names)):
        raise ValueError("Repeated repository/version selections are ambiguous")
    if (set(names) - TRAINING_REPOSITORIES
            or set(names) & set(config["excluded_from_generation_and_training"])):
        raise ValueError("Configured repository is outside the agreed training source pool")


def load_inventory(inventory_path: Path, project_root: Path) -> dict[str, Any]:
    """Validate and read all saved candidates, retaining every clone-group label.

    ``inventory_path`` may be the run directory or its ``inventory.jsonl``.
    ``input_sha256`` in the result pins original inputs and all inventory files.
    An independent structural scan checks the complete saved source/vector
    identities, including decorated bounds and the 256D float32 vector hashes.
    """
    root = project_root.resolve()
    supplied = inventory_path.resolve()
    folder = supplied if supplied.is_dir() else supplied.parent
    if supplied != folder and supplied.name != "inventory.jsonl":
        raise ValueError("Select an inventory directory or its inventory.jsonl")
    _relative(folder, root)
    manifest_path = folder / "manifest.json"
    manifest_hash = sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if (not isinstance(manifest, dict) or manifest.get("schema_version") != 1
            or manifest.get("inventory_version") != "source_inventory_v001"):
        raise ValueError("Expected a saved source_inventory_v001 manifest")
    artifacts = manifest.get("artifact_sha256")
    if not isinstance(artifacts, dict) or set(artifacts) != ARTIFACT_NAMES:
        raise ValueError("Inventory manifest must hash all four saved payload artifacts")
    hashes = {_relative(manifest_path, root): manifest_hash}
    for name, expected in artifacts.items():
        path = folder / name
        if not path.resolve().is_relative_to(folder):
            raise ValueError("Inventory artifact leaves its run directory")
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError("Inventory artifact hash mismatch: " + name)
        hashes[_relative(path, root)] = actual

    source_inputs = manifest.get("input_sha256")
    if not isinstance(source_inputs, dict):
        raise ValueError("Inventory source input hashes are missing")
    config_name = manifest["source_config"]
    if config_name not in source_inputs or Path(config_name).suffix not in {".yaml", ".yml"}:
        raise ValueError("The original source YAML configuration must be hashed")
    config_path = project_path(root, config_name)
    if sha256_file(config_path) != source_inputs[config_name]:
        raise ValueError("Inventory source configuration hash mismatch")
    source_config = yaml.safe_load(config_path.read_text())
    _validate_source_config(source_config, config_path, root)
    split_name = source_config["real_issue_split"]["manifest_path"]
    if Path(split_name).suffix not in {".yaml", ".yml"}:
        raise ValueError("Expected a fixed split YAML manifest, not real issue records")
    required_inputs = {config_name, split_name}
    for repo in source_config["repositories"]:
        required_inputs.update(repo[key] for key in ("snapshot_path", "graph_path", "embeddings_path"))
    if set(source_inputs) != required_inputs:
        raise ValueError("Inventory input hashes disagree with the configured source inputs")
    for name, expected in source_inputs.items():
        path = project_path(root, name)
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError("Inventory source input hash mismatch: " + name)
        hashes[_relative(path, root)] = actual
    split = yaml.safe_load(project_path(root, split_name).read_text())
    if not isinstance(split, dict) or split.get("status") != "fixed_assignment":
        raise ValueError("Split manifest no longer records a fixed assignment")

    rows = [json.loads(line) for line in (folder / "inventory.jsonl").read_text().splitlines() if line.strip()]
    if not rows or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Expected nonempty inventory candidate objects")
    if len({row["entry_id"] for row in rows}) != len(rows):
        raise ValueError("Inventory entry IDs must be unique")
    if len({row["function_id"] for row in rows}) != len(rows):
        raise ValueError("Inventory function IDs must identify one configured source version")
    if rows != sorted(rows, key=lambda row: (row["repository"], row["function_id"], row["entry_id"])):
        raise ValueError("Inventory candidate order differs from the recorded canonical order")

    scans = [inspect_repository(repo, root) for repo in source_config["repositories"]]
    expected_rows, _removed = deduplicate_identities([row for scan in scans for row in scan["entries"]])
    groups = group_code_duplicates(expected_rows)
    membership: dict[str, list[str]] = {}
    for group in groups:
        for entry_id in group["member_ids"]:
            membership.setdefault(entry_id, []).append(group["group_id"])
    for row in expected_rows:
        row["deduplication"]["code_review_group_ids"] = sorted(membership.get(row["entry_id"], []))
    if rows != expected_rows:
        raise ValueError("Saved inventory candidates disagree with the actual source/graph/vector mapping")
    if manifest.get("totals", {}).get("eligible_candidates") != len(rows):
        raise ValueError("Inventory candidate total disagrees with its saved rows")
    provenance = [item["provenance"] for item in manifest.get("repositories", [])]
    if provenance != [scan["provenance"] for scan in scans]:
        raise ValueError("Inventory repository provenance disagrees with the selected versions")
    if json.loads((folder / "duplicate_groups.json").read_text()) != groups:
        raise ValueError("Inventory code review groups disagree with their source identities")
    # Detect input changes during the scan, without considering historical code
    # hashes to be assertions about the currently installed implementation.
    for name, expected in hashes.items():
        if sha256_file(project_path(root, name)) != expected:
            raise ValueError("Inventory input changed during validation: " + name)
    return {
        "entries": rows,
        "manifest": manifest,
        "source_config": source_config,
        "input_sha256": dict(sorted(hashes.items())),
        "inventory_path": _relative(folder / "inventory.jsonl", root),
        "inventory_directory": _relative(folder, root),
        "inventory_sha256": hashes[_relative(folder / "inventory.jsonl", root)],
        "manifest_sha256": manifest_hash,
    }


def expanded_source_config(loaded: dict[str, Any], config_path: Path, project_root: Path) -> dict[str, Any]:
    """Return a full inventory selector while preserving source/model policy.

    The caller writes this new configuration into its batch directory. No
    original configuration, inventory row, model setting or source is edited.
    """
    root = project_root.resolve()
    config = copy.deepcopy(loaded["source_config"])
    entries = loaded["entries"]
    config["project_root_from_config_directory"] = os.path.relpath(root, config_path.resolve().parent)
    config["pilot_id"] = "inventory_source_v001_" + loaded["manifest_sha256"][:12]
    config["status"] = "inventory_source_selection"
    config["selection"].update({
        "function_rule": "all_saved_inventory_candidates_without_code_group_merging",
        "expected_function_count": len(entries),
        "random_seed": None,
        "uses_real_issue_text_or_reference_fixes": False,
    })
    config["inventory_source"] = {
        "path": loaded["inventory_path"],
        "sha256": loaded["inventory_sha256"],
        "manifest_sha256": loaded["manifest_sha256"],
        "inventory_version": loaded["manifest"]["inventory_version"],
        "original_source_config": loaded["manifest"]["source_config"],
        "input_sha256": copy.deepcopy(loaded["input_sha256"]),
        "code_review_groups_merged": False,
        "query_eligibility_assessed": False,
    }
    for repo in config["repositories"]:
        selected = [row for row in entries if row["repository"] == repo["repo"]]
        repo["functions"] = [{
            "id": row["function_id"],
            "source_file": row["source"]["source_file"],
            # prepare() matches the AST def line, while inventory start_line
            # intentionally includes outer decorators in its source hash.
            "start_line": row["source"]["definition_line"],
            "end_line": row["source"]["end_line"],
        } for row in selected]
        repo["expected_function_count"] = len(selected)
    return config
