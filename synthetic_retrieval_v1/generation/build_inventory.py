"""Inventory source-bound function/vector candidates without model calls.

All package functions in the configured snapshots are considered, independently
of the pilot's hand-picked function list. Repeated identities are removed;
matching code under different labels is grouped for review, never merged.
No snapshots are extracted/imported and no real issue or patch is read.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import copy
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
from typing import Any
from uuid import uuid4

import numpy as np
import yaml

from .prepare_context import (
    canonical_function, is_type_only_overload, project_path, read_library,
    sha256_file,
)


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def _text_hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _stub_or_noop(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    body = node.body[1:] if ast.get_docstring(node) is not None else node.body
    return not body or all(
        isinstance(item, ast.Pass)
        or (isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant) and item.value.value is Ellipsis)
        for item in body
    )


def inspect_repository(repo: dict[str, Any], project_root: Path) -> dict[str, Any]:
    """Read one snapshot and classify every indexed source-function identity.

    This is structural eligibility, not semantic quality or per-query-type
    feasibility. Graph reconciliation omits only outer decorators as in the
    existing preparer; duplicate fingerprints retain them.
    """
    if repo["repo"] == "Textualize/rich":
        raise ValueError("Rich is excluded from the synthetic training inventory")
    package = repo["repo"].rsplit("/", 1)[-1]
    snapshot = project_path(project_root, repo["snapshot_path"])
    graph_path = project_path(project_root, repo["graph_path"])
    embeddings_path = project_path(project_root, repo["embeddings_path"])
    stem = package + "_" + repo["base_commit"]
    if (snapshot.name != repo["snapshot_task_id"] + ".tgz"
            or graph_path.stem != stem or embeddings_path.stem != stem):
        raise ValueError("Snapshot, graph, or vector path disagrees with the selected version")
    inputs = {str(p.relative_to(project_root)): sha256_file(p) for p in (snapshot, graph_path, embeddings_path)}
    graph = json.loads(graph_path.read_text())
    if graph.get("graph", {}).get("repo_name") != stem:
        raise ValueError("Graph metadata disagrees with the configured repository version")
    nodes = graph.get("nodes")
    if not isinstance(nodes, list) or not all(isinstance(n, dict) and isinstance(n.get("id"), str) for n in nodes):
        raise ValueError("Expected graph node objects with string IDs")
    if len({n["id"] for n in nodes}) != len(nodes):
        raise ValueError("Duplicate graph node IDs are ambiguous")
    graph_functions = {}
    graph_kinds = Counter()
    for node in nodes:
        try:
            body = ast.parse(node["text"]).body
        except (SyntaxError, TypeError, KeyError, ValueError):
            graph_kinds["unparseable"] += 1
            continue
        kind = type(body[0]).__name__ if len(body) == 1 else "multiple_nodes"
        graph_kinds[kind] += 1
        if len(body) == 1 and isinstance(body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
            graph_functions[node["id"]] = body[0]
    units, definitions, _classes, warnings = read_library(snapshot, package)
    raw_functions = [(unit, node) for unit in units for node in ast.walk(unit.tree)
                     if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    skipped_overloads = sum(is_type_only_overload(node, unit) for unit, node in raw_functions)
    entries = []
    excluded = []
    reasons = Counter()
    snapshot_sha = inputs[str(snapshot.relative_to(project_root))]
    provenance = {
        "repository": repo["repo"], "snapshot_task_id": repo["snapshot_task_id"],
        "base_commit": repo["base_commit"], "snapshot_path": repo["snapshot_path"],
        "graph_path": repo["graph_path"], "embeddings_path": repo["embeddings_path"],
        "input_sha256": inputs,
    }
    with np.load(embeddings_path, allow_pickle=False) as vectors:
        if len(vectors.files) != len(set(vectors.files)):
            raise ValueError("Duplicate embedding keys are ambiguous")
        keys = set(vectors.files)
        for symbol, values in sorted(definitions.items()):
            packets = [item.packet() for item in values]
            sources = [{k: packet[k] for k in (
                "source_file", "start_line", "definition_line", "end_line",
                "definition_kind", "source_sha256",
            )} for packet in packets]

            def exclude(reason: str) -> None:
                reasons[reason] += 1
                excluded.append({
                    "repository": repo["repo"], "snapshot_task_id": repo["snapshot_task_id"],
                    "function_id": symbol, "reason": reason, "source_definitions": sources,
                })

            if symbol not in graph_functions:
                exclude("no_function_graph_node")
                continue
            if len(values) != 1:
                exclude("ambiguous_source_symbol")
                continue
            definition = values[0]
            if canonical_function(definition.node) != canonical_function(graph_functions[symbol]):
                exclude("source_graph_mismatch")
                continue
            if symbol not in keys:
                exclude("missing_embedding")
                continue
            try:
                vector = vectors[symbol]
            except (ValueError, TypeError):
                exclude("invalid_embedding")
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                valid_vector = (
                    vector.shape == (256,) and vector.dtype == np.dtype("float32")
                    and bool(np.isfinite(vector).all()) and float(np.linalg.norm(vector)) > 0
                )
            if not valid_vector:
                exclude("invalid_embedding")
                continue
            if _stub_or_noop(definition.node):
                exclude("stub_or_no_executable_body")
                continue
            packet = packets[0]
            source = sources[0]
            vector_hash = hashlib.sha256(vector.tobytes(order="C")).hexdigest()
            identity = {
                "repository": repo["repo"], "snapshot_sha256": snapshot_sha,
                "graph_sha256": inputs[str(graph_path.relative_to(project_root))],
                "embeddings_sha256": inputs[str(embeddings_path.relative_to(project_root))],
                "function_id": symbol, "source": source,
                "embedding_key": symbol, "vector_sha256": vector_hash,
            }
            entries.append({
                "schema_version": 1, "entry_id": "fn_" + _hash(identity)[:24],
                "repository": repo["repo"], "snapshot_task_id": repo["snapshot_task_id"],
                "base_commit": repo["base_commit"], "function_id": symbol,
                "source": source,
                "source_context_identity": {
                    "module": definition.unit.module,
                    "module_source_sha256": _text_hash(definition.unit.source),
                    "owner_class": definition.owner_class,
                    "enclosing_function": definition.enclosing_function,
                },
                "embedding": {
                    "path": repo["embeddings_path"], "key": symbol,
                    "shape": [256], "dtype": str(vector.dtype), "vector_sha256": vector_hash,
                },
                "fingerprints": {
                    "exact_source_sha256": packet["source_sha256"],
                    "implementation_ast_sha256": _text_hash(ast.dump(definition.node, include_attributes=False)),
                },
                "source_graph_ast_matches": True,
                "deduplication": {"code_review_group_ids": [], "automatic_code_merge": False},
                "per_query_type_eligibility": "not_assessed",
            })
    for name, digest in inputs.items():
        if sha256_file(project_root / name) != digest:
            raise ValueError("Source inputs changed during inventory: " + name)
    return {
        "entries": entries, "excluded": excluded, "provenance": provenance,
        "summary": {
            "repository": repo["repo"], "snapshot_task_id": repo["snapshot_task_id"],
            "library_python_files": len(units), "raw_function_ast_nodes": len(raw_functions),
            "type_only_overload_definitions_skipped": skipped_overloads,
            "indexed_source_symbols": len(definitions),
            "indexed_source_definitions": sum(len(v) for v in definitions.values()),
            "eligible_candidates": len(entries), "excluded_symbols": len(excluded),
            "reason_counts": dict(sorted(reasons.items())),
            "graph_nodes": len(nodes), "graph_node_kinds": dict(sorted(graph_kinds.items())),
            "parse_warnings": warnings,
        },
    }


def deduplicate_identities(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collapse only identical repeated records; conflicting identities fail."""
    by_id = {}
    removed = []
    for row in rows:
        key = row["entry_id"]
        if key in by_id:
            if by_id[key] != row:
                raise ValueError("Conflicting records share an inventory entry identity: " + key)
            removed.append(copy.deepcopy(row))
        else:
            by_id[key] = copy.deepcopy(row)
    return sorted(by_id.values(), key=lambda row: (row["repository"], row["function_id"], row["entry_id"])), removed


def group_code_duplicates(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Matching code is a review signal, not interchangeable target semantics."""
    groups = []
    for kind, field in (("exact_source", "exact_source_sha256"), ("implementation_ast", "implementation_ast_sha256")):
        by_fingerprint = defaultdict(list)
        for row in rows:
            by_fingerprint[row["fingerprints"][field]].append(row)
        for fingerprint, members in sorted(by_fingerprint.items()):
            if len(members) < 2:
                continue
            member_ids = sorted(item["entry_id"] for item in members)
            groups.append({
                "group_id": kind + "_" + fingerprint[:20], "kind": kind,
                "fingerprint": fingerprint, "count": len(members), "member_ids": member_ids,
                "members": [{
                    "entry_id": item["entry_id"], "repository": item["repository"],
                    "function_id": item["function_id"], "snapshot_task_id": item["snapshot_task_id"],
                    "source": item["source"], "embedding_key": item["embedding"]["key"],
                } for item in sorted(members, key=lambda x: x["entry_id"])],
                "distinct_vector_hashes": len({item["embedding"]["vector_sha256"] for item in members}),
                "automatic_merge_allowed": False,
                "scope": "Code equality only; owning classes, imports, state and target vectors may differ. This is not semantic equivalence or an instruction to drop labels.",
            })
    return groups


def build_inventory(config_path: Path) -> dict[str, Any]:
    """Use configured repository snapshots, ignoring the 20-function pilot cap."""
    config_path = config_path.resolve()
    config_hash = sha256_file(config_path)
    config = yaml.safe_load(config_path.read_text())
    if not isinstance(config, dict) or config.get("schema_version") != 1:
        raise ValueError("Expected source configuration version 1")
    root = (config_path.parent / config["project_root_from_config_directory"]).resolve()
    policy = config.get("context", {})
    if (policy.get("allow_real_issue_text_or_hints") or policy.get("allow_reference_patch_or_test_patch")
            or config.get("selection", {}).get("uses_real_issue_text_or_reference_fixes")):
        raise ValueError("Inventory does not use real issues, hints or reference/test patches")
    split = config["real_issue_split"]
    if split.get("status") != "fixed_assignment":
        raise ValueError("Expected the fixed real-issue assignment")
    split_path = project_path(root, split["manifest_path"])
    excluded_repos = set(config.get("excluded_from_generation_and_training", [])) | {"Textualize/rich"}
    allowed = set(config["training_source_repositories"])
    scans = []
    for repo in config["repositories"]:
        if repo["repo"] in excluded_repos or repo["repo"] not in allowed:
            raise ValueError("Repository is excluded from the synthetic training inventory: " + repo["repo"])
        scans.append(inspect_repository(repo, root))
    raw_rows = [row for scan in scans for row in scan["entries"]]
    entries, removed = deduplicate_identities(raw_rows)
    excluded = sorted([row for scan in scans for row in scan["excluded"]],
                      key=lambda row: (row["repository"], row["function_id"], row["snapshot_task_id"]))
    groups = group_code_duplicates(entries)
    membership = defaultdict(list)
    for group in groups:
        for entry_id in group["member_ids"]:
            membership[entry_id].append(group["group_id"])
    for row in entries:
        row["deduplication"]["code_review_group_ids"] = sorted(membership.get(row["entry_id"], []))
    inputs = {str(config_path.relative_to(root)): config_hash,
              str(split_path.relative_to(root)): sha256_file(split_path)}
    for scan in scans:
        for name, value in scan["provenance"]["input_sha256"].items():
            if name in inputs and inputs[name] != value:
                raise ValueError("Conflicting input hashes across repository scans")
            inputs[name] = value
    if sha256_file(config_path) != config_hash:
        raise ValueError("Source configuration changed during inventory")
    for name, digest in inputs.items():
        if sha256_file(root / name) != digest:
            raise ValueError("Inventory inputs changed during scanning: " + name)
    implementation_paths = [Path(__file__), Path(__file__).with_name("prepare_context.py"),
                            Path(__file__).parents[1] / "verification/string_replacements.py"]
    implementation_root = Path(__file__).resolve().parents[2]
    implementation = {str(path.relative_to(implementation_root)): sha256_file(path) for path in implementation_paths}
    manifest = {
        "schema_version": 1, "inventory_version": "source_inventory_v001",
        "scope": "All indexed package function/method symbols from the explicitly configured snapshots, not every historical snapshot or every graph node. The pilot functions list is ignored. No-op/stub exclusions are a generation-usefulness policy, not invalid-code claims.",
        "source_config": str(config_path.relative_to(root)),
        "input_sha256": dict(sorted(inputs.items())), "implementation_sha256": implementation,
        "runtime": {"python": sys.version, "numpy": version("numpy"), "PyYAML": version("PyYAML")},
        "policies": {
            "source_graph_match": "Existing canonical_function AST equality, ignoring outer decorators only for graph reconciliation.",
            "exact_source_fingerprint": "SHA-256 of Definition.packet dedented UTF-8 function source, retaining decorators, comments and whitespace.",
            "implementation_ast_fingerprint": "SHA-256 of ast.dump(function_node, include_attributes=False), retaining name, signature, outer decorators, docstrings and complete body. Python-version-specific representation.",
            "identity_deduplication": "Identical repeated source/graph/vector-bound entries only. Conflicting records with one ID fail. Distinct function labels remain distinct.",
            "code_duplicate_groups": "Review-only exact source and full-AST groups; no automatic label merge or selection of representatives.",
            "no_op_filter": "After any outer docstring, exclude empty or entirely pass/ellipsis bodies; valid no-op hooks can therefore be excluded. Raise-only implementations are not classified as empty.",
            "query_eligibility": "Not assessed. Context/token feasibility, query-type coverage, semantic quality, multiple-positive treatment and cross-repository vector compatibility remain separate.",
        },
        "totals": {
            "repository_scans": len(scans),
            "raw_function_ast_nodes": sum(s["summary"]["raw_function_ast_nodes"] for s in scans),
            "type_only_overload_definitions_skipped": sum(s["summary"]["type_only_overload_definitions_skipped"] for s in scans),
            "indexed_source_symbols": sum(s["summary"]["indexed_source_symbols"] for s in scans),
            "eligible_before_identity_dedup": len(raw_rows), "eligible_candidates": len(entries),
            "excluded_symbols": len(excluded), "repeated_identity_records_removed": len(removed),
            "exact_source_review_groups": sum(g["kind"] == "exact_source" for g in groups),
            "implementation_ast_review_groups": sum(g["kind"] == "implementation_ast" for g in groups),
            "candidates_in_code_review_groups": len(membership),
            "distinct_candidate_vector_hashes": len({r["embedding"]["vector_sha256"] for r in entries}),
        },
        "repositories": [{"summary": s["summary"], "provenance": s["provenance"]} for s in scans],
        "removed_repeated_identities": [r["entry_id"] for r in removed],
        "generation_requests_attempted": 0, "tokenizer_requests_attempted": 0,
        "snapshot_code_executed": False, "training_dataset_created": False,
    }
    return {"entries": entries, "excluded": excluded, "duplicate_groups": groups, "manifest": manifest}


def write_inventory(result: dict[str, Any], output_root: Path) -> Path:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_inventory_" + uuid4().hex[:8]
    folder = output_root / run_id
    folder.mkdir(parents=True, exist_ok=False)
    for filename, rows in (("inventory.jsonl", result["entries"]), ("excluded.jsonl", result["excluded"])):
        with (folder / filename).open("x") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    with (folder / "duplicate_groups.json").open("x") as handle:
        json.dump(result["duplicate_groups"], handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    columns = ["entry_id", "repository", "snapshot_task_id", "function_id", "source_file", "start_line", "end_line", "embedding_key", "code_review_group_ids"]
    with (folder / "inventory.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in result["entries"]:
            writer.writerow({
                **{key: row[key] for key in columns[:4]},
                "source_file": row["source"]["source_file"], "start_line": row["source"]["start_line"],
                "end_line": row["source"]["end_line"], "embedding_key": row["embedding"]["key"],
                "code_review_group_ids": ";".join(row["deduplication"]["code_review_group_ids"]),
            })
    manifest = copy.deepcopy(result["manifest"])
    manifest.update(inventory_run_id=run_id, created_at=datetime.now(timezone.utc).isoformat(),
                    artifact_sha256={p.name: sha256_file(p) for p in sorted(folder.iterdir()) if p.is_file()})
    with (folder / "manifest.json").open("x") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    return folder


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/pilot.yaml")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Print counts only; write no inventory artifacts")
    args = parser.parse_args()
    try:
        result = build_inventory(args.config)
        output = None
        if not args.dry_run:
            allowed_root = Path(__file__).resolve().parents[1] / "inventories"
            output_root = (args.output_root or allowed_root).resolve()
            if not output_root.is_relative_to(allowed_root.resolve()):
                raise ValueError("Inventory output must stay under this approach's inventories directory")
            output = write_inventory(result, output_root)
        print(json.dumps({"status": "inventory_preview" if args.dry_run else "inventory_written",
                          "output_directory": str(output) if output else None,
                          "totals": result["manifest"]["totals"], "generation_requests_attempted": 0}, indent=2))
        return 0
    except (ValueError, KeyError, OSError, yaml.YAMLError) as error:
        print("Inventory stopped: " + str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
