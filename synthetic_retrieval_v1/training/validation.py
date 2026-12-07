"""Portable, held-out real-issue retrieval validation.

The public validation API extracts only the fixed validation partition. Shared
private helpers also prepare separately marked final-evaluation bundles.
Reference edits provide approximate labels, never encoder text or training examples.
Loading and scoring require neither repository archives nor reference patches.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import ast
import io
import json
from pathlib import Path
import re
import shutil
import tempfile
import time

import numpy as np
import torch
import yaml

from .dataset import (DatasetIntegrityError, digest_field, json_object, jsonl,
                      relative_file, relative_name, require, sha256, text_field)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPLIT_PATH = Path(__file__).resolve().parents[1] / "configs/real_issue_split.yaml"
LABEL_POLICY = "reference_old_lines_innermost_v1"
QUALITY_STATUS = "approximate_reference_edit_labels_not_exhaustive_bug_locations"
VALIDATION_REPOSITORIES = frozenset(("fastapi/fastapi", "psf/requests", "encode/httpx"))


@dataclass(frozen=True)
class ValidationTask:
    instance_id: str
    repository: str
    base_commit: str
    query: str
    candidate_ids: tuple[str, ...]
    candidate_source_files: tuple[str, ...]
    candidate_vectors: np.ndarray
    positive_indices: tuple[int, ...]
    mapping_audit: dict
    input_sha256: dict
    candidate_vector_sha256: tuple[str, ...]


@dataclass(frozen=True)
class ValidationBundle:
    tasks: tuple[ValidationTask, ...]
    manifest_sha256: str
    split_sha256: str
    bundle_dir: Path | None = None


def _read_split(split_path: str | Path | None, *, partition: str = "validation") -> tuple[bytes, dict, dict[str, str]]:
    require(partition in ("validation", "familiar_evaluation", "unseen_evaluation"), "Unknown issue partition")
    allowed = frozenset(("Textualize/rich",)) if partition == "unseen_evaluation" else VALIDATION_REPOSITORIES
    path = Path(split_path) if split_path is not None else DEFAULT_SPLIT_PATH
    data = path.read_bytes()
    split = yaml.safe_load(data)
    require(isinstance(split, dict) and type(split.get("schema_version")) is int
            and split["schema_version"] == 1, "Unsupported real-issue split")
    partitions = split.get("partitions")
    require(isinstance(partitions, dict) and isinstance(partitions.get(partition), dict),
            "Missing fixed validation partition")
    expected = {}
    for repository, ids in partitions[partition].items():
        require(repository in allowed, "Excluded repository in validation split")
        require(isinstance(ids, list), "Validation task IDs must be a list")
        for task_id in ids:
            _task_id(task_id)
            require(task_id not in expected, "Duplicate validation task ID")
            expected[task_id] = repository
    require(bool(expected), "Empty validation partition")
    declared = split.get("expected_counts", {}).get(partition, len(expected))
    require(type(declared) is int and declared == len(expected), "Validation split count mismatch")
    for partition_name, repos in partitions.items():
        if partition_name == partition:
            continue
        require(isinstance(repos, dict), "Invalid split partition")
        other = [task_id for ids in repos.values() for task_id in ids]
        require(not set(other).intersection(expected), "Validation/final split overlap")
    relative_name(split.get("tasks_path"))
    digest_field(split.get("tasks_sha256"), "tasks_sha256")
    return data, split, expected


def _task_id(value: object) -> str:
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_]+", value) is not None,
            "Unsafe validation task ID")
    return value


def _commit(value: object) -> str:
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}", value) is not None,
            "Invalid snapshot commit")
    return value


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()


def _normal_vectors(raw: np.ndarray) -> np.ndarray:
    require(raw.ndim == 2 and raw.shape[0] > 0 and raw.shape[1] == 256
            and raw.dtype == np.dtype("float32"), "Expected nonempty float32 [candidates,256] bank")
    require(bool(np.isfinite(raw).all()), "Nonfinite validation vector")
    norms = np.linalg.norm(raw.astype(np.float64), axis=1, keepdims=True)
    require(bool(np.isfinite(norms).all()) and bool((norms > 0).all()), "Zero/invalid validation vector")
    result = (raw.astype(np.float64) / norms).astype(np.float32)
    result.flags.writeable = False
    return result


def _source_candidates(root: Path, task: dict) -> tuple[list[dict], np.ndarray, dict, dict]:
    # Builder-only imports: a transferred bundle does not need the generator or
    # source archives when it is loaded or scored on the training server.
    from ..generation.prepare_context import canonical_function, read_library

    repository = task["repo"]
    package = repository.rsplit("/", 1)[-1]
    task_id, commit = _task_id(task["instance_id"]), _commit(task["base_commit"])
    prefix = "data/gemma-4-developer-agent/files/"
    names = {"snapshot": prefix + f"snapshots/{task_id}.tgz",
             "graph": prefix + f"graphs/{package}_{commit}.json",
             "embeddings": prefix + f"embeddings/{package}_{commit}.npz"}
    paths = {kind: relative_file(root, name) for kind, name in names.items()}
    pinned = {names[kind]: sha256(path.read_bytes()) for kind, path in paths.items()}
    graph = json_object(paths["graph"].read_bytes(), "source graph")
    require(graph.get("graph", {}).get("repo_name") == package + "_" + commit,
            "Validation graph snapshot mismatch")
    nodes = graph.get("nodes")
    require(isinstance(nodes, list), "Invalid source graph nodes")
    graph_functions = {}
    seen = set()
    for node in nodes:
        require(isinstance(node, dict), "Invalid source graph node")
        symbol = text_field(node.get("id"), "graph node ID")
        require(symbol not in seen, "Duplicate source graph ID")
        seen.add(symbol)
        try:
            body = ast.parse(node["text"]).body
        except (KeyError, ValueError, SyntaxError, TypeError):
            continue
        if len(body) == 1 and isinstance(body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
            graph_functions[symbol] = body[0]
    units, definitions, _classes, warnings = read_library(paths["snapshot"], package)
    candidates, vectors, excluded = [], [], []
    # Keep all source definitions for audit mapping, including definitions
    # without an embedding. Otherwise missing positives would become invisible.
    all_definitions = []
    for symbol, values in sorted(definitions.items()):
        for definition in values:
            packet = definition.packet()
            all_definitions.append({"function_id": symbol, "source_file": packet["source_file"],
                                    "start_line": packet["start_line"], "end_line": packet["end_line"]})
    with np.load(paths["embeddings"], allow_pickle=False) as archive:
        require(len(archive.files) == len(set(archive.files)), "Duplicate source embedding key")
        for symbol, values in sorted(definitions.items()):
            reason = None
            if len(values) != 1:
                reason = "ambiguous_source_symbol"
            elif symbol not in graph_functions:
                reason = "no_function_graph_node"
            elif canonical_function(values[0].node) != canonical_function(graph_functions[symbol]):
                reason = "source_graph_mismatch"
            elif symbol not in archive.files:
                reason = "missing_embedding"
            if reason is not None:
                excluded.append({"function_id": symbol, "reason": reason})
                continue
            try:
                vector = archive[symbol]
                valid = (vector.shape == (256,) and vector.dtype == np.dtype("float32")
                         and bool(np.isfinite(vector).all())
                         and np.linalg.norm(vector.astype(np.float64)) > 0)
            except (ValueError, TypeError):
                valid = False
            if not valid:
                excluded.append({"function_id": symbol, "reason": "invalid_embedding"})
                continue
            packet = values[0].packet()
            candidates.append({"function_id": symbol, "source_file": packet["source_file"],
                               "start_line": packet["start_line"],
                               "definition_line": packet["definition_line"], "end_line": packet["end_line"],
                               "vector_sha256": sha256(vector.tobytes(order="C"))})
            vectors.append(vector.copy())
    require(bool(candidates), f"No valid source-function candidates: {task_id}")
    for kind, path in paths.items():
        require(sha256(path.read_bytes()) == pinned[names[kind]], "Validation source changed while preparing")
    audit = {"excluded_candidates": excluded, "parse_warnings": warnings,
             "library_python_files": len(units), "all_definitions": all_definitions}
    return candidates, np.stack(vectors).astype(np.float32), pinned, audit


def _map_patch(patch: str, candidates: list[dict], source_audit: dict) -> tuple[list[str], dict]:
    from evaluation.localization import HUNK, reference_locations

    # For an empty old range git names the line BEFORE the insertion, whereas
    # the legacy parser starts consuming at old_start. Shift only zero-context
    # insertion headers to preserve the actual two old source anchors.
    normalized_lines = []
    for line in patch.splitlines():
        match = HUNK.match(line)
        if match and match[2] == "0":
            line = line[:match.start(1)] + str(int(match[1]) + 1) + line[match.end(1):]
        normalized_lines.append(line)
    old_files, new_files, regions = reference_locations("\n".join(normalized_lines))
    definitions = source_audit["all_definitions"]
    candidate_ids = {row["function_id"] for row in candidates}
    mapped, audits = set(), []

    def owners(path: str, line: int) -> list[str]:
        matches = [row for row in definitions if row["source_file"] == path
                   and row["start_line"] <= line <= row["end_line"]]
        if not matches:
            return []
        smallest = min(row["end_line"] - row["start_line"] for row in matches)
        return sorted({row["function_id"] for row in matches
                       if row["end_line"] - row["start_line"] == smallest})

    for region in regions:
        path = region["file"]
        item = dict(region)
        local, unmapped = set(), []
        if not path.endswith(".py") or not any(row["source_file"] == path for row in definitions):
            item.update(function_ids=[], reason="outside_indexed_package_functions")
            audits.append(item)
            continue
        if region["kind"] == "insertion_boundary":
            left, right = owners(path, region["start_line"]), owners(path, region["end_line"])
            # A single existing function must own both sides. Inserting a new
            # function between definitions has no existing positive candidate.
            if (region["start_line"] != region["end_line"] and len(left) == len(right) == 1
                    and left == right):
                local.add(left[0])
            else:
                unmapped.append("ambiguous_or_module_level_insertion_boundary")
        else:
            for line in range(region["start_line"], region["end_line"] + 1):
                matches = owners(path, line)
                if len(matches) == 1:
                    local.add(matches[0])
                else:
                    unmapped.append(f"line_{line}:no_unique_enclosing_function")
        item["function_ids"] = sorted(local)
        item["unmapped_reasons"] = unmapped
        item["functions_without_candidate"] = sorted(local - candidate_ids)
        mapped.update(local & candidate_ids)
        audits.append(item)
    audit = {"label_policy": LABEL_POLICY, "reference_old_files": old_files,
             "new_files_without_old_targets": new_files, "regions": audits,
             "excluded_candidates": source_audit["excluded_candidates"],
             "parse_warnings": source_audit["parse_warnings"],
             "library_python_files": source_audit["library_python_files"],
             "positive_function_ids": sorted(mapped),
             "note": "Approximate edit-derived positives; not exhaustive relevance or verified bug causes."}
    return sorted(mapped), audit


def build_validation_bundle(output_dir: str | Path, *, project_root: str | Path = PROJECT_ROOT,
                            split_path: str | Path | None = None) -> Path:
    """Prepare the fixed validation partition only; never final-evaluation tasks."""
    return _build_issue_bundle(output_dir, project_root=project_root, split_path=split_path,
                               partition="validation")


def load_validation_bundle(bundle_dir: str | Path, *, split_path: str | Path | None = None) -> ValidationBundle:
    """Load only the fixed validation bundle used for checkpoint selection."""
    return _load_issue_bundle(bundle_dir, split_path=split_path, partition="validation")


def _build_issue_bundle(output_dir: str | Path, *, project_root: str | Path = PROJECT_ROOT,
                        split_path: str | Path | None = None, partition: str) -> Path:
    """Prepare one fixed issue partition and portable snapshot candidate banks.

    No model is loaded or scored; no snapshot code is executed. The destination
    must be new and is atomically published only after the bundle verifies.
    """
    root, output = Path(project_root).resolve(), Path(output_dir).absolute()
    require(not output.exists() and not output.is_symlink(), "Validation output already exists")
    split_bytes, split, expected = _read_split(split_path, partition=partition)
    row_file = "validation.jsonl" if partition == "validation" else "evaluation.jsonl"
    bundle_kind = "synthetic_retrieval_validation_bundle" if partition == "validation" else "synthetic_retrieval_evaluation_bundle"
    tasks_path = relative_file(root, split["tasks_path"])
    require(not output.resolve().is_relative_to(tasks_path.parent),
            "Validation output overlaps original task/source artifacts")
    task_bytes = tasks_path.read_bytes()
    require(sha256(task_bytes) == split["tasks_sha256"], "Real-task file hash differs from fixed split")
    selected, seen = {}, set()
    for line_number, line in enumerate(task_bytes.splitlines(), 1):
        require(bool(line.strip()), "Blank task JSONL row")
        row = json_object(line, f"tasks:{line_number}")
        task_id = text_field(row.get("instance_id"), "task ID")
        require(task_id not in seen, "Duplicate real-task ID")
        seen.add(task_id)
        if task_id in expected:
            require(row.get("repo") == expected[task_id], "Validation task repository mismatch")
            selected[task_id] = row
    require(set(selected) == set(expected), "Fixed validation tasks are missing")
    payloads, rows = {"split.yaml": split_bytes}, []
    for task_id in sorted(selected):
        task = selected[task_id]
        query = text_field(task.get("problem_statement"), "validation problem_statement")
        patch = text_field(task.get("patch"), "validation reference patch")
        candidates, raw_vectors, inputs, source_audit = _source_candidates(root, task)
        positives, audit = _map_patch(patch, candidates, source_audit)
        vector_file = f"vectors/{task_id}.npy"
        stream = io.BytesIO()
        np.save(stream, raw_vectors, allow_pickle=False)
        payloads[vector_file] = stream.getvalue()
        inputs[split["tasks_path"]] = sha256(task_bytes)
        rows.append({"instance_id": task_id, "repository": task["repo"], "base_commit": task["base_commit"],
                     "query": query, "candidates": candidates, "positive_function_ids": positives,
                     "mapping_audit": audit, "input_sha256": inputs, "vector_file": vector_file})
    # Only selected report text is copied; hints and patch contents stay outside.
    # Validation and each final-evaluation group are published separately.
    payloads[row_file] = b"".join(_json_bytes(row) for row in rows)
    manifest = {"schema_version": 1, "kind": bundle_kind,
                "created_at": datetime.now(timezone.utc).isoformat(), "task_count": len(rows),
                "split_sha256": sha256(split_bytes), "label_policy": LABEL_POLICY,
                "quality_status": QUALITY_STATUS, "query_encoder_input_field": "query",
                "files": {name: sha256(data) for name, data in sorted(payloads.items())}}
    if partition != "validation":
        manifest["partition"] = partition
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent))
    try:
        for name, data in payloads.items():
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        (staging / "manifest.json").write_bytes(_json_bytes(manifest))
        _load_issue_bundle(staging, split_path=split_path, partition=partition)
        from .freeze_dataset import _publish_bundle
        _publish_bundle(staging, output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return output


def _load_issue_bundle(bundle_dir: str | Path, *, split_path: str | Path | None = None,
                       partition: str) -> ValidationBundle:
    """Read-only integrity verification against the local fixed split manifest."""
    root = Path(bundle_dir).resolve()
    try:
        split_bytes, split, expected = _read_split(split_path, partition=partition)
        row_file = "validation.jsonl" if partition == "validation" else "evaluation.jsonl"
        bundle_kind = "synthetic_retrieval_validation_bundle" if partition == "validation" else "synthetic_retrieval_evaluation_bundle"
        manifest_bytes = relative_file(root, "manifest.json").read_bytes()
        manifest = json_object(manifest_bytes, "validation manifest")
        require(type(manifest.get("schema_version")) is int and manifest["schema_version"] == 1
                and manifest.get("kind") == bundle_kind, "Unsupported validation bundle")
        if partition != "validation":
            require(manifest.get("partition") == partition, "Evaluation partition mismatch")
        require(manifest.get("label_policy") == LABEL_POLICY
                and manifest.get("quality_status") == QUALITY_STATUS
                and manifest.get("query_encoder_input_field") == "query", "Unexpected validation policy")
        require(manifest.get("split_sha256") == sha256(split_bytes), "Validation split hash mismatch")
        require(type(manifest.get("task_count")) is int and manifest["task_count"] == len(expected),
                "Validation task count mismatch")
        files = manifest.get("files")
        require(isinstance(files, dict) and set(files) == {"split.yaml", row_file}
                | {f"vectors/{task_id}.npy" for task_id in expected}, "Unexpected/incomplete validation files")
        payloads = {}
        for name, digest in files.items():
            digest_field(digest, name)
            data = relative_file(root, name).read_bytes()
            require(sha256(data) == digest, f"Validation file hash mismatch: {name}")
            payloads[name] = data
        require(payloads["split.yaml"] == split_bytes, "Bundled validation split differs from local split")
        rows = jsonl(payloads[row_file], row_file)
        require(len(rows) == len(expected), "Validation row count mismatch")
        tasks, seen = [], set()
        for row in rows:
            task_id = _task_id(row.get("instance_id"))
            require(task_id in expected and task_id not in seen, "Unexpected/duplicate validation task")
            seen.add(task_id)
            require(row.get("repository") == expected[task_id], "Validation row repository mismatch")
            commit = _commit(row.get("base_commit"))
            query = text_field(row.get("query"), "validation query")
            require(set(row) == {"instance_id", "repository", "base_commit", "query", "candidates",
                                 "positive_function_ids", "mapping_audit", "input_sha256", "vector_file"},
                    "Unexpected validation fields")
            candidates = row.get("candidates")
            require(isinstance(candidates, list) and bool(candidates), "Empty validation candidate bank")
            ids, source_files, hashes = [], [], []
            for candidate in candidates:
                require(isinstance(candidate, dict), "Invalid validation candidate")
                require(set(candidate) == {"function_id", "source_file", "start_line", "definition_line",
                                            "end_line", "vector_sha256"}, "Unexpected candidate fields")
                ids.append(text_field(candidate.get("function_id"), "candidate function ID"))
                package = row["repository"].rsplit("/", 1)[-1]
                require(ids[-1].startswith(package + "."), "Candidate belongs to another package")
                path = relative_name(candidate.get("source_file"))
                require(path.endswith(".py") and (path.startswith(package + "/")
                        or path.startswith("src/" + package + "/")), "Candidate outside package source")
                source_files.append(path)
                start, definition, end = (candidate.get(key) for key in ("start_line", "definition_line", "end_line"))
                require(all(type(value) is int for value in (start, definition, end))
                        and 1 <= start <= definition <= end, "Invalid candidate source range")
                hashes.append(digest_field(candidate.get("vector_sha256"), "candidate vector"))
            require(ids == sorted(set(ids)), "Candidate IDs must be unique lexicographic order")
            vector_file = row.get("vector_file")
            require(vector_file == f"vectors/{task_id}.npy", "Candidate bank task mismatch")
            stream = io.BytesIO(payloads[vector_file])
            raw = np.load(stream, allow_pickle=False)
            require(isinstance(raw, np.ndarray) and raw.shape == (len(ids), 256)
                    and raw.dtype == np.dtype("float32"), "Candidate vector bank shape/dtype mismatch")
            require(stream.tell() == len(payloads[vector_file]), "Trailing candidate bank content")
            require(all(sha256(vector.tobytes(order="C")) == digest for vector, digest in zip(raw, hashes)),
                    "Raw validation vector hash mismatch")
            vectors = _normal_vectors(raw)
            positives = row.get("positive_function_ids")
            require(isinstance(positives, list) and all(isinstance(value, str) for value in positives)
                    and positives == sorted(set(positives)) and set(positives).issubset(ids),
                    "Invalid validation positive IDs")
            audit = row.get("mapping_audit")
            require(isinstance(audit, dict) and audit.get("label_policy") == LABEL_POLICY
                    and audit.get("positive_function_ids") == positives, "Validation mapping audit mismatch")
            inputs = row.get("input_sha256")
            prefix = "data/gemma-4-developer-agent/files/"
            required_inputs = {split["tasks_path"], prefix + f"snapshots/{task_id}.tgz",
                               prefix + f"graphs/{package}_{commit}.json",
                               prefix + f"embeddings/{package}_{commit}.npz"}
            require(isinstance(inputs, dict) and set(inputs) == required_inputs, "Validation input identity mismatch")
            for name, digest in inputs.items():
                relative_name(name)
                digest_field(digest, "validation input")
            require(inputs[split["tasks_path"]] == split["tasks_sha256"], "Validation task provenance mismatch")
            tasks.append(ValidationTask(task_id, row["repository"], commit, query, tuple(ids), tuple(source_files),
                                        vectors, tuple(ids.index(value) for value in positives), audit, inputs, tuple(hashes)))
        require(seen == set(expected), "Missing validation tasks")
        return ValidationBundle(tuple(tasks), sha256(manifest_bytes), sha256(split_bytes), root)
    except DatasetIntegrityError:
        raise
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        raise DatasetIntegrityError(f"Invalid validation bundle: {error}") from error


def evaluate_retrieval(model, batcher, bundle: ValidationBundle, *, batch_size: int = 8,
                       ks: tuple[int, ...] = (1, 5, 10)) -> dict:
    """Evaluate unmasked cosine retrieval without gradients or label leakage.

    Missing mapped positives score zero in the all-task metrics. Covered-only
    metrics and source mapping coverage are separate, explicit quantities.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Validation batch_size must be a positive integer")
    if not isinstance(ks, (tuple, list)) or not ks or any(type(k) is not int or k < 1 for k in ks):
        raise ValueError("Validation ks must contain positive integers")
    if len(set(ks)) != len(ks):
        raise ValueError("Validation ks must be unique")
    if not isinstance(bundle, ValidationBundle) or not bundle.tasks:
        raise ValueError("Validation requires a nonempty verified bundle")
    mapped_count = sum(bool(task.positive_indices) for task in bundle.tasks)
    if not mapped_count:
        raise ValueError("Validation has zero mapped positive coverage; checkpoint selection is unavailable")
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    was_training = model.training
    rows, encoding_seconds, tokenization_seconds, search_seconds = [], 0.0, 0.0, 0.0
    model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, len(bundle.tasks), batch_size):
                tasks = bundle.tasks[start:start + batch_size]
                tokenization_started = time.perf_counter()
                batch = batcher.encode_queries([task.query for task in tasks])
                tokenization_seconds += time.perf_counter() - tokenization_started
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                started = time.perf_counter()
                encoded = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device))
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                encoding_seconds += time.perf_counter() - started
                if (not isinstance(encoded, torch.Tensor) or not encoded.is_floating_point()
                        or encoded.shape != (len(tasks), 256)
                        or not bool(torch.isfinite(encoded).all())):
                    raise ValueError("Validation encoder returned invalid query vectors")
                query_vectors = encoded.detach().float().cpu().numpy().astype(np.float64)
                norms = np.linalg.norm(query_vectors, axis=1, keepdims=True)
                if not np.isfinite(norms).all() or not (norms > 0).all():
                    raise ValueError("Validation encoder returned zero/invalid query vectors")
                query_vectors /= norms
                for index, (task, query_vector) in enumerate(zip(tasks, query_vectors)):
                    search_started = time.perf_counter()
                    scores = task.candidate_vectors.astype(np.float64) @ query_vector
                    # Candidate IDs are canonical lexical order in verified
                    # bundles; explicit lexical keys also make fixture ties safe.
                    order = np.lexsort((np.asarray(task.candidate_ids), -scores))
                    search_seconds += time.perf_counter() - search_started
                    ranks = {int(candidate): rank + 1 for rank, candidate in enumerate(order)}
                    positive_ranks = sorted(ranks[positive] for positive in task.positive_indices)
                    first = positive_ranks[0] if positive_ranks else None
                    truncation = {key: int(batch[key][index]) for key in
                                  ("original_lengths", "retained_lengths", "dropped_tokens")}
                    truncation["truncated"] = bool(batch["truncated"][index])
                    rows.append({"instance_id": task.instance_id, "repository": task.repository,
                                 "base_commit": task.base_commit, "candidate_count": len(task.candidate_ids),
                                 "positive_function_ids": [task.candidate_ids[i] for i in task.positive_indices],
                                 "positive_ranks": positive_ranks, "first_positive_rank": first,
                                 "reciprocal_rank": 1.0 / first if first else 0.0,
                                 "hit_at_k": {str(k): float(any(rank <= k for rank in positive_ranks)) for k in ks},
                                 "recall_at_k": {str(k): sum(rank <= k for rank in positive_ranks) / len(positive_ranks)
                                                 if positive_ranks else 0.0 for k in ks},
                                 "top_function_ids": [task.candidate_ids[int(i)] for i in order[:max(ks)]],
                                 "mapping_audit": task.mapping_audit, "truncation": truncation})
    finally:
        model.train(was_training)
    count = len(rows)
    mrr = sum(row["reciprocal_rank"] for row in rows)
    result = {"selection_metric": "mrr_all", "selection_score": mrr / count,
              "task_count": count, "mapped_task_count": mapped_count, "coverage": mapped_count / count,
              "mrr_all": mrr / count, "mrr_covered": mrr / mapped_count,
              "hit_at_k": {str(k): sum(row["hit_at_k"][str(k)] for row in rows) / count for k in ks},
              "recall_at_k": {str(k): sum(row["recall_at_k"][str(k)] for row in rows) / count for k in ks},
              "hit_at_k_covered": {str(k): sum(row["hit_at_k"][str(k)] for row in rows) / mapped_count for k in ks},
              "recall_at_k_covered": {str(k): sum(row["recall_at_k"][str(k)] for row in rows) / mapped_count for k in ks},
              "truncation": {"query_count": count, "truncated_queries": sum(row["truncation"]["truncated"] for row in rows),
                             "original_tokens": sum(row["truncation"]["original_lengths"] for row in rows),
                             "retained_tokens": sum(row["truncation"]["retained_lengths"] for row in rows),
                             "dropped_tokens": sum(row["truncation"]["dropped_tokens"] for row in rows)},
              "query_encode_wall_seconds": encoding_seconds, "tokenization_wall_seconds": tokenization_seconds,
              "search_wall_seconds": search_seconds, "per_task": rows,
              "label_policy": LABEL_POLICY, "quality_status": QUALITY_STATUS,
              "validation_manifest_sha256": bundle.manifest_sha256, "split_sha256": bundle.split_sha256,
              "tie_breaking": "descending cosine, then lexicographic function ID"}
    return result
