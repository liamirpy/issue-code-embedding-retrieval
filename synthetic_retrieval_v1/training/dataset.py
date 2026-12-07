"""Verified, portable query/vector inputs; no tokenization or model loading.

Only a completed export frozen by ``training.freeze_dataset`` is accepted.
Freezing preserves automatic quality decisions; it does not certify semantics.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
from collections.abc import Sequence
import re
import unicodedata
import zipfile

import numpy as np


QUALITY_STATUS = "provisional_automatic_acceptances; not human-curated or a verified-bug dataset"
ALLOWED_REPOSITORIES = frozenset(("fastapi/fastapi", "psf/requests", "encode/httpx"))
QUERY_TYPES = frozenset(("functional", "edge_case", "hypothetical_troubleshooting"))
REQUIRED_FILES = frozenset(("training.jsonl", "inventory.jsonl", "source_export.json",
                            "source_batch.json", "source_progress.json"))


class DatasetIntegrityError(ValueError):
    """A frozen dataset or its provenance is inconsistent."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise DatasetIntegrityError(message)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def text_field(value: object, name: str) -> str:
    require(isinstance(value, str) and bool(value.strip()), f"Missing/non-text {name}")
    return value


def digest_field(value: object, name: str) -> str:
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
            f"Invalid SHA256: {name}")
    return value


def object_field(value: object, name: str) -> dict:
    require(isinstance(value, dict), f"Expected object: {name}")
    return value


def relative_name(name: str) -> str:
    text_field(name, "relative path")
    path = PurePosixPath(name)
    require(not path.is_absolute() and ".." not in path.parts and "\\" not in name
            and str(path) == name and name != ".", f"Unsafe relative path: {name}")
    return name


def relative_file(root: Path, name: str) -> Path:
    """Reject absolute/traversal paths and symlinks escaping the bundle/root."""
    relative_name(name)
    result = (root / name).resolve()
    require(result.is_relative_to(root.resolve()), f"Path escapes root: {name}")
    require(result.is_file(), f"Missing file: {name}")
    return result


def json_object(data: bytes, name: str) -> dict:
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"Duplicate JSON key in {name}: {key}")
            result[key] = value
        return result
    def invalid_constant(value):
        raise DatasetIntegrityError(f"Nonstandard JSON value in {name}: {value}")
    value = json.loads(data, object_pairs_hook=unique_pairs, parse_constant=invalid_constant)
    require(isinstance(value, dict), f"Expected JSON object: {name}")
    return value


def jsonl(data: bytes, name: str) -> list[dict]:
    rows = []
    for line_number, line in enumerate(data.splitlines(), 1):
        require(bool(line.strip()), f"Blank JSONL row: {name}:{line_number}")
        rows.append(json_object(line, f"{name}:{line_number}"))
    require(bool(rows), f"Empty dataset file: {name}")
    return rows


def completed_batch(batch: dict, progress: dict) -> None:
    require(type(batch.get("schema_version")) is int and batch["schema_version"] == 1,
            "Unsupported source batch schema")
    jobs = batch["jobs"]
    require(isinstance(jobs, list) and bool(jobs), "Batch has no planned jobs")
    require(progress.get("batch_id") == batch["batch_id"], "Progress batch identity mismatch")
    require(progress.get("status") == "complete", "Generation batch is not complete")
    for field, expected in (("planned_jobs", len(jobs)), ("completed_jobs", len(jobs)), ("remaining_jobs", 0)):
        require(type(progress.get(field)) is int and progress[field] == expected,
                f"Incomplete/inconsistent batch count: {field}")


def review_groups(value: object) -> tuple[str, ...]:
    require(isinstance(value, list), "Invalid code review groups")
    groups = tuple(text_field(group, "review group ID") for group in value)
    require(len(set(groups)) == len(groups), "Repeated code review group ID")
    return groups


@dataclass(frozen=True)
class TargetIdentity:
    inventory_entry_id: str
    repository: str
    snapshot_task_id: str
    base_commit: str
    function_id: str
    embedding_path: str
    embedding_key: str
    vector_sha256: str
    code_review_group_ids: tuple[str, ...]


@dataclass(frozen=True)
class QuerySample:
    sample_id: str
    query_type: str
    query: str
    target_index: int
    inventory_entry_id: str
    run_record: str


class FrozenQueryDataset(Sequence):
    """Eagerly verify all candidates and associations before exposing any query.

    Candidate order is frozen inventory order. Distinct identities and clone
    groups remain distinct; this class makes no negative-sampling decisions.
    ``__getitem__`` returns only query text plus labels/IDs for a later collator.
    """

    def __init__(self, bundle_dir: str | Path):
        self.bundle_dir = Path(bundle_dir).resolve()
        try:
            self._load()
        except DatasetIntegrityError:
            raise
        except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile) as error:
            raise DatasetIntegrityError(f"Invalid training bundle: {error}") from error

    def _load(self) -> None:
        manifest = json_object(relative_file(self.bundle_dir, "manifest.json").read_bytes(), "manifest.json")
        require(type(manifest.get("schema_version")) is int and manifest["schema_version"] == 1 and
                manifest.get("kind") == "synthetic_retrieval_training_bundle", "Not a supported frozen training bundle")
        require(manifest.get("quality_status") == QUALITY_STATUS, "Unexpected dataset quality status")
        files = object_field(manifest["files"], "file manifest")
        embedding_files = object_field(manifest["embedding_files"], "embedding files")
        require(bool(embedding_files), "Empty embedding manifest")
        for logical, local in embedding_files.items():
            relative_name(logical)
            relative_name(local)
            require(local.startswith("embeddings/"), "Embedding file outside embeddings directory")
        require(len(set(embedding_files.values())) == len(embedding_files), "Aliased embedding files")
        require(set(files) == REQUIRED_FILES | set(embedding_files.values()), "Incomplete/unexpected bundle files")
        # Validate bytes once, then parse those same bytes (no hash/read race).
        payloads = {}
        for name, expected in files.items():
            digest_field(expected, name)
            data = relative_file(self.bundle_dir, name).read_bytes()
            require(sha256(data) == expected, f"File hash mismatch: {name}")
            payloads[name] = data
        batch = json_object(payloads["source_batch.json"], "source_batch.json")
        progress = json_object(payloads["source_progress.json"], "source_progress.json")
        export = json_object(payloads["source_export.json"], "source_export.json")
        completed_batch(batch, progress)
        require(type(export.get("schema_version")) is int and export["schema_version"] == 1,
                "Unsupported source export schema")
        require(export.get("batch_id") == batch["batch_id"], "Export batch identity mismatch")
        require(export.get("query_encoder_input_field") == "query" and
                export.get("quality_status") == QUALITY_STATUS, "Unexpected source export policy")
        require(files["inventory.jsonl"] == batch["inventory_sha256"], "Inventory differs from original batch")
        require(files["training.jsonl"] == object_field(export["file_sha256"], "export hashes")["training.jsonl"],
                "Training export differs from source")
        inventory = jsonl(payloads["inventory.jsonl"], "inventory.jsonl")
        rows = jsonl(payloads["training.jsonl"], "training.jsonl")
        require(type(manifest.get("candidate_functions")) is int and
                manifest["candidate_functions"] == len(inventory), "Candidate count mismatch")
        require(type(batch.get("function_count")) is int and batch["function_count"] == len(inventory),
                "Source candidate count mismatch")
        require(type(manifest.get("training_rows")) is int and
                type(export.get("training_rows")) is int and
                manifest["training_rows"] == export["training_rows"] == len(rows), "Training row count mismatch")
        used_paths, targets, vectors, indices = set(), [], [], {}
        with _Archives(payloads, embedding_files, batch) as archives:
            seen_identities = set()
            for entry in inventory:
                target = _target(entry)
                require(target.inventory_entry_id not in indices, "Duplicate inventory entry ID")
                identity = (target.repository, target.snapshot_task_id, target.base_commit,
                            target.function_id, target.embedding_path, target.embedding_key)
                require(identity not in seen_identities, "Duplicate target identity")
                seen_identities.add(identity)
                require(target.embedding_path in archives.files, "Inventory embedding is not bundled")
                used_paths.add(target.embedding_path)
                archive = archives.files[target.embedding_path]
                require(target.embedding_key in archive.files, f"Missing NPZ key: {target.embedding_key}")
                vector = archive[target.embedding_key]
                require(vector.shape == (256,) and vector.dtype == np.dtype("float32"),
                        f"Expected float32 (256,) vector: {target.function_id}")
                require(sha256(vector.tobytes(order="C")) == target.vector_sha256,
                        f"Vector hash mismatch: {target.function_id}")
                require(bool(np.isfinite(vector).all()), f"Nonfinite vector: {target.function_id}")
                norm = np.linalg.norm(vector.astype(np.float64))
                require(bool(np.isfinite(norm)) and norm > 0, f"Zero/invalid vector: {target.function_id}")
                vectors.append((vector.astype(np.float64) / norm).astype(np.float32))
                indices[target.inventory_entry_id] = len(targets)
                targets.append(target)
        require(used_paths == set(embedding_files), "Unreferenced embedding files")
        samples, sample_ids, queries = [], set(), set()
        for row in rows:
            sample_id = text_field(row["sample_id"], "sample_id")
            query = text_field(row["query"], "query")
            query_type = text_field(row["query_type"], "query_type")
            normalized = " ".join(unicodedata.normalize("NFKC", query).casefold().split())
            require(sample_id not in sample_ids, "Duplicate sample ID")
            require(normalized not in queries, "Duplicate/ambiguous normalized query")
            require(query_type in QUERY_TYPES, "Unknown query type")
            entry_id = text_field(row["inventory_entry_id"], "inventory_entry_id")
            require(entry_id in indices, f"Unknown inventory entry: {entry_id}")
            target_index = indices[entry_id]
            target = targets[target_index]
            for field in ("repository", "snapshot_task_id", "base_commit", "function_id", "vector_sha256"):
                require(row.get(field) == getattr(target, field), f"Row/inventory mismatch: {field}")
            embedding = object_field(row["embedding"], "row embedding")
            require(embedding.get("path") == target.embedding_path and embedding.get("key") == target.embedding_key
                    and type(embedding.get("dimension")) is int and embedding["dimension"] == 256
                    and embedding.get("dtype") == "float32", "Row/inventory embedding mismatch")
            require(review_groups(row["code_review_group_ids"]) == target.code_review_group_ids,
                    "Row/inventory review groups mismatch")
            samples.append(QuerySample(sample_id, query_type, query, target_index, entry_id,
                                       text_field(row["run_record"], "run_record")))
            sample_ids.add(sample_id)
            queries.add(normalized)
        self.targets = tuple(targets)
        self.samples = tuple(samples)
        # A bytes-backed array cannot be made writable by a caller.
        self.candidate_vectors = np.frombuffer(np.stack(vectors).tobytes(), dtype=np.float32).reshape(-1, 256)
        self.quality_status = QUALITY_STATUS

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        sample = self.samples[index]
        return {"query": sample.query, "sample_id": sample.sample_id, "query_type": sample.query_type,
                "target_index": sample.target_index,
                "target_vector": self.candidate_vectors[sample.target_index].copy()}


def _target(entry: dict) -> TargetIdentity:
    require(type(entry.get("schema_version")) is int and entry["schema_version"] == 1,
            "Unsupported inventory entry schema")
    fields = [text_field(entry[name], name) for name in
              ("entry_id", "repository", "snapshot_task_id", "base_commit", "function_id")]
    entry_id, repository, snapshot, commit, function_id = fields
    require(repository in ALLOWED_REPOSITORIES, f"Repository outside synthetic training pool: {repository}")
    require(re.fullmatch(r"[0-9a-f]{40}", commit) is not None, "Invalid base commit")
    require(snapshot.startswith(repository.split("/")[-1] + "_"), "Snapshot/repository mismatch")
    embedding = object_field(entry["embedding"], "inventory embedding")
    path = relative_name(embedding["path"])
    require(PurePosixPath(path).name == f"{repository.split('/')[-1]}_{commit}.npz", "Embedding/repository commit mismatch")
    require(embedding.get("key") == function_id and embedding.get("shape") == [256]
            and embedding.get("dtype") == "float32", "Invalid inventory embedding identity")
    require(entry.get("source_graph_ast_matches") is True, "Inventory source identity was not verified")
    deduplication = object_field(entry["deduplication"], "inventory deduplication")
    require(deduplication.get("automatic_code_merge") is False, "Unexpected code merge policy")
    return TargetIdentity(entry_id, repository, snapshot, commit, function_id, path, function_id,
                          digest_field(embedding["vector_sha256"], "vector"),
                          review_groups(deduplication["code_review_group_ids"]))


class _Archives:
    """Close every NPZ even if opening or checking a later file fails."""

    def __init__(self, payloads, embedding_files, batch):
        self.files = {}
        try:
            for logical, local in embedding_files.items():
                require(sha256(payloads[local]) == object_field(batch["input_sha256"], "pinned inputs").get(logical),
                        f"NPZ differs from pinned batch input: {logical}")
                archive = np.load(io.BytesIO(payloads[local]), allow_pickle=False)
                require(isinstance(archive, np.lib.npyio.NpzFile), "Expected NPZ archive")
                self.files[logical] = archive
                require(len(set(archive.files)) == len(archive.files), "Duplicate NPZ member keys")
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for archive in self.files.values():
            archive.close()
