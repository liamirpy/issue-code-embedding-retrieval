"""Resumable inventory-wide generation using the existing three query pipelines.

Default invocation is an offline preview. Only --execute contacts the configured
Gemma server. Source repositories are parsed, never imported or executed.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
from datetime import datetime, timezone
import fcntl
from importlib.metadata import version
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import unicodedata
from typing import Any

import yaml

from synthetic_retrieval_v1.generation.generate_functional import make_sample, save_json
from synthetic_retrieval_v1.generation.inventory_source import load_inventory, expanded_source_config
from synthetic_retrieval_v1.generation.model_client import execution_settings, request_json
from synthetic_retrieval_v1.generation.prepare_context import sha256_file


ROOT = Path(__file__).resolve().parents[2]
APPROACH = ROOT / "synthetic_retrieval_v1"
DEFAULT_INVENTORY = APPROACH / "inventories/20261023T105224Z_inventory_7a5088e7/inventory.jsonl"
DEFAULT_BATCH = APPROACH / "results/generation_batches/full_inventory_v1"
MODES = (
    ("functional", "functional", "functional_v3.yaml", "generate_functional"),
    ("edge_case", "edge_case", "edge_case_v4.yaml", "generate_edge_case"),
    ("troubleshooting", "hypothetical_troubleshooting", "troubleshooting_v2.yaml", "generate_troubleshooting"),
)
TERMINAL = {"completed", "failed"}
DECISIONS = {"ACCEPT_GROUNDED", "REVIEW_AMBIGUOUS", "REJECT_UNSUPPORTED", "INSUFFICIENT_EVIDENCE", "ERROR"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def relative(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT))


def runtime() -> dict[str, str]:
    return {"python": sys.version, **{key: version(key) for key in ("numpy", "pydantic", "PyYAML")}}


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    atomic_text(path, "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))


def protected_files() -> dict[str, str]:
    files = [p for folder in ("generation", "verification", "prompts")
             for p in (APPROACH / folder).iterdir() if p.suffix in {".py", ".md"}]
    files.extend(APPROACH / "configs" / mode[2] for mode in MODES)
    files.append(APPROACH / "generate_dataset.sh")
    return {relative(p): sha256_file(p) for p in sorted(files)}


def plan_jobs(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"job_id": f"{index:04d}_{mode}", "entry_id": entry["entry_id"],
             "function_id": entry["function_id"], "mode": mode, "query_type": query_type}
            for index, entry in enumerate(entries, 1) for mode, query_type, _, _ in MODES]


def batch_data_dir(batch_dir: Path) -> Path:
    return APPROACH / "data/generation_batches" / batch_dir.name


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def verify_hashes(expected: dict[str, str]) -> None:
    for name, digest in expected.items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"Pinned batch input changed or disappeared: {name}. Use a new --batch-dir for a new protocol.")


def initialize(batch_dir: Path, loaded: dict[str, Any]) -> dict[str, Any]:
    manifest_path = batch_dir / "batch.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest["inventory_sha256"] != loaded["inventory_sha256"] or manifest["jobs"] != plan_jobs(loaded["entries"]):
            raise ValueError("This batch belongs to a different inventory; choose a new --batch-dir")
        if manifest["runtime"] != runtime():
            raise ValueError("Python or dependency versions changed; choose a new --batch-dir")
        for key in ("input_sha256", "protocol_sha256", "batch_config_sha256"):
            verify_hashes(manifest[key])
        if manifest["protocol_sha256"] != protected_files():
            raise ValueError("Generation protocol files changed; choose a new --batch-dir")
        return manifest
    # Recover initialization interrupted before batch.json was atomically saved.
    # Existing jobs/data without a manifest are never silently overwritten.
    if (batch_dir / "jobs").exists() or (batch_dir / "runs").exists() or batch_data_dir(batch_dir).exists():
        raise ValueError("Batch outputs exist without batch.json; choose a new --batch-dir")
    configs = batch_dir / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    source_path = configs / "source.yaml"
    source = expanded_source_config(loaded, source_path, ROOT)
    atomic_text(source_path, yaml.safe_dump(source, sort_keys=False))
    for mode, _, filename, _ in MODES:
        config = yaml.safe_load((APPROACH / "configs" / filename).read_text())
        config["project_root_from_config_directory"] = os.path.relpath(ROOT, configs)
        config["pilot_config"] = relative(source_path)
        atomic_text(configs / f"{mode}.yaml", yaml.safe_dump(config, sort_keys=False))
    manifest = {
        "schema_version": 1, "batch_id": batch_dir.name, "created_at": now(),
        "inventory_path": loaded["inventory_path"], "inventory_sha256": loaded["inventory_sha256"],
        "input_sha256": loaded["input_sha256"], "protocol_sha256": protected_files(),
        "batch_config_sha256": {relative(p): sha256_file(p) for p in sorted(configs.glob("*.yaml"))},
        "runtime": runtime(), "function_count": len(loaded["entries"]),
        "jobs": plan_jobs(loaded["entries"]), "data_directory": relative(batch_data_dir(batch_dir)),
        "policy": {"concurrency": 1, "stage_retries": 0, "query_types_per_function": 3,
                   "interrupted_or_service_blocked_attempts": "Restart only on next invocation; preserve all prior attempts.",
                   "terminal_rejections_and_model_errors": "Do not retry on resume.",
                   "context_review": "Inventory/source identity checked automatically; not a manual review of every context.",
                   "quality": "Automatic acceptances are provisional; semantic correctness and unique relevance are not certified.",
                   "clone_groups": "Keep distinct labels and record original review groups; no code-only merge."},
    }
    save_json(manifest_path, manifest)
    return manifest


def job_config(batch_dir: Path, job: dict[str, Any], attempt: int) -> tuple[Path, Path, Path]:
    config = yaml.safe_load((batch_dir / "configs" / f"{job['mode']}.yaml").read_text())
    attempt_name = f"attempt_{attempt:03d}"
    run_root = batch_dir / "runs" / job["job_id"] / attempt_name
    data_root = batch_data_dir(batch_dir) / "runs" / job["job_id"] / attempt_name
    config_path = batch_dir / "configs/jobs" / job["job_id"] / f"{attempt_name}.yaml"
    config["project_root_from_config_directory"] = os.path.relpath(ROOT, config_path.parent)
    config["results_root"], config["dataset_root"] = relative(run_root), relative(data_root)
    config["default_function"] = job["function_id"]
    if config_path.exists():
        # A process can stop after writing this file but before checkpointing
        # the attempt. Reuse that reservation only if no generation began.
        if yaml.safe_load(config_path.read_text()) != config or run_root.exists() or data_root.exists():
            raise ValueError(f"Uncheckpointed attempt has conflicting inputs or outputs: {config_path}")
    else:
        atomic_text(config_path, yaml.safe_dump(config, sort_keys=False))
    return config_path, run_root, data_root


def recover_result(job: dict[str, Any], attempt: dict[str, Any], entry: dict[str, Any],
                   manifest: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Only a complete final record is recoverable; partial outputs stay intact."""
    run_root = ROOT / attempt["run_root"]
    records = sorted(run_root.glob("*/run.json"))
    if not records:
        return None
    if len(records) != 1:
        raise ValueError("More than one run record in a single attempt")
    path = records[0]
    try:
        record = read_json(path)
        decision_path = path.parent / "decisions.jsonl"
        if not decision_path.is_file() or "decision" not in record.get("pipeline", {}):
            return None
        decisions = [json.loads(line) for line in decision_path.read_text().splitlines() if line.strip()]
        state = record["pipeline"]
        status = state["decision"]["status"]
        if status not in DECISIONS or len(decisions) != 1 or decisions[0]["decision"] != state["decision"]:
            raise ValueError("Final decision does not match the run record")
        if manifest is not None:
            verify_hashes({attempt["config"]: attempt["config_sha256"]})
            if record.get(job["query_type"] + "_config_sha256") != attempt["config_sha256"]:
                raise ValueError("Run configuration differs from its pinned attempt")
            source = record["context"]["provenance"]
            if manifest["batch_config_sha256"].get(source["config_path"]) != source["config_sha256"]:
                raise ValueError("Run source selector differs from the pinned batch")
            for name, digest in record["implementation_sha256"].items():
                if manifest["protocol_sha256"].get(name) != digest:
                    raise ValueError("Run implementation differs from the pinned protocol: " + name)
            for prompt in record["prompts"].values():
                if manifest["protocol_sha256"].get(prompt["path"]) != prompt["sha256"]:
                    raise ValueError("Run prompt differs from the pinned protocol")
        target, context = record["context"]["model_input"]["target"], record["context"]
        if (record["query_type"] != job["query_type"] or target["function_id"] != job["function_id"]
                or context["model_input"]["repository"] != entry["repository"]
                or context["model_input"]["snapshot_task_id"] != entry["snapshot_task_id"]
                or target["source_sha256"] != entry["fingerprints"]["exact_source_sha256"]
                or context["provenance"]["embedding_key"] != entry["embedding"]["key"]
                or context["provenance"]["embeddings_path"] != entry["embedding"]["path"]):
            raise ValueError("Run identity does not match its planned inventory target")
        dataset_path = (ROOT / record["dataset_path"]).resolve()
        if not dataset_path.is_relative_to((ROOT / attempt["data_root"]).resolve()) or not dataset_path.is_file():
            return None
        sample = make_sample(context, state, relative(path), query_type=job["query_type"],
                             generation_contract_version=record["generation_contract_version"])
        expected = [sample.model_dump(mode="json")] if sample else []
        saved = [json.loads(line) for line in dataset_path.read_text().splitlines() if line.strip()]
        if expected != saved or record["accepted_count"] != len(expected):
            raise ValueError("Saved accepted rows differ from recomputed export gates")
        return {"decision": status, "sample": expected[0] if expected else None,
                "run_record": relative(path), "dataset_path": relative(dataset_path),
                "run_sha256": sha256_file(path), "dataset_sha256": sha256_file(dataset_path),
                "generation_requests_attempted": sum(s.get("generation_requests_attempted", 0) for s in record["stages"]),
                "errors": [s["error"] for s in record["stages"] if s.get("error")]}
    except json.JSONDecodeError:
        return None


def partial_result(attempt: dict[str, Any]) -> dict[str, Any]:
    """Preserve the request count even when finalization was interrupted."""
    records = list((ROOT / attempt["run_root"]).glob("*/run.json"))
    counts = 0
    errors = []
    if len(records) == 1:
        try:
            stages = read_json(records[0]).get("stages", [])
            counts = sum(stage.get("generation_requests_attempted", 0) for stage in stages)
            errors = [stage["error"] for stage in stages if stage.get("error")]
        except (ValueError, OSError):
            pass
    return {"decision": "ERROR", "sample": None, "generation_requests_attempted": counts,
            "usage_complete": False, "errors": errors or ["No complete terminal run; inspect the saved attempt log."]}


def infrastructure_error(errors: list[str]) -> bool:
    fragments = ("server connection failed", "server rejected", "timed out", "connection reset",
                 "remote end closed", "server returned", "model-list response",
                 "configured model is not uniquely", "api-key environment variable is unset")
    return any(fragment in message.lower() for message in errors for fragment in fragments)


def normalized_query(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def export_dataset(batch_dir: Path, manifest: dict[str, Any], states: dict[str, Any], entries: dict[str, Any]) -> dict[str, Any]:
    """Rebuild rather than append, making resume/export idempotent."""
    raw, grouped = [], defaultdict(list)
    for job in manifest["jobs"]:
        state = states.get(job["job_id"], {})
        sample = state.get("result", {}).get("sample")
        if state.get("status") not in TERMINAL or not sample:
            continue
        entry = entries[job["entry_id"]]
        raw.append(sample)
        lean = {key: sample[key] for key in ("sample_id", "query_type", "query", "repository", "snapshot_task_id",
                                            "base_commit", "function_id", "embedding", "run_record")}
        lean.update(inventory_entry_id=entry["entry_id"],
                    vector_sha256=entry["embedding"]["vector_sha256"],
                    code_review_group_ids=entry["deduplication"]["code_review_group_ids"])
        grouped[normalized_query(sample["query"])].append((sample, lean))
    accepted, training, ambiguous, duplicates = [], [], [], []
    for normalized, rows in grouped.items():
        identities = {(lean["repository"], lean["snapshot_task_id"], lean["function_id"],
                       lean["embedding"]["path"], lean["embedding"]["key"], lean["vector_sha256"]) for _, lean in rows}
        if len(identities) > 1:
            ambiguous.append({"normalized_query": normalized, "reason": "Identical query text has multiple distinct targets; held outside single-positive exports.",
                              "samples": [lean for _, lean in rows]})
        else:
            accepted.append(rows[0][0])
            training.append(rows[0][1])
            if len(rows) > 1:
                duplicates.append({"normalized_query": normalized, "kept_sample_id": rows[0][0]["sample_id"],
                                   "samples": [lean for _, lean in rows]})
    output = batch_data_dir(batch_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("accepted_raw.jsonl", raw), ("accepted.jsonl", accepted), ("training.jsonl", training),
                       ("ambiguous_queries.jsonl", ambiguous), ("duplicate_queries.jsonl", duplicates)):
        write_jsonl(output / name, rows)
    stats = {"automatic_accepted_rows": len(raw), "training_rows": len(training),
             "ambiguous_query_groups": len(ambiguous), "duplicate_query_groups": len(duplicates)}
    save_json(output / "manifest.json", {
        "schema_version": 1, "batch_id": manifest["batch_id"], "updated_at": now(),
        "batch_manifest": relative(batch_dir / "batch.json"), **stats,
        "query_encoder_input_field": "query", "label": "embedding.path + embedding.key references the existing 256D vector",
        "quality_status": "provisional_automatic_acceptances; not human-curated or a verified-bug dataset",
        "deduplication": "NFKC/casefold/whitespace normalization only; multiple-target text held out; semantic duplicates not detected.",
        "file_sha256": {p.name: sha256_file(p) for p in sorted(output.glob("*.jsonl"))},
    })
    return stats


def progress(batch_dir: Path, manifest: dict[str, Any], states: dict[str, Any], status: str, dataset_stats: dict[str, Any]) -> dict[str, Any]:
    completed = [state for state in states.values() if state.get("status") in TERMINAL]
    value = {"batch_id": manifest["batch_id"], "status": status, "updated_at": now(),
             "functions": manifest["function_count"], "planned_jobs": len(manifest["jobs"]),
             "completed_jobs": len(completed), "remaining_jobs": len(manifest["jobs"]) - len(completed),
             "decision_counts": dict(Counter(state.get("result", {}).get("decision", "ERROR") for state in completed)),
             "generation_requests_attempted": sum(a.get("result", {}).get("generation_requests_attempted", 0)
                                                  for state in states.values() for a in state.get("attempts", [])),
             "request_count_is_complete": all(a.get("result", {}).get("usage_complete", "result" in a)
                                               for state in states.values() for a in state.get("attempts", [])),
             "data_directory": manifest["data_directory"], **dataset_stats}
    save_json(batch_dir / "progress.json", value)
    return value


def server_ready(source_config: dict[str, Any]) -> None:
    settings = execution_settings(source_config)
    models = request_json(settings["api_base"] + "/models", None, settings)
    cards = models.get("data", [])
    if not isinstance(cards, list):
        raise ValueError("Model server returned no model list")
    selected = [card for card in cards if isinstance(card, dict) and card.get("id") == settings["model_id"]]
    if len(selected) != 1:
        raise ValueError("Configured Gemma model is not uniquely available on the server")
    limit = selected[0].get("max_model_len")
    if isinstance(limit, int) and limit < settings["model_context_limit"]:
        raise ValueError(f"Server context limit {limit} is below the configured {settings['model_context_limit']}")


def execute(batch_dir: Path, loaded: dict[str, Any], max_jobs: int | None) -> int:
    batch_dir.mkdir(parents=True, exist_ok=True)
    with (batch_dir / ".runner.lock").open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("This batch is already running (or its last child is still finishing)") from None
        manifest = initialize(batch_dir, loaded)
        entries = {entry["entry_id"]: entry for entry in loaded["entries"]}
        states = {}
        for job in manifest["jobs"]:
            path = batch_dir / "jobs" / f"{job['job_id']}.json"
            if path.exists():
                state = read_json(path)
                if state.get("job") != job:
                    raise ValueError(f"Stored job identity changed: {job['job_id']}")
                if state.get("status") in TERMINAL and state.get("result", {}).get("run_record"):
                    verify_hashes({state["result"]["run_record"]: state["result"]["run_sha256"],
                                   state["result"]["dataset_path"]: state["result"]["dataset_sha256"]})
                    fresh = recover_result(job, state["attempts"][-1], entries[job["entry_id"]], manifest)
                    if fresh != state["result"]:
                        raise ValueError("Saved job checkpoint differs from its verified final artifacts")
                states[job["job_id"]] = state
        stop = [False]
        def request_stop(signum: int, frame: Any) -> None:
            stop[0] = True
        handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGTERM, signal.SIGINT)}
        atomic_text(batch_dir / "runner.pid", str(os.getpid()) + "\n")
        status, exit_code, processed = "running", 0, 0
        stats = export_dataset(batch_dir, manifest, states, entries)
        try:
            pending = [job for job in manifest["jobs"] if states.get(job["job_id"], {}).get("status") not in TERMINAL]
            checked_server = False
            for job in pending:
                if stop[0] or (max_jobs is not None and processed >= max_jobs):
                    status = "stopped" if stop[0] else "job_limit_reached"
                    break
                state = states.setdefault(job["job_id"], {"job": job, "status": "pending", "attempts": []})
                state_path = batch_dir / "jobs" / f"{job['job_id']}.json"
                state_path.parent.mkdir(parents=True, exist_ok=True)
                entry = entries[job["entry_id"]]
                result = None
                # A crash after final export but before checkpoint does not require another model call.
                if state["attempts"] and state["status"] == "running":
                    result = recover_result(job, state["attempts"][-1], entry, manifest)
                    if result:
                        state["attempts"][-1]["result"] = result
                if result is None:
                    if state["attempts"] and state["status"] == "running":
                        state["attempts"][-1]["result"] = partial_result(state["attempts"][-1])
                        save_json(state_path, state)
                    if not checked_server:
                        print("Checking configured Gemma server (no completion request)...", flush=True)
                        server_ready(loaded["source_config"])
                        checked_server = True
                    # Refuse to mix changed code/prompts/source inputs into a
                    # long batch, even if they changed after startup.
                    for key in ("input_sha256", "protocol_sha256", "batch_config_sha256"):
                        verify_hashes(manifest[key])
                    attempt_number = len(state["attempts"]) + 1
                    config_path, run_root, data_root = job_config(batch_dir, job, attempt_number)
                    attempt = {"attempt": attempt_number, "started_at": now(), "run_root": relative(run_root),
                               "data_root": relative(data_root), "config": relative(config_path),
                               "config_sha256": sha256_file(config_path)}
                    state["attempts"].append(attempt)
                    state["status"] = "running"
                    save_json(state_path, state)
                    completed_count = sum(s.get("status") in TERMINAL for s in states.values())
                    print(f"[{completed_count + 1}/{len(manifest['jobs'])}] {job['query_type']} | {job['function_id']} | attempt {attempt_number}", flush=True)
                    progress(batch_dir, manifest, states, "running", stats)
                    log_path = batch_dir / "job_logs" / job["job_id"] / f"attempt_{attempt_number:03d}.log"
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    module = next(mode[3] for mode in MODES if mode[0] == job["mode"])
                    command = [sys.executable, "-B", "-u", "-m", "synthetic_retrieval_v1.generation." + module,
                               "--config", str(config_path), "--function", job["function_id"], "--execute", "--context-reviewed"]
                    with log_path.open("x") as log:
                        child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                                 pass_fds=(lock.fileno(),), start_new_session=True)
                        attempt["child_pid"] = child.pid
                        attempt["console_log"] = relative(log_path)
                        save_json(state_path, state)
                        code = child.wait()
                    attempt.update(finished_at=now(), return_code=code)
                    result = recover_result(job, attempt, entry, manifest)
                    if result is None:
                        result = partial_result(attempt)
                        attempt["result"] = result
                        state["status"] = "interrupted"
                        state["result"] = result
                        save_json(state_path, state)
                        print("No complete terminal result; batch stopped. Inspect " + relative(log_path) + " before resuming.", flush=True)
                        status, exit_code = "interrupted", 130 if code < 0 else 1
                        break
                    attempt["result"] = result
                if infrastructure_error(result.get("errors", [])):
                    state["status"], state["result"] = "service_blocked", result
                    save_json(state_path, state)
                    print("Server/service failure: batch stopped. Restore the server, then run the same command to resume.", flush=True)
                    status, exit_code = "service_blocked", 1
                    break
                state["status"] = "failed" if result["decision"] == "ERROR" else "completed"
                state["result"] = result
                save_json(state_path, state)
                processed += 1
                print("  -> " + result["decision"], flush=True)
                if processed % 10 == 0:
                    stats = export_dataset(batch_dir, manifest, states, entries)
                progress(batch_dir, manifest, states, "running", stats)
            else:
                status = "complete"
        except (ValueError, OSError, KeyError) as error:
            status, exit_code = "blocked", 1
            print("Batch stopped: " + str(error), file=sys.stderr, flush=True)
        finally:
            stats = export_dataset(batch_dir, manifest, states, entries)
            final = progress(batch_dir, manifest, states, status, stats)
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
            pid_path = batch_dir / "runner.pid"
            if pid_path.exists() and pid_path.read_text().strip() == str(os.getpid()):
                pid_path.unlink()
            print(json.dumps(final, indent=2), flush=True)
        return exit_code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--dry-run", action="store_true", help="Offline input checks and counts; create no artifacts")
    mode.add_argument("--status", action="store_true", help="Read saved progress; make no requests")
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--batch-dir", type=Path, default=DEFAULT_BATCH)
    parser.add_argument("--max-jobs", type=int, help="Process at most this many unfinished jobs during this invocation")
    args = parser.parse_args()
    try:
        batch_dir = args.batch_dir.resolve()
        if not batch_dir.is_relative_to(APPROACH / "results/generation_batches") or batch_dir.parent != APPROACH / "results/generation_batches":
            raise ValueError("--batch-dir must be a direct child of synthetic_retrieval_v1/results/generation_batches")
        if args.max_jobs is not None and args.max_jobs <= 0:
            raise ValueError("--max-jobs must be positive")
        if args.status:
            path = batch_dir / "progress.json"
            print(json.dumps(read_json(path) if path.exists() else {"status": "not_started", "batch_directory": str(batch_dir)}, indent=2))
            return 0
        loaded = load_inventory(args.inventory.resolve(), ROOT)
        # Validate all frozen mode settings without network access.
        for _, _, filename, _ in MODES:
            config = yaml.safe_load((APPROACH / "configs" / filename).read_text())
            for stage in config["stages"].values():
                combined = copy.deepcopy(loaded["source_config"])
                combined["generation"].update(stage)
                execution_settings(combined)
        if not args.execute:
            source = loaded["source_config"]
            print(json.dumps({"status": "offline_preview", "functions": len(loaded["entries"]),
                              "query_types": [m[1] for m in MODES], "planned_jobs": len(plan_jobs(loaded["entries"])),
                              "batch_directory": str(batch_dir), "data_directory": str(batch_data_dir(batch_dir)),
                              "model": source["generation"]["model_id"], "api_base": source["generation"]["api_base"],
                              "generation_requests_attempted": 0, "tokenizer_requests_attempted": 0,
                              "artifacts_written": False, "max_jobs_this_invocation": args.max_jobs}, indent=2))
            return 0
        return execute(batch_dir, loaded, args.max_jobs)
    except (ValueError, OSError, KeyError, yaml.YAMLError) as error:
        print("Batch stopped: " + str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
