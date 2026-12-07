"""Projection-only optimizer loop with held-out retrieval selection.

No training is started on import. The public loop takes explicitly loaded model,
tokenizer and verified data components; the CLI loads real pretrained assets.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
from numbers import Real
from pathlib import Path
import platform
import re
import tempfile
import time

import torch
from torch.utils.data import DataLoader

from .checkpoint import save_projection_checkpoint
from .dataset import FrozenQueryDataset
from .loss import RepositoryInfoNCELoss
from .model import MODEL_ID, ProjectionQueryEncoder
from .tokenization import QueryBatchTokenizer
from .validation import ValidationBundle, evaluate_retrieval


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 10
    batch_size: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    gradient_clip_norm: float = 1.0
    temperature: float = 0.07
    seed: int = 42
    validation_batch_size: int = 8
    device: str = "cpu"

    def validate(self) -> None:
        for name in ("epochs", "batch_size", "validation_batch_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be an integer from 0 through 2**63 - 1")
        for name in ("learning_rate", "weight_decay", "gradient_clip_norm", "temperature"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite real scalar")
            if value < 0 or (name != "weight_decay" and value == 0):
                raise ValueError(f"{name} has an invalid sign")
        bounds = torch.finfo(torch.float32)
        if not bounds.tiny <= self.temperature <= bounds.max:
            raise ValueError("temperature must fit the positive normal float32 range")
        try:
            device = torch.device(self.device)
        except (TypeError, RuntimeError) as error:
            raise ValueError("device must describe a CPU or CUDA device") from error
        if not isinstance(self.device, str) or device.type not in ("cpu", "cuda"):
            raise ValueError("Only explicit CPU or CUDA training is supported")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, value: dict) -> None:
    data = json.dumps(value, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(data)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _append(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, allow_nan=False) + "\n")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _model_components(model, batcher):
    if not isinstance(model, ProjectionQueryEncoder) or not isinstance(batcher, QueryBatchTokenizer):
        raise ValueError("Use the projection model and matching query batch tokenizer")
    if (model.model_id != MODEL_ID or batcher.model_id != MODEL_ID
            or not isinstance(model.revision, str) or re.fullmatch(r"[0-9a-fA-F]{40}", model.revision) is None
            or not isinstance(batcher.revision, str) or batcher.revision.lower() != model.revision.lower()):
        raise ValueError("Model and tokenizer must use the same full pinned Qwen checkpoint revision")
    if any(parameter.requires_grad for parameter in model.encoder.parameters()):
        raise ValueError("The Qwen backbone must remain frozen")
    if any(not parameter.requires_grad or parameter.dtype != torch.float32 for parameter in model.projection.parameters()):
        raise ValueError("The projection must remain trainable and float32")


def preflight_training_inputs(dataset: FrozenQueryDataset, validation_bundle: ValidationBundle,
                              output_dir: str | Path, *, config: TrainConfig):
    """Check local readiness before pretrained loading or output creation."""
    if not isinstance(config, TrainConfig):
        raise ValueError("config must be a TrainConfig")
    config.validate()
    output = Path(output_dir).absolute()
    if output.exists() or output.is_symlink():
        raise ValueError("Training output already exists; choose a fresh run directory")
    if not isinstance(dataset, FrozenQueryDataset):
        raise ValueError("Training requires the verified frozen synthetic dataset")
    if not isinstance(validation_bundle, ValidationBundle) or not validation_bundle.tasks:
        raise ValueError("A separately prepared, nonempty validation bundle is required")
    for name in ("manifest_sha256", "split_sha256"):
        digest = getattr(validation_bundle, name, None)
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(f"Validation bundle has no valid {name}")
    if not any(task.positive_indices for task in validation_bundle.tasks):
        raise ValueError("Validation has no mapped positive functions; checkpoint selection is undefined")
    for source in (dataset.bundle_dir, validation_bundle.bundle_dir):
        if source is not None and output.resolve().is_relative_to(Path(source).resolve()):
            raise ValueError("Training output must be outside both frozen input bundles")
    # Bind the actual in-memory data to the verified on-disk manifest captured
    # for this run. No changing generation export is accepted by this loader.
    manifest_path = dataset.bundle_dir / "manifest.json"
    before = manifest_path.read_bytes()
    checked = FrozenQueryDataset(dataset.bundle_dir)
    if manifest_path.read_bytes() != before:
        raise ValueError("Training bundle changed while validating inputs")
    criterion = RepositoryInfoNCELoss(torch.tensor(checked.candidate_vectors), checked.targets,
                                     temperature=config.temperature)
    used_targets = torch.tensor([sample.target_index for sample in checked.samples], dtype=torch.int64)
    if not bool((criterion.candidate_mask[used_targets].sum(dim=1) >= 2).all()):
        raise ValueError("Training samples contain a target without an eligible negative")
    return checked, hashlib.sha256(before).hexdigest(), criterion


def _validate(model, batcher, bundle, batch_size):
    previous = model.training
    try:
        model.eval()
        with torch.inference_mode():
            metrics = evaluate_retrieval(model, batcher, bundle, batch_size=batch_size)
    finally:
        model.train(previous)
    score = metrics.get("selection_score")
    if (metrics.get("selection_metric") != "mrr_all" or isinstance(score, bool)
            or not isinstance(score, Real) or not math.isfinite(score) or not 0 <= score <= 1):
        raise ValueError("Validation must return a finite mrr_all selection score in [0, 1]")
    if metrics.get("mapped_task_count", 0) < 1:
        raise ValueError("Validation has no mapped positive functions; checkpoint selection is undefined")
    # Fail before recording any best checkpoint if auxiliary metrics are invalid.
    json.dumps(metrics, allow_nan=False)
    return metrics, float(score)


def train_projection(model: ProjectionQueryEncoder, batcher: QueryBatchTokenizer,
                     dataset: FrozenQueryDataset, validation_bundle: ValidationBundle,
                     output_dir: str | Path, *, config: TrainConfig = TrainConfig()) -> dict:
    """Train synthetic queries only; select heads using real validation MRR.

    A fresh directory is mandatory. Logs/checkpoints survive a failed run, but
    exact optimizer resume is not provided. The returned best checkpoint may be
    epoch zero. In-memory model weights remain at the final trained epoch.
    """
    dataset, training_sha, criterion = preflight_training_inputs(dataset, validation_bundle, output_dir, config=config)
    _model_components(model, batcher)
    config_record = asdict(config)
    for name in ("learning_rate", "weight_decay", "gradient_clip_norm", "temperature"):
        config_record[name] = float(config_record[name])
    output = Path(output_dir).absolute()
    device = torch.device(config.device)
    model.to(device=device)
    criterion.to(device=device)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=config.learning_rate,
                                 weight_decay=config.weight_decay)
    # A dedicated generator controls both shuffle order and DataLoader seeds;
    # preparing/iterating the loader does not reseed the process-wide RNG.
    generator = torch.Generator(device="cpu").manual_seed(config.seed)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, drop_last=False,
                        num_workers=0, collate_fn=batcher, generator=generator)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()  # Atomic refusal even if another process created it meanwhile.
    provenance = {
        "training_bundle_manifest_sha256": training_sha,
        "validation_bundle_manifest_sha256": validation_bundle.manifest_sha256,
        "validation_split_sha256": validation_bundle.split_sha256,
        "training_quality_status": dataset.quality_status,
        "training_rows": len(dataset), "candidate_functions": len(dataset.targets),
        "model_id": MODEL_ID, "backbone_revision": model.revision,
        "backbone_parameter_dtypes": sorted({str(parameter.dtype) for parameter in model.encoder.parameters()}),
        "tokenization": {"model_id": batcher.model_id, "revision": batcher.revision,
                         "instruction": batcher.instruction, "max_length": batcher.max_length,
                         "padding_side": "left", "truncation_side": "right"},
        "selection_metric": "mrr_all", "selection_ties": "retain earliest checkpoint",
        "runtime": {"python": platform.python_version(), "torch": str(torch.__version__),
                    "transformers": version("transformers"), "numpy": version("numpy")},
    }
    run = {"schema_version": 1, "status": "running", "created_at": _now(),
           "config": config_record, "provenance": provenance}
    _write_json(output / "run.json", run)
    (output / "steps.jsonl").touch(exist_ok=False)
    (output / "epochs.jsonl").touch(exist_ok=False)
    previous_mode = model.training
    global_steps, epochs_completed, best_epoch, best_score, best_checkpoint = 0, 0, None, None, None
    started = time.perf_counter()
    try:
        for epoch in range(config.epochs + 1):
            epoch_started = time.perf_counter()
            weighted_loss, query_count, truncated_queries, dropped_tokens = 0.0, 0, 0, 0
            if epoch:
                model.train()
                for step, batch in enumerate(loader, 1):
                    _sync(device)
                    step_started = time.perf_counter()
                    optimizer.zero_grad(set_to_none=True)
                    queries = model(input_ids=batch["input_ids"].to(device=device),
                                    attention_mask=batch["attention_mask"].to(device=device))
                    loss = criterion(queries, batch["target_indices"])
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(list(model.trainable_parameters()),
                                                         config.gradient_clip_norm, error_if_nonfinite=True)
                    optimizer.step()
                    if any(not bool(torch.isfinite(parameter).all()) for parameter in model.projection.parameters()):
                        raise ValueError("Projection parameters became nonfinite after an optimizer step")
                    _sync(device)
                    global_steps += 1
                    count = len(batch["sample_ids"])
                    loss_value = float(loss.detach().cpu())
                    truncated = int(batch["truncated"].sum())
                    dropped = int(batch["dropped_tokens"].sum())
                    weighted_loss += loss_value * count
                    query_count += count
                    truncated_queries += truncated
                    dropped_tokens += dropped
                    _append(output / "steps.jsonl", {
                        "epoch": epoch, "step": step, "global_step": global_steps,
                        "loss": loss_value, "gradient_norm_before_clip": float(norm.detach().cpu()),
                        "query_count": count, "sample_ids": list(batch["sample_ids"]),
                        "query_types": list(batch["query_types"]), "truncated_queries": truncated,
                        "dropped_tokens": dropped, "original_lengths": batch["original_lengths"].tolist(),
                        "retained_lengths": batch["retained_lengths"].tolist(),
                        "wall_seconds": time.perf_counter() - step_started,
                    })
                epochs_completed = epoch
            metrics, score = _validate(model, batcher, validation_bundle, config.validation_batch_size)
            checkpoint_name = f"epoch_{epoch:04d}"
            save_projection_checkpoint(output / checkpoint_name, model, metadata={
                "epoch": epoch, "global_steps": global_steps, "config": config_record,
                "provenance": provenance, "validation": metrics,
                "train_loss": weighted_loss / query_count if query_count else None,
            })
            improved = best_score is None or score > best_score
            if improved:
                best_epoch, best_score, best_checkpoint = epoch, score, checkpoint_name
                _write_json(output / "best.json", {
                    "epoch": epoch, "checkpoint": checkpoint_name,
                    "selection_metric": "mrr_all", "selection_score": score,
                })
            _append(output / "epochs.jsonl", {
                "epoch": epoch, "global_steps": global_steps, "checkpoint": checkpoint_name,
                "train_loss": weighted_loss / query_count if query_count else None,
                "query_count": query_count, "truncated_queries": truncated_queries,
                "dropped_tokens": dropped_tokens, "validation": metrics, "improved": improved,
                "wall_seconds": time.perf_counter() - epoch_started,
            })
            print(f"epoch {epoch}/{config.epochs}: validation mrr_all={score:.6f}; best={best_score:.6f}", flush=True)
        summary = {"schema_version": 1, "status": "complete", "epochs_completed": epochs_completed,
                   "global_steps": global_steps, "best_epoch": best_epoch, "best_score": best_score,
                   "selection_metric": "mrr_all", "best_checkpoint": best_checkpoint,
                   "wall_seconds": time.perf_counter() - started, "finished_at": _now()}
        _write_json(output / "summary.json", summary)
        run.update(status="complete", finished_at=summary["finished_at"])
        _write_json(output / "run.json", run)
        return summary
    except BaseException as error:
        run.update(status="failed", finished_at=_now(), error_type=type(error).__name__, error=str(error),
                   epochs_completed=epochs_completed, global_steps=global_steps)
        _write_json(output / "run.json", run)
        raise
    finally:
        model.train(previous_mode)
