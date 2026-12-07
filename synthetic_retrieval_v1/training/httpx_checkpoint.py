"""Save and restore a pinned, projection-only retrieval checkpoint.

The frozen Qwen backbone, candidate vectors and optimizer state are deliberately
absent. Loading restores the projection, rather than resuming an exact optimizer
trajectory. Importing this module never loads model weights or starts training.
"""

from __future__ import annotations

from datetime import datetime, timezone
import errno
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

from safetensors import SafetensorError
from safetensors.torch import load as load_tensors, save as save_tensors
import torch
from torch import Tensor, nn

from .freeze_dataset import _publish_bundle
from .model import INPUT_DIM, MODEL_ID, OUTPUT_DIM, ProjectionQueryEncoder


WEIGHTS_FILENAME = "projection.safetensors"
CHECKPOINT_KIND = "synthetic_retrieval_projection_checkpoint"
_SHAPES = {"projection.weight": (OUTPUT_DIM, INPUT_DIM), "projection.bias": (OUTPUT_DIM,)}


class CheckpointIntegrityError(ValueError):
    """A checkpoint or its requested model identity is inconsistent."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CheckpointIntegrityError(message)


def _json_value(value: Any, location: str = "metadata") -> None:
    """Reject lossy JSON conversions, nonfinite numbers and arbitrary objects."""
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float:
        _require(math.isfinite(value), f"{location} contains a nonfinite number")
        return
    if type(value) is list:
        for index, item in enumerate(value):
            _json_value(item, f"{location}[{index}]")
        return
    if type(value) is dict:
        for key, item in value.items():
            _require(type(key) is str, f"{location} must use string object keys")
            _json_value(item, f"{location}.{key}")
        return
    raise CheckpointIntegrityError(f"{location} is not a JSON value")


def _model_identity(model: ProjectionQueryEncoder) -> str:
    _require(isinstance(model, ProjectionQueryEncoder), "Expected a ProjectionQueryEncoder")
    _require(model.model_id == MODEL_ID, "Unexpected query encoder model ID")
    _require(isinstance(model.revision, str) and re.fullmatch(r"[0-9a-fA-F]{40}", model.revision) is not None,
             "A full 40-character model revision is required")
    _require(isinstance(model.projection, nn.Linear), "Projection must be a linear layer")
    _require(model.projection.in_features == INPUT_DIM and model.projection.out_features == OUTPUT_DIM,
             "Projection dimensions must be 1024 to 256")
    state = {f"projection.{key}": value for key, value in model.projection.state_dict().items()}
    _check_tensors(state, require_finite=False)
    return model.revision.lower()


def _check_tensors(state: dict[str, Tensor], *, require_finite: bool = True) -> None:
    _require(set(state) == set(_SHAPES), "Checkpoint must contain only projection.weight and projection.bias")
    for name, shape in _SHAPES.items():
        value = state[name]
        _require(isinstance(value, Tensor) and tuple(value.shape) == shape,
                 f"Incorrect tensor dimensions for {name}")
        _require(value.dtype == torch.float32 and value.layout == torch.strided and value.device.type != "meta",
                 f"{name} must be an ordinary float32 tensor")
        if require_finite:
            _require(bool(torch.isfinite(value).all()), f"{name} contains nonfinite values")


def _publish_checkpoint(staging: Path, output: Path) -> None:
    """Preserve no-overwrite protection on filesystems without rename flags.

    The fallback reserves a new directory atomically and creates each file
    exclusively. Weights are completed before the manifest is written. Readers
    already reject missing/incomplete manifests and verify the weight hash.
    """
    try:
        _publish_bundle(staging, output)
        return
    except OSError as error:
        if error.errno not in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
            raise
    # Outside the cleanup block: a competing existing directory must be left
    # untouched when mkdir refuses it, including an existing empty directory.
    output.mkdir(mode=0o700)
    created = []
    try:
        for name in (WEIGHTS_FILENAME, "manifest.json"):
            destination = output / name
            with destination.open("xb") as handle:
                created.append(destination)
                handle.write((staging / name).read_bytes())
    except BaseException:
        for destination in reversed(created):
            try:
                destination.unlink()
            except OSError:
                pass
        try:
            output.rmdir()
        except OSError:
            pass
        raise


def save_projection_checkpoint(output_dir: Path, model: ProjectionQueryEncoder, *, metadata: dict) -> Path:
    """Publish a new projection checkpoint; never replace an existing path.

    Native publication is an atomic no-replace directory rename. Where that
    flag is unsupported, reserve a new directory and write exclusive files,
    with the validated manifest last; incomplete checkpoints fail loading.

    ``metadata`` is nested separately from reserved identity and integrity fields.
    The caller should record its data identity, tokenizer policy and training
    settings here. CPU copies leave parameter placement, gradients and mode alone.
    """
    staging = None
    try:
        revision = _model_identity(model)
        _require(type(metadata) is dict, "Checkpoint metadata must be a JSON object")
        _json_value(metadata)
        output = Path(output_dir).absolute()
        _require(".." not in output.parts and output.name not in ("", ".", ".."), "Invalid checkpoint output path")
        _require(not output.exists() and not output.is_symlink(), "Checkpoint output already exists")
        state = {f"projection.{key}": value.detach().to(device="cpu").clone().contiguous()
                 for key, value in model.projection.state_dict().items()}
        _check_tensors(state)
        weights = save_tensors(state)
        manifest = {
            "schema_version": 1,
            "kind": CHECKPOINT_KIND,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model": {"model_id": MODEL_ID, "revision": revision,
                      "input_dim": INPUT_DIM, "output_dim": OUTPUT_DIM, "parameter_dtype": "float32"},
            "files": {WEIGHTS_FILENAME: hashlib.sha256(weights).hexdigest()},
            "metadata": metadata,
        }
        manifest_bytes = (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode("utf-8")
        output.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent))
        (staging / WEIGHTS_FILENAME).write_bytes(weights)
        (staging / "manifest.json").write_bytes(manifest_bytes)
        _publish_checkpoint(staging, output)
        return output
    except CheckpointIntegrityError:
        raise
    except (OSError, ValueError, TypeError, RecursionError, SafetensorError) as error:
        raise CheckpointIntegrityError(f"Cannot save projection checkpoint: {error}") from error
    finally:
        if staging is not None and staging.exists():
            shutil.rmtree(staging)


def _object_pairs(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        _require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def load_projection_checkpoint(checkpoint_dir: Path, model: ProjectionQueryEncoder) -> dict:
    """Validate every field and tensor before restoring only the model's head.

    A full revision match is required; hexadecimal case is ignored. Files must
    remain within the selected directory and may not be symlinks. The same weight
    bytes are hashed and decoded, so the integrity check cannot race a reread.
    """
    try:
        revision = _model_identity(model)
        directory = Path(checkpoint_dir).absolute()
        _require(".." not in directory.parts, "Invalid checkpoint path")
        _require(directory.is_dir() and not directory.is_symlink(), "Checkpoint must be an ordinary directory")
        manifest_path = directory / "manifest.json"
        weights_path = directory / WEIGHTS_FILENAME
        for path in (manifest_path, weights_path):
            _require(path.is_file() and not path.is_symlink(), f"Missing or linked checkpoint file: {path.name}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"), object_pairs_hook=_object_pairs)
        _require(type(manifest) is dict, "Checkpoint manifest must be a JSON object")
        _require(set(manifest) == {"schema_version", "kind", "created_at", "model", "files", "metadata"},
                 "Unexpected checkpoint manifest fields")
        _require(type(manifest["schema_version"]) is int and manifest["schema_version"] == 1,
                 "Unsupported checkpoint schema")
        _require(manifest["kind"] == CHECKPOINT_KIND, "Unexpected checkpoint kind")
        _require(isinstance(manifest["created_at"], str) and bool(manifest["created_at"].strip()),
                 "Missing checkpoint creation time")
        identity = manifest["model"]
        _require(type(identity) is dict and set(identity) == {
            "model_id", "revision", "input_dim", "output_dim", "parameter_dtype"}, "Invalid model identity fields")
        _require(identity["model_id"] == MODEL_ID, "Checkpoint model ID mismatch")
        _require(isinstance(identity["revision"], str) and
                 re.fullmatch(r"[0-9a-fA-F]{40}", identity["revision"]) is not None and
                 identity["revision"].lower() == revision, "Checkpoint model revision mismatch")
        _require(type(identity["input_dim"]) is int and identity["input_dim"] == INPUT_DIM and
                 type(identity["output_dim"]) is int and identity["output_dim"] == OUTPUT_DIM and
                 identity["parameter_dtype"] == "float32", "Checkpoint projection dimensions or dtype mismatch")
        files = manifest["files"]
        _require(type(files) is dict and set(files) == {WEIGHTS_FILENAME}, "Invalid checkpoint file references")
        digest = files[WEIGHTS_FILENAME]
        _require(isinstance(digest, str) and re.fullmatch(r"[0-9a-fA-F]{64}", digest) is not None,
                 "Invalid checkpoint weight hash")
        _require(type(manifest["metadata"]) is dict, "Checkpoint metadata must be a JSON object")
        _json_value(manifest["metadata"])
        weights_bytes = weights_path.read_bytes()
        _require(hashlib.sha256(weights_bytes).hexdigest() == digest.lower(), "Checkpoint weight hash mismatch")
        state = load_tensors(weights_bytes)
        _check_tensors(state)
        # All checks precede mutation. Linear layer parameters retain their
        # object identities, placement, requires_grad and accumulated gradients.
        model.projection.load_state_dict({"weight": state["projection.weight"], "bias": state["projection.bias"]},
                                         strict=True)
        return manifest["metadata"]
    except CheckpointIntegrityError:
        raise
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, RecursionError, SafetensorError) as error:
        raise CheckpointIntegrityError(f"Cannot load projection checkpoint: {error}") from error
