"""First alignment model: frozen Qwen features and a trainable 256D projection.

Importing this module never loads a checkpoint, selects a GPU or makes requests.
The explicit loader defaults to locally cached, revision-pinned weights only.
Tokenization, data loading, losses and the training loop are separate steps.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Self

import torch
from torch import Tensor, nn
from torch.nn import functional as F


MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
INPUT_DIM = 1024
OUTPUT_DIM = 256
DEFAULT_INSTRUCTION = "Given a software issue or question, retrieve source functions relevant to understanding or investigating it."


def format_queries(queries: Sequence[str], instruction: str = DEFAULT_INSTRUCTION) -> list[str]:
    """Apply Qwen's instruction/query format without rewriting query contents."""
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Instruction must be a nonempty string")
    if isinstance(queries, (str, bytes)) or not isinstance(queries, Sequence) or not queries:
        raise ValueError("Queries must be a nonempty sequence of strings")
    if any(not isinstance(query, str) or not query.strip() for query in queries):
        raise ValueError("Each query must be a nonempty string")
    return [f"Instruct: {instruction}\nQuery:{query}" for query in queries]


def _checked_mask(attention_mask: Tensor, shape: tuple[int, int], device: torch.device) -> Tensor:
    if not isinstance(attention_mask, Tensor) or attention_mask.ndim != 2 or tuple(attention_mask.shape) != shape:
        raise ValueError("Attention mask must match the nonempty batch/sequence dimensions")
    if not shape[0] or not shape[1]:
        raise ValueError("Empty batches and empty token sequences are not supported")
    if attention_mask.device != device:
        raise ValueError("Attention mask and inputs must be on the same device")
    if attention_mask.is_complex() or not bool(((attention_mask == 0) | (attention_mask == 1)).all()):
        raise ValueError("Attention mask must contain only zero and one values")
    valid = attention_mask.bool()
    if not bool(valid.any(dim=1).all()):
        raise ValueError("Every query must contain at least one non-padding token")
    return valid


def last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    """Select each row's last attended token, supporting left/right padding.

    Selecting by position rather than token count also handles mixed padding
    directions without choosing a padding token. No averaging is performed.
    """
    if (not isinstance(last_hidden_states, Tensor) or last_hidden_states.ndim != 3
            or not last_hidden_states.is_floating_point() or not last_hidden_states.shape[-1]):
        raise ValueError("Hidden states must be a floating [batch, sequence, features] tensor")
    batch, length, _ = last_hidden_states.shape
    valid = _checked_mask(attention_mask, (batch, length), last_hidden_states.device)
    positions = torch.arange(length, device=last_hidden_states.device).expand(batch, -1)
    indices = positions.masked_fill(~valid, -1).amax(dim=1)
    result = last_hidden_states[torch.arange(batch, device=indices.device), indices]
    if not bool(torch.isfinite(result).all()):
        raise ValueError("Selected encoder features must be finite")
    return result


class ProjectionQueryEncoder(nn.Module):
    """Qwen remains fixed; only the 1024→256 affine projection is trainable.

    An encoder can be injected for offline checks. Real cached Qwen weights
    should be loaded explicitly with from_pretrained(revision=...). The output
    and the default projection parameters are float32, even for a BF16 encoder.
    """

    def __init__(self, encoder: nn.Module, *, revision: str | None = None) -> None:
        super().__init__()
        if not isinstance(encoder, nn.Module):
            raise ValueError("Encoder must be a PyTorch module")
        config = getattr(encoder, "config", None)
        if getattr(config, "hidden_size", None) != INPUT_DIM or getattr(config, "model_type", None) != "qwen3":
            raise ValueError("Expected a Qwen3 encoder with hidden_size=1024")
        self.encoder = encoder
        self.encoder.requires_grad_(False)
        self.encoder.eval()
        parameter = next(self.encoder.parameters(), None)
        device = parameter.device if parameter is not None else torch.device("cpu")
        self.projection = nn.Linear(INPUT_DIM, OUTPUT_DIM, bias=True, device=device, dtype=torch.float32)
        self.model_id = MODEL_ID
        self.revision = revision

    @classmethod
    def from_pretrained(
        cls, *, revision: str, local_files_only: bool = True,
        device: str | torch.device | None = None, dtype: torch.dtype = torch.bfloat16,
    ) -> Self:
        """Explicitly load the fixed backbone; default lookup is offline/CPU.

        A full 40-character commit is required for reproducibility. Allowing a
        download requires the caller to explicitly set local_files_only=False.
        No Transformers dependency is imported until this method is called.
        """
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
            raise ValueError("Revision must be the full 40-character checkpoint commit SHA")
        if type(local_files_only) is not bool:
            raise ValueError("local_files_only must be a boolean")
        if dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("Encoder dtype must be float32, float16 or bfloat16")
        target_device = torch.device(device) if device is not None else torch.device("cpu")
        from transformers import AutoModel

        encoder = AutoModel.from_pretrained(
            MODEL_ID, revision=revision, local_files_only=local_files_only,
            trust_remote_code=False, use_safetensors=True, dtype=dtype,
        )
        encoder.to(device=target_device)
        return cls(encoder, revision=revision)

    def train(self, mode: bool = True) -> Self:
        super().train(mode)
        # A parent training loop must not re-enable dropout in frozen features.
        self.encoder.eval()
        return self

    def trainable_parameters(self) -> Iterable[nn.Parameter]:
        """Parameters intended for the projection-only optimizer."""
        return self.projection.parameters()

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        if (not isinstance(input_ids, Tensor) or input_ids.ndim != 2
                or input_ids.dtype not in (torch.int32, torch.int64)):
            raise ValueError("Input IDs must be an integer [batch, sequence] tensor")
        _checked_mask(attention_mask, tuple(input_ids.shape), input_ids.device)
        self.encoder.eval()
        # no_grad leaves ordinary tensors that the trainable linear layer can
        # save for backward; inference_mode would break that use case.
        with torch.no_grad():
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                                   use_cache=False, return_dict=True)
            pooled = last_token_pool(outputs.last_hidden_state, attention_mask)
        if pooled.shape[-1] != INPUT_DIM:
            raise ValueError("Encoder output must have 1024 features")
        features = pooled.to(device=self.projection.weight.device, dtype=self.projection.weight.dtype)
        # Keep the small alignment head in float32 if a future caller uses AMP.
        with torch.autocast(device_type=features.device.type, enabled=False):
            projected = self.projection(features).float()
            norms = torch.linalg.vector_norm(projected, dim=-1)
            if (not bool(torch.isfinite(projected).all()) or not bool(torch.isfinite(norms).all())
                    or not bool((norms >= 1e-12).all())):
                raise ValueError("Projection must produce finite vectors with a stable nonzero norm")
            return F.normalize(projected, p=2, dim=-1)
