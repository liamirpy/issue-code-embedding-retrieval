"""One-way InfoNCE over a fixed function bank, scoped to each repository.

Importing this module loads no dataset or model. Candidate identities come from
the verified loader; query text and query type are not inputs to this objective.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from numbers import Real

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .dataset import TargetIdentity


DEFAULT_TEMPERATURE = 0.07
DIMENSION = 256


def _matrix(value: Tensor, name: str) -> None:
    if (not isinstance(value, Tensor) or value.layout != torch.strided or value.ndim != 2
            or value.shape[0] == 0 or value.shape[1] != DIMENSION or not value.is_floating_point()):
        raise ValueError(f"{name} must be a nonempty floating [rows, {DIMENSION}] tensor")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must contain only finite values")


def _normalize(value: Tensor, name: str, *, min_norm: float) -> Tensor:
    # Inputs from the model/loader are already unit float32. Float64 norm/division
    # also handles finite large bank values without overflowing float32 norms.
    wide = value.to(dtype=torch.float64)
    norms = torch.linalg.vector_norm(wide, dim=1, keepdim=True)
    if not bool(torch.isfinite(norms).all()) or not bool(((norms > 0) & (norms >= min_norm)).all()):
        raise ValueError(f"{name} must have finite, stable nonzero norms (minimum {min_norm})")
    return (wide / norms).to(dtype=torch.float32)


def _identities(targets: Sequence[TargetIdentity], count: int) -> tuple[TargetIdentity, ...]:
    if not isinstance(targets, Sequence) or len(targets) != count:
        raise ValueError("Provide one TargetIdentity per candidate vector, in matching order")
    identities = tuple(targets)
    seen_ids, seen_targets = set(), set()
    for target in identities:
        if not isinstance(target, TargetIdentity):
            raise ValueError("Candidate metadata must contain TargetIdentity records from the verified loader")
        fields = (target.inventory_entry_id, target.repository, target.snapshot_task_id,
                  target.base_commit, target.function_id, target.embedding_path,
                  target.embedding_key, target.vector_sha256)
        if any(not isinstance(value, str) or not value.strip() for value in fields):
            raise ValueError("Candidate identity fields must be nonempty strings")
        groups = target.code_review_group_ids
        if (not isinstance(groups, tuple) or any(not isinstance(group, str) or not group.strip() for group in groups)
                or len(set(groups)) != len(groups)):
            raise ValueError("Code review groups must be a tuple of distinct nonempty IDs")
        identity = fields[1:7]
        if target.inventory_entry_id in seen_ids or identity in seen_targets:
            raise ValueError("Duplicate candidate identity; keep each function once in the bank")
        seen_ids.add(target.inventory_entry_id)
        seen_targets.add(identity)
    return identities


class RepositoryInfoNCELoss(nn.Module):
    """Mean cross-entropy on masked cosine similarities divided by temperature.

    Each query has one exact positive index in the complete candidate bank.
    Candidates from other repositories and direct source/AST clone-group siblings
    are excluded; the positive is always retained. Excluded clones are not added
    as positives. Queries for one function may repeat freely within a batch.

    The bank is copied, detached, normalized and stored as a float32 buffer. Move
    the loss using ``.to(device)``; casting its bank to reduced precision is an
    error. Autocast around the caller is supported: logits and loss stay float32.
    No candidate sampling, symmetric objective or additional regression term is
    applied. At least one eligible negative must remain for every queried target.
    """

    def __init__(self, candidate_vectors: Tensor, targets: Sequence[TargetIdentity], *,
                 temperature: float = DEFAULT_TEMPERATURE) -> None:
        super().__init__()
        if isinstance(temperature, bool) or not isinstance(temperature, Real):
            raise ValueError("Temperature must be a finite positive real scalar")
        temperature = float(temperature)
        limits = torch.finfo(torch.float32)
        if not math.isfinite(temperature) or not limits.tiny <= temperature <= limits.max:
            raise ValueError("Temperature must fit the positive normal float32 range")
        _matrix(candidate_vectors, "Candidate vectors")
        self.targets = _identities(targets, candidate_vectors.shape[0])
        self.temperature = temperature
        device = candidate_vectors.device
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
            bank = _normalize(candidate_vectors.detach().clone(), "Candidate vectors", min_norm=0)
        groups = [set(target.code_review_group_ids) for target in self.targets]
        mask = torch.tensor([
            [i == j or (positive.repository == candidate.repository and not groups[i].intersection(groups[j]))
             for j, candidate in enumerate(self.targets)]
            for i, positive in enumerate(self.targets)
        ], dtype=torch.bool, device=device)
        self.register_buffer("candidate_vectors", bank)
        self.register_buffer("candidate_mask", mask)

    def _indices(self, query_vectors: Tensor, target_indices: Tensor) -> Tensor:
        _matrix(query_vectors, "Query vectors")
        if query_vectors.device != self.candidate_vectors.device:
            raise ValueError("Query vectors and the candidate bank must be on the same device")
        if self.candidate_vectors.dtype != torch.float32:
            raise ValueError("The fixed candidate bank must remain float32; use loss.to(device) without a dtype cast")
        if (not isinstance(target_indices, Tensor) or target_indices.layout != torch.strided
                or target_indices.ndim != 1 or target_indices.shape[0] != query_vectors.shape[0]
                or target_indices.dtype not in (torch.int32, torch.int64)):
            raise ValueError("Target indices must be an int32/int64 [batch] tensor matching the queries")
        if not bool(((target_indices >= 0) & (target_indices < len(self.targets))).all()):
            raise ValueError("Target index outside the candidate bank")
        # A CPU DataLoader's integer labels can accompany GPU query vectors.
        return target_indices.to(device=query_vectors.device, dtype=torch.int64)

    def _logits(self, query_vectors: Tensor, indices: Tensor) -> Tensor:
        allowed = self.candidate_mask[indices]
        if not bool((allowed.sum(dim=1) >= 2).all()):
            raise ValueError("Every query needs at least one eligible negative after repository/clone masking")
        with torch.autocast(device_type=query_vectors.device.type, enabled=False):
            queries = _normalize(query_vectors, "Query vectors", min_norm=1e-12)
            logits = (queries @ self.candidate_vectors.T) / self.temperature
            if not bool(torch.isfinite(logits.masked_select(allowed)).all()):
                raise ValueError("Eligible similarity logits are nonfinite; check temperature and vectors")
            return logits.masked_fill(~allowed, float("-inf"))

    def logits(self, query_vectors: Tensor, target_indices: Tensor) -> Tensor:
        """Return [batch, candidates] float32 logits; excluded entries are -inf.

        These are training scores. Clone masking uses the known positive label,
        so do not use this method to compute validation/inference retrieval ranks.
        """
        return self._logits(query_vectors, self._indices(query_vectors, target_indices))

    def forward(self, query_vectors: Tensor, target_indices: Tensor) -> Tensor:
        indices = self._indices(query_vectors, target_indices)
        logits = self._logits(query_vectors, indices)
        with torch.autocast(device_type=query_vectors.device.type, enabled=False):
            loss = F.cross_entropy(logits, indices, reduction="mean")
        if not bool(torch.isfinite(loss)):
            raise ValueError("InfoNCE loss is nonfinite; check temperature and inputs")
        return loss
