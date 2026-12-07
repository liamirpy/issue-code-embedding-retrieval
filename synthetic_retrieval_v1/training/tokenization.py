"""Query-only tokenization and labelled batch preparation, with no model calls.

The explicit pretrained loader is revision-pinned and offline by default. An
injected fast tokenizer supports local checks without pretrained assets. All
returned tensors stay on the CPU for a later training/evaluation loop.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from numbers import Integral
import re
from typing import Self

import torch
from torch import Tensor

from .dataset import QUERY_TYPES
from .model import DEFAULT_INSTRUCTION, MODEL_ID, format_queries


DEFAULT_MAX_LENGTH = 1024
MAX_CONTEXT_LENGTH = 32768


def _settings(max_length: int, instruction: str, revision: str | None) -> None:
    if type(max_length) is not int or not 1 <= max_length <= MAX_CONTEXT_LENGTH:
        raise ValueError(f"max_length must be an integer from 1 to {MAX_CONTEXT_LENGTH}")
    format_queries(["configuration check"], instruction=instruction)
    if revision is not None and (not isinstance(revision, str) or re.fullmatch(r"[0-9a-fA-F]{40}", revision) is None):
        raise ValueError("Revision must be a full 40-character checkpoint commit SHA")


def _batch_sequence(value: object, name: str) -> None:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) == 0:
        raise ValueError(f"{name} must be a nonempty sequence")


class QueryBatchTokenizer:
    """Prepare model inputs separately from target and truncation metadata.

    ``encode_queries`` is label-free for later validation/inference reuse.
    Calling the object on dataset items adds target indices and sample IDs,
    preserving input order and allowing repeated samples/positive functions.
    Only each item's ``query`` enters the tokenizer, with the agreed instruction.

    Token counts include the instruction and tokenizer-added special tokens.
    The tokenizer owns special-token insertion and truncation; no manual EOS or
    chat template is added. Fast-tokenizer offsets ensure actual non-whitespace
    query content survives truncation. Injected tokenizers are copied so their
    caller-owned padding/truncation settings are not changed.
    """

    def __init__(self, tokenizer, *, max_length: int = DEFAULT_MAX_LENGTH,
                 instruction: str = DEFAULT_INSTRUCTION, revision: str | None = None) -> None:
        _settings(max_length, instruction, revision)
        if not callable(tokenizer) or getattr(tokenizer, "is_fast", False) is not True:
            raise ValueError("A fast tokenizer is required for reliable query-content offsets")
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if isinstance(pad_id, bool) or not isinstance(pad_id, Integral) or pad_id < 0:
            raise ValueError("Tokenizer must define a valid pad_token_id; no padding token is invented")
        native_limit = getattr(tokenizer, "model_max_length", None)
        if (isinstance(native_limit, Integral) and not isinstance(native_limit, bool)
                and native_limit > 0 and max_length > native_limit):
            raise ValueError("max_length exceeds the tokenizer's declared context limit")
        self.tokenizer = deepcopy(tokenizer)
        self.tokenizer.padding_side = "left"
        self.tokenizer.truncation_side = "right"
        self.max_length = max_length
        self.instruction = instruction
        self.model_id = MODEL_ID
        # None is permitted only to support explicitly injected offline fixtures.
        # Production loading below always requires an immutable revision.
        self.revision = revision
        self._pad_token_id = int(pad_id)

    @classmethod
    def from_pretrained(cls, *, revision: str, local_files_only: bool = True,
                        max_length: int = DEFAULT_MAX_LENGTH,
                        instruction: str = DEFAULT_INSTRUCTION) -> Self:
        """Load only tokenizer assets; use the encoder's same full commit SHA.

        No model weights are loaded. A download requires the caller to opt in
        with local_files_only=False; imports/construction never download assets.
        """
        _settings(max_length, instruction, revision)
        if revision is None:
            raise ValueError("Pretrained tokenization requires a full checkpoint revision")
        if type(local_files_only) is not bool:
            raise ValueError("local_files_only must be a boolean")
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID, revision=revision, local_files_only=local_files_only,
            trust_remote_code=False, use_fast=True, padding_side="left", truncation_side="right",
        )
        return cls(tokenizer, max_length=max_length, instruction=instruction, revision=revision)

    def encode_queries(self, queries: Sequence[str]) -> dict[str, Tensor]:
        """Return CPU input IDs/masks and per-row length/truncation tensors.

        Actual truncated encoding and original length measurement use the same
        tokenizer and explicit special-token policy. Padding is not included in
        lengths, and counting never truncates the input. Long text is tokenized
        twice to retain exact audit counts; no encoder forward occurs here.
        """
        texts = format_queries(queries, instruction=self.instruction)
        if (self.tokenizer.padding_side != "left" or self.tokenizer.truncation_side != "right"
                or self.tokenizer.pad_token_id != self._pad_token_id):
            raise ValueError("Owned tokenizer padding/truncation policy changed after initialization")
        original = self.tokenizer(
            texts, add_special_tokens=True, padding=False, truncation=False,
            return_attention_mask=False, return_token_type_ids=False, verbose=False,
        )
        rows = original.get("input_ids") if isinstance(original, Mapping) else None
        if (not isinstance(rows, list) or len(rows) != len(texts)
                or any(not isinstance(row, list) or not row for row in rows)):
            raise ValueError("Tokenizer returned invalid original token sequences")
        original_lengths = torch.tensor([len(row) for row in rows], dtype=torch.int64)
        encoded = self.tokenizer(
            texts, add_special_tokens=True, padding=True, truncation=True,
            max_length=self.max_length, return_tensors="pt", return_attention_mask=True,
            return_token_type_ids=False, return_offsets_mapping=True,
        )
        if not isinstance(encoded, Mapping):
            raise ValueError("Tokenizer must return model input tensors")
        ids, mask, offsets = (encoded.get(name) for name in ("input_ids", "attention_mask", "offset_mapping"))
        if (not isinstance(ids, Tensor) or ids.dtype not in (torch.int32, torch.int64)
                or ids.device.type != "cpu" or ids.ndim != 2 or ids.shape[0] != len(texts)
                or not 1 <= ids.shape[1] <= self.max_length):
            raise ValueError("Tokenizer input_ids must be a nonempty CPU integer [batch, length] tensor")
        if (not isinstance(mask, Tensor) or mask.device.type != "cpu" or mask.shape != ids.shape
                or mask.dtype not in (torch.bool, torch.int32, torch.int64)
                or not bool(((mask == 0) | (mask == 1)).all())):
            raise ValueError("Tokenizer attention_mask must be a matching binary CPU tensor")
        if (not isinstance(offsets, Tensor) or offsets.device.type != "cpu" or offsets.shape != (*ids.shape, 2)
                or offsets.dtype not in (torch.int32, torch.int64)):
            raise ValueError("Fast tokenizer must return matching integer character offsets")
        valid = mask.bool()
        if not bool(valid[:, -1].all()) or bool((valid[:, :-1] & ~valid[:, 1:]).any()):
            raise ValueError("Tokenized batches must use left padding and contain real tokens")
        if bool((ids < 0).any()) or bool((ids >= len(self.tokenizer)).any()):
            raise ValueError("Tokenizer returned an ID outside its vocabulary")
        if not bool((ids.masked_select(~valid) == self._pad_token_id).all()):
            raise ValueError("Masked padding positions must contain the configured padding ID")
        retained_lengths = valid.sum(dim=1, dtype=torch.int64)
        expected_lengths = original_lengths.clamp(max=self.max_length)
        if not torch.equal(retained_lengths, expected_lengths) or ids.shape[1] != int(retained_lengths.max()):
            raise ValueError("Token counts disagree with the configured dynamic padding/truncation policy")
        for index, (text, query) in enumerate(zip(texts, queries)):
            # BPE can merge the Query: boundary with initial query characters.
            # Check actual retained character spans instead of prefix token counts.
            query_start = len(text) - len(query)
            content_start = query_start + len(query) - len(query.lstrip())
            content_end = query_start + len(query.rstrip())
            starts, ends = offsets[index].unbind(dim=1)
            if bool(((starts < 0) | (ends < starts) | (ends > len(text))).any()):
                raise ValueError("Tokenizer returned invalid character offsets")
            if not bool((valid[index] & (ends > starts) & (ends > content_start) & (starts < content_end)).any()):
                raise ValueError(f"max_length removes all query content in batch row {index}; increase the token limit")
        dropped = original_lengths - retained_lengths
        return {"input_ids": ids.to(dtype=torch.int64), "attention_mask": mask.to(dtype=torch.int64),
                "original_lengths": original_lengths, "retained_lengths": retained_lengths,
                "dropped_tokens": dropped, "truncated": dropped > 0}

    def __call__(self, samples: Sequence[Mapping]) -> dict:
        """Collate dataset rows without encoding labels or source metadata."""
        _batch_sequence(samples, "Samples")
        queries, labels, sample_ids, query_types = [], [], [], []
        for row in samples:
            if not isinstance(row, Mapping):
                raise ValueError("Each sample must be a mapping from the verified dataset")
            query, label = row.get("query"), row.get("target_index")
            sample_id, query_type = row.get("sample_id"), row.get("query_type")
            if not isinstance(sample_id, str) or not sample_id.strip():
                raise ValueError("Every sample needs a nonempty sample_id")
            if not isinstance(query_type, str) or query_type not in QUERY_TYPES:
                raise ValueError("Every sample needs a supported query_type")
            if isinstance(label, bool) or not isinstance(label, Integral) or not 0 <= label <= torch.iinfo(torch.int64).max:
                raise ValueError("target_index must be a nonnegative int64-compatible integer")
            queries.append(query)
            labels.append(int(label))
            sample_ids.append(sample_id)
            query_types.append(query_type)
        batch = self.encode_queries(queries)
        batch.update(target_indices=torch.tensor(labels, dtype=torch.int64),
                     sample_ids=tuple(sample_ids), query_types=tuple(query_types))
        return batch
