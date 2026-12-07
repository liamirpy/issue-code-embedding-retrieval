"""Offline checks of query tokenization, padding and query/label pairing.

The tokenizer vocabulary and weights-free backend are built locally; no model
checkpoint, network request or production dataset is used by these checks.
"""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from synthetic_retrieval_v1.training.model import (
    DEFAULT_INSTRUCTION, MODEL_ID, format_queries, last_token_pool,
)
from synthetic_retrieval_v1.training.tokenization import QueryBatchTokenizer


REVISION = "a" * 40
INSTRUCTION = "Find code."


def local_tokenizer(*, special_tokens=True, model_max_length=32768):
    vocabulary = {
        token: index for index, token in enumerate((
            "[PAD]", "[UNK]", "[BOS]", "[EOS]", "Instruct", ":", "Find",
            "code", ".", "Query", "alpha", "beta", "gamma", "delta",
            "extra", "words", "retain", "text", "?",
        ))
    }
    backend = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    if special_tokens:
        backend.post_processor = processors.TemplateProcessing(
            single="[BOS] $A [EOS]",
            special_tokens=[("[BOS]", vocabulary["[BOS]"]),
                            ("[EOS]", vocabulary["[EOS]"])],
        )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]",
        bos_token="[BOS]", eos_token="[EOS]", model_max_length=model_max_length,
    )


def sample(query="alpha beta", *, index=2, sample_id="sample-1", query_type="functional"):
    return {"query": query, "target_index": index,
            "sample_id": sample_id, "query_type": query_type}


class TrainingTokenizationTests(unittest.TestCase):
    def wrapper(self, *, max_length=1024, instruction=INSTRUCTION, tokenizer=None):
        return QueryBatchTokenizer(
            local_tokenizer() if tokenizer is None else tokenizer,
            max_length=max_length, instruction=instruction,
        )

    def test_default_configuration_records_backbone_and_instruction(self):
        wrapper = QueryBatchTokenizer(local_tokenizer())
        self.assertEqual(wrapper.model_id, MODEL_ID)
        self.assertEqual(wrapper.instruction, DEFAULT_INSTRUCTION)
        self.assertEqual(wrapper.max_length, 1024)
        self.assertIsNone(wrapper.revision)

    def test_tokenizer_settings_are_copied_without_changing_the_original(self):
        tokenizer = local_tokenizer()
        tokenizer.padding_side = "right"
        tokenizer.truncation_side = "left"
        before_backend = tokenizer.backend_tokenizer.to_str()
        wrapper = self.wrapper(tokenizer=tokenizer, max_length=10)
        batch = wrapper.encode_queries(["alpha beta gamma", "alpha"])
        self.assertEqual(tokenizer.padding_side, "right")
        self.assertEqual(tokenizer.truncation_side, "left")
        self.assertEqual(tokenizer.backend_tokenizer.to_str(), before_backend)
        # Right truncation keeps alpha (ID 10), while a left-truncating backend
        # would keep gamma. EOS survives the tokenizer's post-processing.
        self.assertEqual(batch["input_ids"][0, -2:].tolist(), [10, 3])

    def test_output_matches_the_actual_local_fast_tokenizer(self):
        tokenizer = local_tokenizer()
        expected_tokenizer = deepcopy(tokenizer)
        expected_tokenizer.padding_side = "left"
        expected_tokenizer.truncation_side = "right"
        queries = ["alpha beta gamma", "delta"]
        expected = expected_tokenizer(
            format_queries(queries, INSTRUCTION), padding=True, truncation=True,
            max_length=1024, return_tensors="pt",
        )
        actual = self.wrapper(tokenizer=tokenizer).encode_queries(queries)
        torch.testing.assert_close(actual["input_ids"], expected["input_ids"])
        torch.testing.assert_close(actual["attention_mask"], expected["attention_mask"])

    def test_left_padding_marks_only_real_tokens_and_preserves_the_final_token(self):
        batch = self.wrapper().encode_queries(["alpha beta gamma", "delta"])
        mask = batch["attention_mask"]
        self.assertEqual(mask[0].tolist(), [1] * 12)
        self.assertEqual(mask[1].tolist(), [0, 0] + [1] * 10)
        self.assertEqual(batch["input_ids"][1, :2].tolist(), [0, 0])
        hidden = torch.arange(2 * 12 * 3, dtype=torch.float32).reshape(2, 12, 3)
        torch.testing.assert_close(last_token_pool(hidden, mask), hidden[:, -1])

    def test_truncation_reports_full_and_retained_lengths_including_special_tokens(self):
        queries = ["alpha beta gamma delta", "alpha"]
        batch = self.wrapper(max_length=11).encode_queries(queries)
        self.assertEqual(batch["original_lengths"].tolist(), [13, 10])
        self.assertEqual(batch["retained_lengths"].tolist(), [11, 10])
        self.assertEqual(batch["dropped_tokens"].tolist(), [2, 0])
        self.assertEqual(batch["truncated"].tolist(), [True, False])
        self.assertEqual(batch["attention_mask"].sum(dim=1).tolist(), [11, 10])

    def test_truncation_preserves_special_eos_and_the_beginning_of_the_query(self):
        batch = self.wrapper(max_length=10).encode_queries(["alpha beta gamma delta"])
        self.assertEqual(batch["input_ids"][0].tolist(), [2, 4, 5, 6, 7, 8, 9, 5, 10, 3])
        self.assertEqual(batch["dropped_tokens"].tolist(), [3])

    def test_untruncated_reports_have_zero_dropped_tokens(self):
        batch = self.wrapper().encode_queries(["alpha beta", "gamma"])
        torch.testing.assert_close(batch["original_lengths"], batch["retained_lengths"])
        self.assertEqual(batch["dropped_tokens"].tolist(), [0, 0])
        self.assertEqual(batch["truncated"].tolist(), [False, False])

    def test_encoded_fields_have_cpu_integer_or_boolean_tensor_types(self):
        batch = self.wrapper().encode_queries(("alpha", "beta gamma"))
        for key in ("input_ids", "attention_mask", "original_lengths", "retained_lengths", "dropped_tokens"):
            with self.subTest(key=key):
                self.assertIsInstance(batch[key], torch.Tensor)
                self.assertEqual(batch[key].dtype, torch.int64)
                self.assertEqual(batch[key].device.type, "cpu")
        self.assertEqual(batch["truncated"].dtype, torch.bool)
        self.assertEqual(tuple(batch["truncated"].shape), (2,))

    def test_batch_carries_each_query_label_and_metadata_in_input_order(self):
        rows = [sample("delta", index=7, sample_id="sample-b", query_type="edge_case"),
                sample("alpha beta", index=2, sample_id="sample-a"),
                sample("gamma", index=9, sample_id="sample-c", query_type="hypothetical_troubleshooting")]
        batch = self.wrapper()(rows)
        self.assertEqual(batch["target_indices"].tolist(), [7, 2, 9])
        self.assertEqual(batch["target_indices"].dtype, torch.int64)
        self.assertEqual(batch["target_indices"].device.type, "cpu")
        self.assertEqual(batch["sample_ids"], ("sample-b", "sample-a", "sample-c"))
        self.assertEqual(batch["query_types"], ("edge_case", "functional", "hypothetical_troubleshooting"))
        expected = self.wrapper().encode_queries([row["query"] for row in rows])
        torch.testing.assert_close(batch["input_ids"], expected["input_ids"])

    def test_metadata_never_enters_the_encoder_text(self):
        base = sample("alpha beta")
        extra = dict(base, function_id="SECRET_FUNCTION", source_file="SECRET_PATH.py",
                     repository="SECRET_REPOSITORY", inventory_entry_id="SECRET_INVENTORY",
                     run_record="SECRET_RUN", arbitrary={"query": "WRONG_TEXT"})
        plain = self.wrapper()([base])
        enriched = self.wrapper()([extra])
        torch.testing.assert_close(plain["input_ids"], enriched["input_ids"])
        torch.testing.assert_close(plain["attention_mask"], enriched["attention_mask"])

    def test_samples_and_queries_are_not_mutated(self):
        rows = [sample("  alpha beta  "), sample("gamma", index=3, sample_id="sample-2")]
        original = deepcopy(rows)
        self.wrapper()(rows)
        self.assertEqual(rows, original)

    def test_repeated_rows_and_targets_are_valid_for_sampling_with_replacement(self):
        row = sample()
        batch = self.wrapper()([row, row, sample("gamma", sample_id="sample-2")])
        self.assertEqual(batch["target_indices"].tolist(), [2, 2, 2])
        self.assertEqual(batch["sample_ids"], ("sample-1", "sample-1", "sample-2"))

    def test_numpy_integer_targets_and_the_int64_boundary_are_accepted(self):
        rows = [sample(index=np.int64(8)), sample(index=np.uint64(2**63 - 1), sample_id="sample-2")]
        batch = self.wrapper()(rows)
        self.assertEqual(batch["target_indices"].tolist(), [8, 2**63 - 1])

    def test_invalid_target_indices_are_rejected_instead_of_silently_cast(self):
        for target in (-1, True, False, np.bool_(True), 1.0, "1", None, 2**63,
                       np.uint64(2**63), torch.tensor(2)):
            with self.subTest(target=repr(target)):
                with self.assertRaises((TypeError, ValueError)):
                    self.wrapper()([sample(index=target)])

    def test_missing_required_sample_fields_are_rejected(self):
        for missing in ("query", "target_index", "sample_id", "query_type"):
            row = sample()
            row.pop(missing)
            with self.subTest(missing=missing):
                with self.assertRaises((TypeError, ValueError)):
                    self.wrapper()([row])

    def test_invalid_sample_metadata_is_rejected(self):
        for field, bad_values in (("sample_id", (None, "", " \t", 5)),
                                  ("query_type", (None, "", "other", 5))):
            for bad in bad_values:
                row = sample()
                row[field] = bad
                with self.subTest(field=field, bad=bad):
                    with self.assertRaises((TypeError, ValueError)):
                        self.wrapper()([row])

    def test_empty_non_sequence_or_non_mapping_batches_are_rejected(self):
        for rows in ([], (), "alpha", b"alpha", None, [None], [17],
                     iter([sample()])):
            with self.subTest(rows=repr(rows)):
                with self.assertRaises((TypeError, ValueError)):
                    self.wrapper()(rows)

    def test_invalid_queries_are_rejected(self):
        for queries in ([], (), "alpha", b"alpha", None, [""], [" \n"],
                        [None], [17], iter(["alpha"])):
            with self.subTest(queries=repr(queries)):
                with self.assertRaises((TypeError, ValueError)):
                    self.wrapper().encode_queries(queries)

    def test_max_length_must_leave_at_least_one_actual_query_character(self):
        for max_length in (1, 8, 9):
            with self.subTest(max_length=max_length):
                with self.assertRaises((TypeError, ValueError)):
                    self.wrapper(max_length=max_length).encode_queries(["alpha beta"])
        # The first query token starts at position 8, before the special EOS.
        self.assertEqual(self.wrapper(max_length=10).encode_queries(["alpha beta"])["retained_lengths"].tolist(), [10])

    def test_leading_query_whitespace_does_not_count_as_retained_query_content(self):
        with self.assertRaises((TypeError, ValueError)):
            self.wrapper(max_length=9).encode_queries(["    alpha beta"])
        batch = self.wrapper(max_length=10).encode_queries(["    alpha beta"])
        self.assertEqual(batch["input_ids"][0, -2:].tolist(), [10, 3])

    def test_token_spanning_the_prefix_query_boundary_counts_as_query_content(self):
        tokenizer = local_tokenizer()
        # WhitespaceSplit keeps Query:alpha as one token with a source offset
        # spanning the prefix and query. A character-overlap check must accept it.
        tokenizer.backend_tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        batch = self.wrapper(tokenizer=tokenizer, max_length=6).encode_queries(["alpha beta"])
        self.assertEqual(batch["retained_lengths"].tolist(), [6])
        self.assertEqual(batch["truncated"].tolist(), [True])

    def test_zero_width_offsets_inside_query_do_not_count_as_retained_content(self):
        wrapper = self.wrapper()
        original_call = PreTrainedTokenizerFast.__call__
        query = "alpha beta"
        inside_query = len(format_queries([query], INSTRUCTION)[0]) - len(query) + 1

        def zero_width_offsets(tokenizer, *args, **kwargs):
            encoded = original_call(tokenizer, *args, **kwargs)
            if kwargs.get("return_offsets_mapping"):
                # Keep valid IDs, masks and lengths, but replace every span by
                # an empty span positioned inside the query's character range.
                encoded["offset_mapping"].fill_(inside_query)
            return encoded

        with patch.object(PreTrainedTokenizerFast, "__call__", new=zero_width_offsets):
            with self.assertRaisesRegex(ValueError, "query content"):
                wrapper.encode_queries([query])

    def test_invalid_max_length_values_are_rejected(self):
        for value in (0, -1, True, 12.5, "1024", None, 32769):
            with self.subTest(value=value):
                with self.assertRaises((TypeError, ValueError)):
                    self.wrapper(max_length=value)

    def test_configured_length_cannot_exceed_a_normal_tokenizer_limit(self):
        with self.assertRaises((TypeError, ValueError)):
            self.wrapper(max_length=33, tokenizer=local_tokenizer(model_max_length=32))
        self.wrapper(max_length=32, tokenizer=local_tokenizer(model_max_length=32))
        # Hugging Face's enormous sentinel means that no tokenizer limit is set.
        self.wrapper(max_length=1024, tokenizer=local_tokenizer(model_max_length=10**30))

    def test_empty_or_non_text_instructions_are_rejected(self):
        for value in ("", " \t", None, 3):
            with self.subTest(value=value):
                with self.assertRaises((TypeError, ValueError)):
                    self.wrapper(instruction=value)

    def test_fast_tokenizer_and_pad_token_are_required(self):
        no_padding = local_tokenizer()
        no_padding.pad_token = None
        for tokenizer in (None, object(), no_padding,
                          SimpleNamespace(is_fast=False, pad_token_id=0, model_max_length=32768)):
            with self.subTest(tokenizer=repr(tokenizer)):
                with self.assertRaises((TypeError, ValueError)):
                    QueryBatchTokenizer(tokenizer, instruction=INSTRUCTION)

    def test_optional_constructor_revision_must_be_a_full_commit(self):
        wrapper = QueryBatchTokenizer(local_tokenizer(), revision=REVISION)
        self.assertEqual(wrapper.revision, REVISION)
        for revision in ("main", "abc123", "g" * 40, "", 5):
            with self.subTest(revision=revision):
                with self.assertRaises((TypeError, ValueError)):
                    QueryBatchTokenizer(local_tokenizer(), revision=revision)

    def test_from_pretrained_is_pinned_offline_fast_and_uses_matching_settings(self):
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=local_tokenizer()) as load:
            wrapper = QueryBatchTokenizer.from_pretrained(revision=REVISION, instruction=INSTRUCTION)
        load.assert_called_once_with(
            MODEL_ID, revision=REVISION, local_files_only=True, trust_remote_code=False,
            use_fast=True, padding_side="left", truncation_side="right",
        )
        self.assertEqual(wrapper.revision, REVISION)
        self.assertEqual(wrapper.instruction, INSTRUCTION)
        self.assertEqual(wrapper.max_length, 1024)

    def test_remote_loading_requires_an_explicit_opt_out_of_offline_mode(self):
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=local_tokenizer()) as load:
            QueryBatchTokenizer.from_pretrained(revision=REVISION, local_files_only=False,
                                               max_length=128, instruction=INSTRUCTION)
        self.assertIs(load.call_args.kwargs["local_files_only"], False)

    def test_invalid_pretrained_configuration_is_rejected_before_loading(self):
        invalid = ({"revision": "main"}, {"revision": None}, {"revision": "g" * 40},
                   {"revision": REVISION, "local_files_only": 1},
                   {"revision": REVISION, "max_length": 0},
                   {"revision": REVISION, "max_length": 32769},
                   {"revision": REVISION, "instruction": ""})
        with patch("transformers.AutoTokenizer.from_pretrained") as load:
            for kwargs in invalid:
                with self.subTest(kwargs=kwargs):
                    with self.assertRaises((TypeError, ValueError)):
                        QueryBatchTokenizer.from_pretrained(**kwargs)
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
