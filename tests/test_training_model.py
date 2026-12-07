"""Offline CPU checks of the frozen query encoder and trainable projection.

All weights are injected or initialized locally. These checks exercise software
contracts, not retrieval quality, and never download a pretrained checkpoint.
"""

from __future__ import annotations

import importlib
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from synthetic_retrieval_v1.training import model as training_model


class ToyEncoder(nn.Module):
    """A local encoder with dropout to expose accidental training-mode changes."""

    def __init__(self, *, dtype=torch.float32):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=1024, model_type="qwen3")
        self.embedding = nn.Embedding(32, 1024, dtype=dtype)
        self.dropout = nn.Dropout(0.75)
        self.grad_enabled_during_forward = None

    def forward(self, input_ids, attention_mask, **kwargs):
        self.grad_enabled_during_forward = torch.is_grad_enabled()
        return SimpleNamespace(last_hidden_state=self.dropout(self.embedding(input_ids)))


class TrainingModelTests(unittest.TestCase):
    def setUp(self):
        # The test's seed is local and is restored even when an assertion fails.
        rng_context = torch.random.fork_rng(devices=[])
        rng_context.__enter__()
        self.addCleanup(rng_context.__exit__, None, None, None)
        torch.manual_seed(719)

    def wrapper(self, *, dtype=torch.float32):
        return training_model.ProjectionQueryEncoder(ToyEncoder(dtype=dtype))

    @staticmethod
    def inputs():
        return (
            torch.tensor([[1, 2, 3, 0], [0, 4, 5, 6]], dtype=torch.long),
            torch.tensor([[1, 1, 1, 0], [0, 1, 1, 1]], dtype=torch.long),
        )

    def test_constants_describe_the_selected_backbone_and_target_space(self):
        self.assertEqual(training_model.MODEL_ID, "Qwen/Qwen3-Embedding-0.6B")
        self.assertEqual(training_model.INPUT_DIM, 1024)
        self.assertEqual(training_model.OUTPUT_DIM, 256)
        self.assertIsInstance(training_model.DEFAULT_INSTRUCTION, str)
        self.assertTrue(training_model.DEFAULT_INSTRUCTION.strip())

    def test_query_instruction_is_explicit_and_original_queries_are_unchanged(self):
        queries = ["Where is the redirect limit checked?", "How are cookies selected?"]
        before = queries.copy()
        actual = training_model.format_queries(queries)
        self.assertEqual(actual, [
            f"Instruct: {training_model.DEFAULT_INSTRUCTION}\nQuery:{query}"
            for query in queries
        ])
        self.assertEqual(queries, before)
        self.assertEqual(
            training_model.format_queries(("  keep this text  ",), instruction="Find code."),
            ["Instruct: Find code.\nQuery:  keep this text  "],
        )

    def test_empty_or_non_text_queries_and_instructions_are_rejected(self):
        for queries in ([], [""], [" \n"], [None], [17], "single string"):
            with self.subTest(queries=queries):
                with self.assertRaises((ValueError, TypeError)):
                    training_model.format_queries(queries)
        for instruction in ("", " \t", None, 17):
            with self.subTest(instruction=instruction):
                with self.assertRaises((ValueError, TypeError)):
                    training_model.format_queries(["a query"], instruction=instruction)

    def test_pooling_selects_last_valid_token_for_left_right_and_mixed_padding(self):
        hidden = torch.arange(4 * 5 * 1024, dtype=torch.float32).reshape(4, 5, 1024)
        mask = torch.tensor([
            [1, 1, 1, 0, 0],  # Right padding.
            [0, 0, 1, 1, 1],  # Left padding in the same batch.
            [1, 1, 1, 1, 1],  # Unpadded.
            [0, 1, 0, 1, 0],  # Select by actual mask position, not token count.
        ])
        actual = training_model.last_token_pool(hidden, mask)
        expected = hidden[torch.arange(4), torch.tensor([2, 4, 4, 3])]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_pooling_accepts_boolean_masks_and_preserves_feature_dtype(self):
        hidden = torch.ones(2, 3, 1024, dtype=torch.bfloat16)
        mask = torch.tensor([[True, True, False], [False, True, True]])
        actual = training_model.last_token_pool(hidden, mask)
        self.assertEqual(actual.shape, (2, 1024))
        self.assertEqual(actual.dtype, torch.bfloat16)

    def test_pooling_rejects_invalid_shapes_or_empty_token_rows(self):
        cases = [
            (torch.ones(2, 3), torch.ones(2, 3)),
            (torch.ones(2, 3, 1024), torch.ones(2, 3, 1)),
            (torch.ones(2, 3, 1024), torch.ones(1, 3)),
            (torch.ones(2, 3, 1024), torch.ones(2, 2)),
            (torch.ones(2, 0, 1024), torch.ones(2, 0)),
            (torch.ones(0, 3, 1024), torch.ones(0, 3)),
            (torch.ones(2, 3, 1024), torch.tensor([[0, 0, 0], [1, 1, 1]])),
        ]
        for hidden, mask in cases:
            with self.subTest(hidden=hidden.shape, mask=mask.shape):
                with self.assertRaises(ValueError):
                    training_model.last_token_pool(hidden, mask)

    def test_pooling_rejects_nonbinary_or_nonfinite_masks(self):
        hidden = torch.ones(1, 3, 1024)
        for mask in (
            torch.tensor([[1, 2, 0]]),
            torch.tensor([[1, -1, 0]]),
            torch.tensor([[1.0, 0.5, 0.0]]),
            torch.tensor([[1.0, float("nan"), 0.0]]),
            torch.tensor([[1.0, float("inf"), 0.0]]),
        ):
            with self.subTest(mask=mask):
                with self.assertRaises(ValueError):
                    training_model.last_token_pool(hidden, mask)

    def test_output_is_finite_float32_unit_norm_with_256_dimensions(self):
        model = self.wrapper()
        actual = model(*self.inputs())
        self.assertEqual(actual.shape, (2, 256))
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(torch.isfinite(actual).all().item())
        torch.testing.assert_close(actual.norm(dim=-1), torch.ones(2), rtol=1e-5, atol=1e-6)

    def test_only_projection_parameters_are_trainable(self):
        model = self.wrapper()
        self.assertIsInstance(model.projection, nn.Linear)
        self.assertEqual(model.projection.in_features, 1024)
        self.assertEqual(model.projection.out_features, 256)
        self.assertTrue(all(not parameter.requires_grad for parameter in model.encoder.parameters()))
        self.assertTrue(all(parameter.requires_grad for parameter in model.projection.parameters()))
        self.assertEqual(
            {id(parameter) for parameter in model.trainable_parameters()},
            {id(parameter) for parameter in model.projection.parameters()},
        )

    def test_training_step_changes_projection_but_never_encoder(self):
        model = self.wrapper()
        model.train()
        encoder_before = {key: value.clone() for key, value in model.encoder.state_dict().items()}
        projection_before = {key: value.clone() for key, value in model.projection.state_dict().items()}
        optimizer = torch.optim.SGD(model.trainable_parameters(), lr=0.2)
        targets = torch.nn.functional.normalize(torch.randn(2, 256), dim=-1)
        output = model(*self.inputs())
        loss = -(output * targets).sum(dim=-1).mean()
        loss.backward()
        self.assertFalse(model.encoder.grad_enabled_during_forward)
        self.assertTrue(all(parameter.grad is None for parameter in model.encoder.parameters()))
        self.assertTrue(any(
            parameter.grad is not None and parameter.grad.abs().sum().item() > 0
            for parameter in model.projection.parameters()
        ))
        optimizer.step()
        for key, before in encoder_before.items():
            torch.testing.assert_close(model.encoder.state_dict()[key], before, rtol=0, atol=0)
        self.assertTrue(any(
            not torch.equal(before, model.projection.state_dict()[key])
            for key, before in projection_before.items()
        ))

    def test_wrapper_training_mode_keeps_encoder_eval_and_disables_its_dropout(self):
        model = self.wrapper()
        for mode in (True, False, True):
            self.assertIs(model.train(mode), model)
            self.assertEqual(model.training, mode)
            self.assertFalse(model.encoder.training)
            self.assertFalse(model.encoder.dropout.training)
            first = model(*self.inputs())
            second = model(*self.inputs())
            torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_bfloat16_backbone_features_are_converted_to_float32_for_projection(self):
        model = self.wrapper(dtype=torch.bfloat16)
        self.assertEqual(model.encoder.embedding.weight.dtype, torch.bfloat16)
        self.assertEqual(model.projection.weight.dtype, torch.float32)
        actual = model(*self.inputs())
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(torch.isfinite(actual).all().item())
        (-actual[:, 0].mean()).backward()
        self.assertIsNotNone(model.projection.weight.grad)
        self.assertEqual(model.projection.weight.grad.dtype, torch.float32)

    def test_zero_or_nonfinite_projection_output_is_rejected(self):
        for value in (0.0, float("nan"), float("inf")):
            with self.subTest(value=value):
                model = self.wrapper()
                with torch.no_grad():
                    for parameter in model.projection.parameters():
                        parameter.fill_(value)
                with self.assertRaises(ValueError):
                    model(*self.inputs())

    def test_finite_projection_with_overflowing_or_unstable_norm_is_rejected(self):
        for value in (1e20, 1e-20):
            with self.subTest(bias=value):
                model = self.wrapper()
                with torch.no_grad():
                    model.projection.weight.zero_()
                    model.projection.bias.fill_(value)
                # The output elements themselves are finite: these cases need
                # the separate norm guard, rather than a NaN/Inf element check.
                self.assertTrue(torch.isfinite(model.projection.bias).all().item())
                with self.assertRaises(ValueError):
                    model(*self.inputs())

    def test_cpu_autocast_keeps_projection_and_unit_output_in_float32(self):
        model = self.wrapper(dtype=torch.bfloat16)
        head_observations = []

        def observe_head(module, inputs):
            head_observations.append((inputs[0].dtype, torch.is_autocast_enabled("cpu")))

        handle = model.projection.register_forward_pre_hook(observe_head)
        self.addCleanup(handle.remove)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            actual = model(*self.inputs())
        self.assertEqual(head_observations, [(torch.float32, False)])
        self.assertEqual(model.projection.weight.dtype, torch.float32)
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(torch.isfinite(actual).all().item())
        torch.testing.assert_close(actual.norm(dim=-1), torch.ones(2), rtol=1e-5, atol=1e-6)
        (-actual[:, 0].mean()).backward()
        self.assertEqual(model.projection.weight.grad.dtype, torch.float32)

    def test_non_qwen_or_incompatible_hidden_dimension_is_rejected(self):
        for key, value in (("hidden_size", 768), ("model_type", "bert")):
            encoder = ToyEncoder()
            setattr(encoder.config, key, value)
            with self.subTest(key=key, value=value):
                with self.assertRaises(ValueError):
                    training_model.ProjectionQueryEncoder(encoder)

    def test_immutable_revision_is_required_before_loading(self):
        with patch("transformers.AutoModel.from_pretrained") as load:
            with self.assertRaises(TypeError):
                training_model.ProjectionQueryEncoder.from_pretrained()
            for revision in (None, "", "main", "v1.0", "a" * 39, "a" * 41, "z" * 40):
                with self.subTest(revision=revision):
                    with self.assertRaises((ValueError, TypeError)):
                        training_model.ProjectionQueryEncoder.from_pretrained(revision=revision)
            load.assert_not_called()

    def test_loader_pins_weights_and_defaults_to_local_safetensors_without_remote_code(self):
        encoder = ToyEncoder(dtype=torch.bfloat16)
        with patch("transformers.AutoModel.from_pretrained", return_value=encoder) as load:
            model = training_model.ProjectionQueryEncoder.from_pretrained(revision="a" * 40)
        self.assertIs(model.encoder, encoder)
        load.assert_called_once()
        args, kwargs = load.call_args
        self.assertEqual(args, (training_model.MODEL_ID,))
        self.assertEqual(kwargs["revision"], "a" * 40)
        self.assertIs(kwargs["local_files_only"], True)
        self.assertIs(kwargs["trust_remote_code"], False)
        self.assertIs(kwargs["use_safetensors"], True)
        self.assertEqual(kwargs.get("dtype", kwargs.get("torch_dtype")), torch.bfloat16)
        self.assertTrue(all(not parameter.requires_grad for parameter in model.encoder.parameters()))
        self.assertEqual(model.projection.weight.dtype, torch.float32)

    def test_loader_respects_explicit_cpu_dtype_and_local_files_policy(self):
        with patch("transformers.AutoModel.from_pretrained", return_value=ToyEncoder()) as load:
            model = training_model.ProjectionQueryEncoder.from_pretrained(
                revision="0" * 40, local_files_only=False, device="cpu", dtype=torch.float32,
            )
        self.assertIs(load.call_args.kwargs["local_files_only"], False)
        self.assertEqual(
            load.call_args.kwargs.get("dtype", load.call_args.kwargs.get("torch_dtype")),
            torch.float32,
        )
        self.assertEqual(model.projection.weight.device.type, "cpu")

    def test_invalid_device_is_rejected_before_loading_weights(self):
        with patch("transformers.AutoModel.from_pretrained") as load:
            with self.assertRaises((ValueError, RuntimeError, TypeError)):
                training_model.ProjectionQueryEncoder.from_pretrained(
                    revision="a" * 40, device="definitely-not-a-device",
                )
            load.assert_not_called()

    def test_import_does_not_load_weights_mutate_torch_settings_or_environment(self):
        environment_before = dict(os.environ)
        rng_before = torch.get_rng_state().clone()
        settings_before = (torch.get_default_dtype(), torch.is_grad_enabled(), torch.get_num_threads())
        with patch("transformers.AutoModel.from_pretrained") as load:
            importlib.reload(training_model)
            load.assert_not_called()
        self.assertEqual(dict(os.environ), environment_before)
        torch.testing.assert_close(torch.get_rng_state(), rng_before, rtol=0, atol=0)
        self.assertEqual(
            (torch.get_default_dtype(), torch.is_grad_enabled(), torch.get_num_threads()),
            settings_before,
        )

    def test_actual_tiny_random_qwen_encoder_runs_without_downloads(self):
        from transformers import AutoModel, Qwen3Config

        config = Qwen3Config(
            hidden_size=1024, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=8, num_key_value_heads=2, head_dim=8,
            vocab_size=32, max_position_embeddings=32, attention_dropout=0.0,
        )
        encoder = AutoModel.from_config(config)
        model = training_model.ProjectionQueryEncoder(encoder)
        model.train()
        actual = model(*self.inputs())
        self.assertEqual(actual.shape, (2, 256))
        torch.testing.assert_close(actual.norm(dim=-1), torch.ones(2), rtol=1e-5, atol=1e-6)
        (-actual[:, 0].mean()).backward()
        self.assertTrue(all(parameter.grad is None for parameter in encoder.parameters()))
        self.assertIsNotNone(model.projection.weight.grad)


if __name__ == "__main__":
    unittest.main()
