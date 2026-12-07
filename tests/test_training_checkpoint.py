"""Offline projection checkpoint checks using only local CPU toy weights."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from safetensors.torch import load as load_tensors, save as save_tensors
import torch
from torch import nn

from synthetic_retrieval_v1.training import checkpoint
from synthetic_retrieval_v1.training.model import ProjectionQueryEncoder


REVISION = "ab" * 20


class ToyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=1024, model_type="qwen3")
        self.embedding = nn.Embedding(8, 1024)

    def forward(self, input_ids, attention_mask, **kwargs):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


class TrainingCheckpointTests(unittest.TestCase):
    def setUp(self):
        context = torch.random.fork_rng(devices=[])
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        torch.manual_seed(53)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.model = self.wrapper()

    @staticmethod
    def wrapper(revision=REVISION):
        return ProjectionQueryEncoder(ToyEncoder(), revision=revision)

    def save(self, **kwargs):
        return checkpoint.save_projection_checkpoint(self.root / "checkpoint", self.model,
                                                     metadata=kwargs or {"epoch": 2, "step": 17})

    @staticmethod
    def manifest(directory):
        return json.loads((directory / "manifest.json").read_text())

    @staticmethod
    def write_manifest(directory, manifest):
        (directory / "manifest.json").write_text(json.dumps(manifest))

    def rewrite_weights(self, directory, state):
        data = save_tensors(state)
        (directory / checkpoint.WEIGHTS_FILENAME).write_bytes(data)
        manifest = self.manifest(directory)
        manifest["files"][checkpoint.WEIGHTS_FILENAME] = hashlib.sha256(data).hexdigest()
        self.write_manifest(directory, manifest)

    def assert_load_fails_unchanged(self, directory, model=None):
        model = model or self.model
        before = {key: value.clone() for key, value in model.state_dict().items()}
        with self.assertRaises(checkpoint.CheckpointIntegrityError):
            checkpoint.load_projection_checkpoint(directory, model)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0, equal_nan=True)

    def test_round_trip_restores_identical_weights_predictions_and_metadata(self):
        directory = self.save(epoch=4, notes=["local", {"verified": True}], optional=None)
        restored = self.wrapper()
        restored.encoder.load_state_dict(self.model.encoder.state_dict())
        metadata = checkpoint.load_projection_checkpoint(directory, restored)
        self.assertEqual(metadata, {"epoch": 4, "notes": ["local", {"verified": True}], "optional": None})
        inputs = torch.tensor([[1, 2, 0], [0, 3, 4]])
        masks = torch.tensor([[1, 1, 0], [0, 1, 1]])
        torch.testing.assert_close(restored(inputs, masks), self.model(inputs, masks), rtol=0, atol=0)

    def test_artifact_contains_only_projection_weights_and_json_manifest(self):
        directory = self.save()
        self.assertEqual({path.name for path in directory.iterdir()}, {"manifest.json", "projection.safetensors"})
        state = load_tensors((directory / "projection.safetensors").read_bytes())
        self.assertEqual(set(state), {"projection.weight", "projection.bias"})
        self.assertEqual(state["projection.weight"].shape, (256, 1024))
        self.assertEqual(state["projection.bias"].shape, (256,))
        self.assertTrue(all(value.dtype == torch.float32 for value in state.values()))
        manifest = self.manifest(directory)
        self.assertEqual(manifest["model"]["revision"], REVISION)
        self.assertNotIn("optimizer", manifest)

    def test_save_preserves_model_placement_modes_parameters_and_gradients(self):
        self.model.train()
        for value in self.model.projection.parameters():
            value.grad = torch.ones_like(value)
        before = {key: value.clone() for key, value in self.model.state_dict().items()}
        identities = [id(value) for value in self.model.parameters()]
        self.save()
        self.assertTrue(self.model.training)
        self.assertFalse(self.model.encoder.training)
        self.assertEqual([id(value) for value in self.model.parameters()], identities)
        for key, value in self.model.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)
            self.assertEqual(value.device.type, "cpu")
        for value in self.model.projection.parameters():
            torch.testing.assert_close(value.grad, torch.ones_like(value))

    def test_load_changes_only_head_and_preserves_parameter_objects_gradients_and_mode(self):
        directory = self.save()
        target = self.wrapper()
        target.eval()
        backbone = {key: value.clone() for key, value in target.encoder.state_dict().items()}
        identities = [id(value) for value in target.parameters()]
        for value in target.projection.parameters():
            value.grad = torch.ones_like(value)
        checkpoint.load_projection_checkpoint(directory, target)
        self.assertFalse(target.training)
        self.assertFalse(target.encoder.training)
        self.assertEqual([id(value) for value in target.parameters()], identities)
        for key, value in target.encoder.state_dict().items():
            torch.testing.assert_close(value, backbone[key], rtol=0, atol=0)
        self.assertTrue(all(not value.requires_grad for value in target.encoder.parameters()))
        for value in target.projection.parameters():
            self.assertTrue(value.requires_grad)
            torch.testing.assert_close(value.grad, torch.ones_like(value))

    def test_revision_comparison_ignores_hexadecimal_case(self):
        self.model.revision = REVISION.upper()
        directory = self.save()
        checkpoint.load_projection_checkpoint(directory, self.wrapper(REVISION.lower()))
        self.assertEqual(self.manifest(directory)["model"]["revision"], REVISION)

    def test_save_requires_full_model_revision_before_creating_output(self):
        for revision in (None, "main", "a" * 39, "x" * 40, 12):
            with self.subTest(revision=revision):
                self.model.revision = revision
                with self.assertRaises(checkpoint.CheckpointIntegrityError):
                    self.save()
                self.assertFalse((self.root / "checkpoint").exists())

    def test_load_rejects_wrong_pinned_model_revision_without_mutation(self):
        directory = self.save()
        self.assert_load_fails_unchanged(directory, self.wrapper("c" * 40))

    def test_save_rejects_unexpected_model_id(self):
        self.model.model_id = "other/model"
        with self.assertRaises(checkpoint.CheckpointIntegrityError):
            self.save()

    def test_invalid_metadata_is_rejected_before_creating_output(self):
        for metadata in ([], {1: "lossy key"}, {"value": float("nan")}, {"value": float("inf")},
                         {"value": object()}, {"value": (1, 2)}):
            with self.subTest(metadata=metadata):
                with self.assertRaises(checkpoint.CheckpointIntegrityError):
                    checkpoint.save_projection_checkpoint(self.root / "checkpoint", self.model, metadata=metadata)
                self.assertFalse((self.root / "checkpoint").exists())

    def test_cyclic_metadata_is_rejected(self):
        metadata = {}
        metadata["cycle"] = metadata
        with self.assertRaises(checkpoint.CheckpointIntegrityError):
            checkpoint.save_projection_checkpoint(self.root / "checkpoint", self.model, metadata=metadata)

    def test_nested_metadata_cannot_override_reserved_manifest_identity(self):
        directory = self.save(schema_version=999, model={"revision": "wrong"}, files={"../escape": "bad"})
        manifest = self.manifest(directory)
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(manifest["model"]["revision"], REVISION)
        self.assertEqual(manifest["metadata"]["schema_version"], 999)
        checkpoint.load_projection_checkpoint(directory, self.wrapper())

    def test_save_never_overwrites_an_existing_checkpoint(self):
        directory = self.save()
        before = {path.name: path.read_bytes() for path in directory.iterdir()}
        with self.assertRaises(checkpoint.CheckpointIntegrityError):
            self.save(epoch=99)
        self.assertEqual({path.name: path.read_bytes() for path in directory.iterdir()}, before)

    def test_atomic_publish_refuses_a_destination_created_during_save(self):
        original = checkpoint._publish_bundle

        def competing_publish(staging, output):
            output.mkdir()
            (output / "keep.txt").write_text("competing result")
            return original(staging, output)

        with patch.object(checkpoint, "_publish_bundle", side_effect=competing_publish):
            with self.assertRaises(checkpoint.CheckpointIntegrityError):
                self.save()
        self.assertEqual((self.root / "checkpoint" / "keep.txt").read_text(), "competing result")
        self.assertEqual({path.name for path in self.root.iterdir()}, {"checkpoint"})

    def test_failed_publish_cleans_up_unpublished_temporary_directory(self):
        with patch.object(checkpoint, "_publish_bundle", side_effect=OSError("injected publish error")):
            with self.assertRaises(checkpoint.CheckpointIntegrityError):
                self.save()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_tampered_weight_bytes_are_rejected_before_mutation(self):
        directory = self.save()
        path = directory / "projection.safetensors"
        path.write_bytes(path.read_bytes() + b"tamper")
        self.assert_load_fails_unchanged(directory)

    def test_missing_extra_or_incorrectly_shaped_weight_tensors_are_rejected(self):
        directory = self.save()
        state = load_tensors((directory / "projection.safetensors").read_bytes())
        cases = [
            {"projection.weight": state["projection.weight"]},
            {**state, "encoder.weight": torch.ones(2)},
            {**state, "projection.weight": torch.ones(256, 8)},
            {**state, "projection.bias": torch.ones(1, 256)},
        ]
        for modified in cases:
            with self.subTest(keys=list(modified), shapes=[tuple(value.shape) for value in modified.values()]):
                self.rewrite_weights(directory, modified)
                self.assert_load_fails_unchanged(directory)

    def test_non_float32_weight_tensors_are_rejected(self):
        directory = self.save()
        state = load_tensors((directory / "projection.safetensors").read_bytes())
        for dtype in (torch.float16, torch.bfloat16, torch.float64, torch.int64):
            with self.subTest(dtype=dtype):
                self.rewrite_weights(directory, {key: value.to(dtype) for key, value in state.items()})
                self.assert_load_fails_unchanged(directory)

    def test_nonfinite_checkpoint_tensors_are_rejected_even_with_a_matching_hash(self):
        directory = self.save()
        state = load_tensors((directory / "projection.safetensors").read_bytes())
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                modified = {key: tensor.clone() for key, tensor in state.items()}
                modified["projection.bias"][0] = value
                self.rewrite_weights(directory, modified)
                self.assert_load_fails_unchanged(directory)

    def test_save_rejects_nonfinite_or_non_float32_head_weights(self):
        with torch.no_grad():
            self.model.projection.bias[0] = float("nan")
        with self.assertRaises(checkpoint.CheckpointIntegrityError):
            self.save()
        self.assertFalse((self.root / "checkpoint").exists())
        self.model.projection.double()
        with self.assertRaises(checkpoint.CheckpointIntegrityError):
            self.save()

    def test_invalid_manifest_schema_identity_dimensions_or_metadata_are_rejected(self):
        directory = self.save()
        original = self.manifest(directory)
        cases = [
            ("schema_version", True), ("schema_version", 2), ("kind", "other"),
            ("created_at", ""), ("metadata", []), ("metadata", {"bad": float("nan")}),
            ("model", {**original["model"], "model_id": "other"}),
            ("model", {**original["model"], "revision": "main"}),
            ("model", {**original["model"], "input_dim": 100}),
            ("model", {**original["model"], "output_dim": 128}),
            ("model", {**original["model"], "parameter_dtype": "float16"}),
        ]
        for key, value in cases:
            with self.subTest(key=key, value=value):
                self.write_manifest(directory, {**original, key: value})
                self.assert_load_fails_unchanged(directory)

    def test_manifest_file_references_cannot_escape_the_checkpoint_directory(self):
        directory = self.save()
        original = self.manifest(directory)
        for files in ({"../escape.safetensors": "a" * 64}, {"/tmp/escape": "b" * 64},
                      {"projection.safetensors": "invalid"},
                      {**original["files"], "extra.safetensors": "c" * 64}):
            with self.subTest(files=files):
                self.write_manifest(directory, {**original, "files": files})
                self.assert_load_fails_unchanged(directory)

    def test_duplicate_json_keys_and_unknown_manifest_fields_are_rejected(self):
        directory = self.save()
        path = directory / "manifest.json"
        original = path.read_text()
        path.write_text(original.replace('"schema_version": 1', '"schema_version": 1, "schema_version": 1'))
        self.assert_load_fails_unchanged(directory)
        path.write_text(original)
        manifest = self.manifest(directory)
        self.write_manifest(directory, {**manifest, "unknown": True})
        self.assert_load_fails_unchanged(directory)

    def test_linked_checkpoint_files_and_directory_are_rejected(self):
        directory = self.save()
        link = self.root / "linked"
        link.symlink_to(directory, target_is_directory=True)
        self.assert_load_fails_unchanged(link)
        path = directory / "projection.safetensors"
        outside = self.root / "weights.safetensors"
        path.rename(outside)
        path.symlink_to(outside)
        self.assert_load_fails_unchanged(directory)

    def test_missing_checkpoint_files_and_corrupt_safetensors_are_rejected(self):
        directory = self.save()
        path = directory / "projection.safetensors"
        path.unlink()
        self.assert_load_fails_unchanged(directory)
        data = b"not a safetensors file"
        path.write_bytes(data)
        manifest = self.manifest(directory)
        manifest["files"][path.name] = hashlib.sha256(data).hexdigest()
        self.write_manifest(directory, manifest)
        self.assert_load_fails_unchanged(directory)

    def test_parent_traversal_and_existing_dangling_output_links_are_rejected(self):
        for path in (self.root / "sub" / ".." / "checkpoint", self.root / "link"):
            with self.subTest(path=path):
                if path.name == "link":
                    path.symlink_to(self.root / "absent", target_is_directory=True)
                with self.assertRaises(checkpoint.CheckpointIntegrityError):
                    checkpoint.save_projection_checkpoint(path, self.model, metadata={})

    def test_model_with_wrong_head_dimensions_is_rejected_before_loading(self):
        directory = self.save()
        target = self.wrapper()
        target.projection = nn.Linear(1024, 128)
        self.assert_load_fails_unchanged(directory, target)


if __name__ == "__main__":
    unittest.main()
