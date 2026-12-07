"""Offline software checks for repository-scoped, clone-aware InfoNCE.

All candidates and encoder weights here are invented local fixtures. These
checks establish masking, numerical and gradient contracts, not retrieval
quality, and neither read the running dataset nor load a checkpoint.
"""

from __future__ import annotations

from dataclasses import replace
import math
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from synthetic_retrieval_v1.training.dataset import TargetIdentity
from synthetic_retrieval_v1.training.loss import DEFAULT_TEMPERATURE, RepositoryInfoNCELoss
from synthetic_retrieval_v1.training.model import ProjectionQueryEncoder


def target(index: int, *, repository="fastapi/fastapi", groups=()) -> TargetIdentity:
    """Construct a distinct, fully specified synthetic candidate identity."""
    function_id = f"example.module.function_{index}"
    return TargetIdentity(
        inventory_entry_id=f"fn_{index:024x}",
        repository=repository,
        snapshot_task_id="fastapi_15661",
        base_commit="e" * 40,
        function_id=function_id,
        embedding_path="data/embeddings/example.npz",
        embedding_key=function_id,
        vector_sha256=f"{index + 1:064x}",
        code_review_group_ids=tuple(groups),
    )


def basis(count: int) -> torch.Tensor:
    return torch.eye(256, dtype=torch.float32)[:count].clone()


class LocalEncoder(nn.Module):
    """Small injected encoder that satisfies the existing projection API."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=1024, model_type="qwen3")
        self.embedding = nn.Embedding(16, 1024)

    def forward(self, input_ids, attention_mask, **kwargs):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


class TrainingLossTests(unittest.TestCase):
    def setUp(self):
        context = torch.random.fork_rng(devices=[])
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        torch.manual_seed(911)

    def criterion(self, *, temperature=0.5):
        return RepositoryInfoNCELoss(
            basis(3), tuple(target(index) for index in range(3)), temperature=temperature,
        )

    def test_default_temperature_is_explicit(self):
        self.assertEqual(DEFAULT_TEMPERATURE, 0.07)

    def test_two_orthogonal_candidates_match_closed_form_loss(self):
        temperature = 0.5
        criterion = RepositoryInfoNCELoss(
            basis(2), (target(0), target(1)), temperature=temperature,
        )
        actual = criterion(basis(1), torch.tensor([0]))
        expected = math.log1p(math.exp(-1.0 / temperature))
        self.assertEqual(actual.shape, torch.Size([]))
        self.assertEqual(actual.dtype, torch.float32)
        self.assertAlmostEqual(actual.item(), expected, places=6)
        torch.testing.assert_close(
            criterion.logits(basis(1), torch.tensor([0])),
            torch.tensor([[1.0 / temperature, 0.0]]),
        )

    def test_ranking_the_positive_higher_reduces_loss(self):
        criterion = self.criterion()
        correct = criterion(basis(1), torch.tensor([0]))
        wrong = criterion(basis(3)[1:2], torch.tensor([0]))
        self.assertLess(correct.item(), wrong.item())

    def test_batch_loss_is_mean_cross_entropy_and_repeated_targets_are_allowed(self):
        criterion = self.criterion()
        queries = torch.stack((basis(3)[0], basis(3)[1], basis(3)[2]))
        indices = torch.tensor([0, 0, 2])
        expected = F.cross_entropy(queries @ basis(3).T / 0.5, indices)
        actual = criterion(queries, indices)
        torch.testing.assert_close(actual, expected)
        separate = torch.stack([
            criterion(queries[row:row + 1], indices[row:row + 1]) for row in range(3)
        ]).mean()
        torch.testing.assert_close(actual, separate)

    def test_only_same_repository_nonclone_candidates_are_eligible(self):
        targets = (
            target(0, groups=("exact_source_a",)),
            target(1),
            target(2, groups=("exact_source_a",)),
            target(3, repository="encode/httpx"),
        )
        criterion = RepositoryInfoNCELoss(basis(4), targets, temperature=0.5)
        self.assertEqual(criterion.candidate_mask.dtype, torch.bool)
        self.assertEqual(tuple(criterion.candidate_mask.shape), (4, 4))
        self.assertEqual(criterion.candidate_mask[0].tolist(), [True, True, False, False])
        self.assertTrue(bool(criterion.candidate_mask.diagonal().all()))
        # The excluded candidates can be much more similar than the positive.
        query = (basis(4)[2] + basis(4)[3] + basis(4)[0] * 0.01)[None]
        scores = criterion.logits(query, torch.tensor([0]))
        self.assertTrue(bool(torch.isfinite(scores[:, :2]).all()))
        self.assertTrue(bool(torch.isneginf(scores[:, 2:]).all()))
        normalized = F.normalize(query, dim=-1)
        expected = F.cross_entropy(normalized[:, :2] / 0.5, torch.tensor([0]))
        torch.testing.assert_close(criterion(query, torch.tensor([0])), expected)

    def test_clone_exclusion_uses_direct_overlap_not_transitive_components(self):
        targets = (
            target(0, groups=("a",)),
            target(1, groups=("a", "b")),
            target(2, groups=("b",)),
            target(3),
        )
        criterion = RepositoryInfoNCELoss(basis(4), targets)
        self.assertEqual(criterion.candidate_mask[0].tolist(), [True, False, True, True])
        self.assertEqual(criterion.candidate_mask[1].tolist(), [False, True, False, True])
        self.assertEqual(criterion.candidate_mask[2].tolist(), [True, False, True, True])

    def test_candidate_order_changes_indices_but_not_loss(self):
        vectors = basis(4)
        targets = tuple(target(index) for index in range(4))
        queries = torch.randn(3, 256)
        indices = torch.tensor([0, 3, 1])
        permutation = torch.tensor([3, 1, 0, 2])
        inverse = torch.argsort(permutation)
        original = RepositoryInfoNCELoss(vectors, targets)
        reordered = RepositoryInfoNCELoss(
            vectors[permutation], tuple(targets[index] for index in permutation.tolist()),
        )
        torch.testing.assert_close(
            original(queries, indices), reordered(queries, inverse[indices]),
        )

    def test_arbitrary_nonzero_vector_scales_do_not_change_cosine_scores(self):
        vectors = basis(3)
        queries = torch.randn(2, 256)
        indices = torch.tensor([0, 1])
        targets = tuple(target(index) for index in range(3))
        ordinary = RepositoryInfoNCELoss(vectors, targets, temperature=0.5)
        scaled = RepositoryInfoNCELoss(
            vectors * torch.tensor([7.0, 0.25, 12.0])[:, None], targets, temperature=0.5,
        )
        torch.testing.assert_close(
            ordinary.logits(queries, indices),
            scaled.logits(queries * torch.tensor([0.25, 11.0])[:, None], indices),
        )
        torch.testing.assert_close(scaled.candidate_vectors.norm(dim=-1), torch.ones(3))

    def test_large_and_tiny_candidate_vectors_normalize_without_float32_norm_overflow(self):
        targets = (target(0), target(1))
        for scale in (1e30, 1e-30):
            with self.subTest(scale=scale):
                criterion = RepositoryInfoNCELoss(basis(2) * scale, targets, temperature=0.5)
                actual = criterion(basis(1) * 1e30, torch.tensor([0]))
                self.assertTrue(bool(torch.isfinite(actual)))
                self.assertAlmostEqual(actual.item(), math.log1p(math.exp(-2)), places=6)
                torch.testing.assert_close(criterion.candidate_vectors, basis(2))

    def test_query_norm_below_projection_stability_threshold_is_rejected(self):
        with self.assertRaises(ValueError):
            self.criterion()(basis(1) * 1e-30, torch.tensor([0]))

    def test_explicit_half_casting_of_fixed_bank_is_rejected(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                criterion = self.criterion().to(dtype=dtype)
                with self.assertRaises(ValueError):
                    criterion(basis(1), torch.tensor([0]))

    def test_bank_is_a_detached_float32_buffer_and_original_mutation_has_no_effect(self):
        vectors = basis(3).requires_grad_()
        original = vectors.detach().clone()
        criterion = RepositoryInfoNCELoss(vectors, tuple(target(index) for index in range(3)))
        self.assertEqual(list(criterion.parameters()), [])
        buffers = dict(criterion.named_buffers())
        self.assertIn("candidate_vectors", buffers)
        self.assertIn("candidate_mask", buffers)
        self.assertEqual(criterion.candidate_vectors.dtype, torch.float32)
        self.assertFalse(criterion.candidate_vectors.requires_grad)
        with torch.no_grad():
            vectors.fill_(99)
        torch.testing.assert_close(criterion.candidate_vectors, original, rtol=0, atol=0)
        queries = torch.randn(2, 256, requires_grad=True)
        criterion(queries, torch.tensor([0, 1])).backward()
        self.assertIsNone(vectors.grad)
        self.assertIsNotNone(queries.grad)
        self.assertTrue(bool(torch.isfinite(queries.grad).all()))
        self.assertGreater(queries.grad.abs().sum().item(), 0)

    def test_masked_candidates_make_no_contribution_to_query_gradient(self):
        criterion = RepositoryInfoNCELoss(
            basis(4),
            (target(0, groups=("a",)), target(1), target(2, groups=("a",)),
             target(3, repository="encode/httpx")),
            temperature=0.5,
        )
        query = basis(1).requires_grad_()
        criterion(query, torch.tensor([0])).backward()
        self.assertNotEqual(query.grad[0, 1].item(), 0)
        torch.testing.assert_close(query.grad[0, 2:], torch.zeros(254), rtol=0, atol=0)

    def test_cpu_bfloat16_autocast_retains_float32_scores_loss_and_gradient(self):
        criterion = self.criterion()
        query = torch.randn(2, 256, requires_grad=True)
        indices = torch.tensor([0, 1])
        expected = criterion(query, indices)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            scores = criterion.logits(query, indices)
            actual = criterion(query, indices)
        self.assertEqual(scores.dtype, torch.float32)
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.backward()
        self.assertEqual(query.grad.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(query.grad).all()))

    def test_projection_receives_loss_gradient_while_injected_backbone_remains_frozen(self):
        encoder = ProjectionQueryEncoder(LocalEncoder())
        encoder.train()
        criterion = self.criterion()
        before = {name: value.clone() for name, value in encoder.encoder.state_dict().items()}
        inputs = torch.tensor([[1, 2, 0], [0, 3, 4]])
        mask = torch.tensor([[1, 1, 0], [0, 1, 1]])
        loss = criterion(encoder(inputs, mask), torch.tensor([0, 1]))
        loss.backward()
        self.assertTrue(all(parameter.grad is None for parameter in encoder.encoder.parameters()))
        self.assertFalse(encoder.encoder.training)
        self.assertIsNotNone(encoder.projection.weight.grad)
        self.assertGreater(encoder.projection.weight.grad.abs().sum().item(), 0)
        self.assertTrue(bool(torch.isfinite(encoder.projection.weight.grad).all()))
        for name, value in encoder.encoder.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)

    def test_int32_target_indices_are_supported(self):
        criterion = self.criterion()
        queries = torch.randn(2, 256)
        torch.testing.assert_close(
            criterion(queries, torch.tensor([0, 1], dtype=torch.int32)),
            criterion(queries, torch.tensor([0, 1], dtype=torch.int64)),
        )

    def test_a_queried_target_without_an_eligible_negative_is_rejected(self):
        criterion = RepositoryInfoNCELoss(
            basis(3),
            (target(0, groups=("a",)), target(1, groups=("a",)),
             target(2, repository="encode/httpx")),
        )
        with self.assertRaises(ValueError):
            criterion(basis(1), torch.tensor([0]))
        with self.assertRaises(ValueError):
            criterion.logits(basis(1), torch.tensor([0]))

    def test_an_unqueried_target_without_negatives_does_not_disable_valid_queries(self):
        criterion = RepositoryInfoNCELoss(
            basis(3), (target(0), target(1), target(2, repository="encode/httpx")),
        )
        self.assertTrue(bool(torch.isfinite(criterion(basis(1), torch.tensor([0])))))
        with self.assertRaises(ValueError):
            criterion(basis(1), torch.tensor([2]))

    def test_invalid_temperature_is_rejected(self):
        for temperature in (0, -1, 1e-100, 1e100, float("nan"), float("inf"), True, "0.07", None):
            with self.subTest(temperature=temperature):
                with self.assertRaises((ValueError, TypeError)):
                    self.criterion(temperature=temperature)

    def test_bad_candidate_bank_shapes_dtypes_or_values_are_rejected(self):
        invalid_banks = (
            torch.ones(256), torch.ones(2, 255), torch.ones(2, 256, 1),
            torch.empty(0, 256), torch.ones(2, 256, dtype=torch.int64),
            torch.ones(2, 256, dtype=torch.complex64), torch.zeros(2, 256),
        )
        for vectors in invalid_banks:
            with self.subTest(shape=tuple(vectors.shape), dtype=vectors.dtype):
                with self.assertRaises((ValueError, TypeError)):
                    RepositoryInfoNCELoss(vectors, (target(0), target(1)))
        for value in (float("nan"), float("inf"), -float("inf")):
            vectors = basis(2)
            vectors[0, 5] = value
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    RepositoryInfoNCELoss(vectors, (target(0), target(1)))

    def test_one_zero_candidate_is_rejected_even_if_other_candidates_are_valid(self):
        vectors = basis(3)
        vectors[1].zero_()
        with self.assertRaises(ValueError):
            RepositoryInfoNCELoss(vectors, tuple(target(index) for index in range(3)))

    def test_target_metadata_must_match_bank_length_and_be_unique(self):
        for targets in ((), (target(0),), (target(0), target(1), target(2)),
                        (target(0), target(0))):
            with self.subTest(targets=targets):
                with self.assertRaises((ValueError, TypeError)):
                    RepositoryInfoNCELoss(basis(2), targets)
        # Reusing an inventory ID or relabelling the same function as a new ID
        # must not add a second column that competes with its own positive.
        for duplicate in (
            replace(target(1), inventory_entry_id=target(0).inventory_entry_id),
            replace(target(0), inventory_entry_id=target(1).inventory_entry_id),
        ):
            with self.subTest(duplicate=duplicate):
                with self.assertRaises(ValueError):
                    RepositoryInfoNCELoss(basis(2), (target(0), duplicate))

    def test_invalid_query_shapes_dtypes_or_values_are_rejected(self):
        criterion = self.criterion()
        invalid = (
            torch.ones(256), torch.ones(1, 255), torch.ones(1, 256, 1),
            torch.empty(0, 256), torch.ones(1, 256, dtype=torch.int64),
            torch.ones(1, 256, dtype=torch.complex64), torch.zeros(1, 256),
        )
        for queries in invalid:
            indices = torch.empty(0, dtype=torch.int64) if queries.shape[0] == 0 else torch.tensor([0])
            with self.subTest(shape=tuple(queries.shape), dtype=queries.dtype):
                with self.assertRaises((ValueError, TypeError)):
                    criterion(queries, indices)
        for value in (float("nan"), float("inf"), -float("inf")):
            query = basis(1)
            query[0, 7] = value
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    criterion(query, torch.tensor([0]))

    def test_one_zero_query_is_rejected_even_if_other_queries_are_valid(self):
        queries = basis(2)
        queries[1].zero_()
        with self.assertRaises(ValueError):
            self.criterion()(queries, torch.tensor([0, 1]))

    def test_invalid_target_indices_are_rejected(self):
        criterion = self.criterion()
        for indices in (
            torch.tensor(0), torch.tensor([[0]]), torch.tensor([], dtype=torch.int64),
            torch.tensor([0, 1]), torch.tensor([-1]), torch.tensor([3]),
            torch.tensor([0.0]), torch.tensor([True]), torch.tensor([0], dtype=torch.int16),
        ):
            with self.subTest(indices=indices):
                with self.assertRaises((ValueError, TypeError)):
                    criterion(basis(1), indices)


if __name__ == "__main__":
    unittest.main()
