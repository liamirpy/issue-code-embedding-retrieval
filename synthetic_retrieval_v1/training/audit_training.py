"""Audit fixed epoch-4 synthetic retrieval; no optimizer, tuning or data changes.

Original unmasked float64 cosine ranks remain the primary view. Label-dependent
training-mask and existing-group clone-aware ranks are separate diagnostics.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
from statistics import median
import time

import numpy as np
from safetensors.torch import load as load_tensors
import torch
from torch.nn import functional as F

from .checkpoint import load_projection_checkpoint
from .dataset import sha256
from .diagnose_training import preflight
from .evaluate import _identity, _write
from .loss import RepositoryInfoNCELoss
from .model import ProjectionQueryEncoder, last_token_pool
from .tokenization import QueryBatchTokenizer

VIEWS = ('unmasked_exact', 'objective_unmasked_exact', 'objective_masked_exact', 'clone_aware')


def training_criterion(dataset, temperature):
    """Use the actual training objective, then independently verify its masks."""
    criterion = RepositoryInfoNCELoss(torch.tensor(dataset.candidate_vectors.copy()),
                                    dataset.targets, temperature=temperature)
    masks = criterion.candidate_mask.cpu().numpy()
    groups = [set(t.code_review_group_ids) for t in dataset.targets]
    expected = np.array([[i == j or (a.repository == b.repository and not groups[i].intersection(groups[j]))
                          for j, b in enumerate(dataset.targets)] for i, a in enumerate(dataset.targets)])
    if not np.array_equal(masks, expected) or not np.diag(masks).all():
        raise ValueError('Training masks do not retain positives or match direct clone/repository rules')
    entries = {target.inventory_entry_id: i for i, target in enumerate(dataset.targets)}
    if len(entries) != len(dataset.targets):
        raise ValueError('Duplicate inventory target identity')
    for sample in dataset.samples:
        if entries.get(sample.inventory_entry_id) != sample.target_index:
            raise ValueError('Query-to-inventory target index mismatch')
        if masks[sample.target_index].sum() < 2:
            raise ValueError('A queried target has no eligible training negative')
    norms = np.linalg.norm(dataset.candidate_vectors.astype(np.float64), axis=1)
    if not np.allclose(norms, 1, atol=1e-6, rtol=0):
        raise ValueError('Dataset candidate vectors are not normalized')
    return criterion, {'query_to_inventory_alignment': 'passed',
        'frozen_loader_checks': 'payload hashes, source IDs, NPZ keys, raw vector hashes and query associations verified',
        'positive_retention_all_candidates': bool(np.diag(masks).all()),
        'all_repository_and_direct_clone_masks_match': True,
        'all_queried_targets_have_negatives': True,
        'normalized_candidate_norm_max_error': float(np.max(np.abs(norms - 1))),
        'clone_policy': 'same repository and direct shared code_review_group_id; no transitive closure; proxy, not proven semantic equivalence'}


def prepare(checkpoint, train_bundle, output):
    settings, dataset = preflight(checkpoint, train_bundle, output)
    manifest = json.loads((Path(checkpoint) / 'manifest.json').read_text())
    temperature = manifest['metadata']['config']['temperature']
    criterion, checks = training_criterion(dataset, temperature)
    settings['temperature'] = criterion.temperature
    checks['checkpoint_integrity_and_selected_epoch'] = 'passed using the real CPU checkpoint loader'
    return settings, dataset, criterion, checks


def verify_projection(checkpoint, model):
    state = load_tensors((Path(checkpoint) / 'projection.safetensors').read_bytes())
    for name, tensor in model.projection.state_dict().items():
        if not torch.equal(tensor.detach().cpu(), state['projection.' + name]):
            raise ValueError('Projection restoration is not exact')


class PoolingAudit:
    """Check the live wrapper output against independent last-position gathering."""
    def __init__(self, model):
        self.model = model
        self.expected = None
        self.rows = 0
        self.pool_max_error = 0.0
        self.output_max_error = 0.0
        self.handle = model.encoder.register_forward_hook(self.capture, with_kwargs=True)

    def capture(self, module, args, kwargs, output):
        mask, hidden = kwargs['attention_mask'], output.last_hidden_state
        positions = [torch.nonzero(row, as_tuple=False)[-1, 0] for row in mask]
        indices = torch.stack(positions)
        manual = hidden[torch.arange(len(mask), device=hidden.device), indices]
        actual = last_token_pool(hidden, mask)
        error = float((actual.float() - manual.float()).abs().max())
        self.pool_max_error = max(self.pool_max_error, error)
        if error != 0:
            raise ValueError('Last-attended-token pooling differs from independent gather')
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            pooled = manual.to(device=self.model.projection.weight.device, dtype=torch.float32)
            self.expected = F.normalize(self.model.projection(pooled).float(), dim=-1)

    def check(self, encoded):
        if self.expected is None or self.expected.shape != encoded.shape:
            raise ValueError('Backbone pooling audit did not capture this batch')
        error = float((encoded.float() - self.expected).abs().max())
        self.output_max_error = max(self.output_max_error, error)
        if error > 1e-6:
            raise ValueError('Wrapper output differs from last-token projection reference')
        self.rows += len(encoded)
        self.expected = None

    def close(self):
        self.handle.remove()

    def summary(self):
        return {'verified_live_queries': self.rows, 'last_token_pool_max_abs_error': self.pool_max_error,
                'normalized_projection_max_abs_error': self.output_max_error}


def _order(indices, scores, targets):
    ids = [targets[i].function_id for i in indices]
    entries = [targets[i].inventory_entry_id for i in indices]
    return indices[np.lexsort((entries, ids, -scores))]


def _top(indices, scores, targets):
    return [{'inventory_entry_id': targets[i].inventory_entry_id,
             'function_id': targets[i].function_id, 'score': float(scores[i])} for i in indices[:5]]


def _metrics(rows, view):
    ranks = [r[view]['rank'] for r in rows]
    counts = [r[view]['candidate_count'] for r in rows]
    return {'query_count': len(rows), 'distinct_target_count': len({r['inventory_entry_id'] for r in rows}),
            'candidate_bank_sizes_by_repository': {r['repository']: r['repository_candidate_count'] for r in rows},
            'effective_candidate_counts': {'min': min(counts), 'median': median(counts), 'max': max(counts)},
            'hit_at_k': {str(k): sum(rank <= k for rank in ranks) / len(rows) for k in (1, 5, 10)},
            'mrr': sum(1 / rank for rank in ranks) / len(rows), 'median_target_rank': median(ranks),
            'mean_target_rank': sum(ranks) / len(rows),
            'fixed_checkpoint_infonce_mean': sum(r['infonce_loss'] for r in rows) / len(rows)}


def group_summary(rows):
    def summarize(group):
        return {view: _metrics(group, view) for view in VIEWS}
    return {'overall': summarize(rows),
            'by_repository': {key: summarize([r for r in rows if r['repository'] == key])
                              for key in sorted({r['repository'] for r in rows})},
            'by_query_type': {key: summarize([r for r in rows if r['query_type'] == key])
                              for key in sorted({r['query_type'] for r in rows})},
            'by_repository_and_query_type': {
                repo: {kind: summarize([r for r in rows if r['repository'] == repo and r['query_type'] == kind])
                       for kind in sorted({r['query_type'] for r in rows if r['repository'] == repo})}
                for repo in sorted({r['repository'] for r in rows})}}


def score_audit(model, batcher, dataset, criterion, *, batch_size=8, verify_live_pooling=True):
    if type(batch_size) is not int or batch_size < 1 or not dataset.samples:
        raise ValueError('A positive batch size and nonempty dataset are required')
    device = next(model.parameters()).device
    criterion = criterion.to(device=device)
    bank = dataset.candidate_vectors.astype(np.float64)
    bank /= np.linalg.norm(bank, axis=1, keepdims=True)
    targets = dataset.targets
    repos = {repo: np.array([i for i, t in enumerate(targets) if t.repository == repo])
             for repo in sorted({t.repository for t in targets})}
    groups = [set(t.code_review_group_ids) for t in targets]
    rows, loss_total = [], 0.0
    initial_versions = [(p, p._version, p.data_ptr()) for p in model.parameters()]
    initial_head = {k: v.detach().cpu().clone() for k, v in model.projection.state_dict().items()}
    previous = model.training
    model.eval()
    pooling = PoolingAudit(model) if verify_live_pooling else None
    max_query_norm_error = max_similarity_error = max_loss_error = 0.0
    timings = {'tokenization_wall_seconds': 0.0, 'query_encode_wall_seconds': 0.0,
               'score_and_verification_wall_seconds': 0.0}
    try:
        with torch.inference_mode():
            for start in range(0, len(dataset.samples), batch_size):
                samples = dataset.samples[start:start + batch_size]
                began = time.perf_counter()
                batch = batcher.encode_queries([s.query for s in samples])
                timings['tokenization_wall_seconds'] += time.perf_counter() - began
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                began = time.perf_counter()
                encoded = model(input_ids=batch['input_ids'].to(device), attention_mask=batch['attention_mask'].to(device))
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                timings['query_encode_wall_seconds'] += time.perf_counter() - began
                if encoded.shape != (len(samples), 256) or not bool(torch.isfinite(encoded).all()):
                    raise ValueError('Invalid query output shape or values')
                if pooling:
                    pooling.check(encoded)
                norm_error = float((torch.linalg.vector_norm(encoded.float(), dim=1) - 1).abs().max())
                max_query_norm_error = max(max_query_norm_error, norm_error)
                if norm_error > 1e-5:
                    raise ValueError('Model query vectors are not normalized')
                began = time.perf_counter()
                indices = torch.tensor([s.target_index for s in samples], dtype=torch.int64, device=device)
                logits = criterion.logits(encoded, indices)
                losses = F.cross_entropy(logits, indices, reduction='none')
                actual_loss = criterion(encoded, indices)
                torch.testing.assert_close(losses.mean(), actual_loss, atol=1e-6, rtol=1e-6)
                queries = encoded.double()
                queries = (queries / torch.linalg.vector_norm(queries, dim=1, keepdim=True)).float()
                objective_scores = queries @ criterion.candidate_vectors.T
                full_logits = objective_scores / criterion.temperature
                expected = full_logits.masked_fill(~criterion.candidate_mask[indices], -torch.inf)
                torch.testing.assert_close(logits, expected, atol=1e-6, rtol=1e-6)
                # A stable independent float64 log-sum-exp checks each scalar loss.
                reference_loss = torch.logsumexp(logits.double(), dim=1) - logits.double().gather(1, indices[:, None]).squeeze(1)
                loss_error = float((reference_loss - losses.double()).abs().max())
                max_loss_error = max(max_loss_error, loss_error)
                if loss_error > 1e-5:
                    raise ValueError('InfoNCE differs from independent log-sum-exp reference')
                loss_total += float(actual_loss) * len(samples)
                query_np = encoded.detach().float().cpu().numpy().astype(np.float64)
                query_np /= np.linalg.norm(query_np, axis=1, keepdims=True)
                objective_np = objective_scores.cpu().numpy().astype(np.float64)
                full_logits_np = full_logits.cpu().numpy()
                logits_np = logits.cpu().numpy()
                allowed_np = criterion.candidate_mask[indices].cpu().numpy()
                losses_np = losses.cpu().numpy()
                for offset, (sample, query) in enumerate(zip(samples, query_np)):
                    positive = sample.target_index
                    target = targets[positive]
                    candidates = repos[target.repository]
                    raw_scores = bank @ query
                    error = float(np.max(np.abs(raw_scores[candidates] - objective_np[offset, candidates])))
                    max_similarity_error = max(max_similarity_error, error)
                    if error > 1e-5 or np.max(np.abs(raw_scores)) > 1 + 1e-6:
                        raise ValueError('Cosine calculation differs from independent normalized reference')
                    raw_order = _order(candidates, raw_scores[candidates], targets)
                    obj_order = _order(candidates, full_logits_np[offset, candidates], targets)
                    allowed = candidates[allowed_np[offset, candidates]]
                    masked_order = _order(allowed, logits_np[offset, allowed], targets)
                    clones = {int(j) for j in candidates if j != positive and groups[positive].intersection(groups[j])}
                    acceptable = clones | {positive}
                    exact_rank = int(np.flatnonzero(raw_order == positive)[0]) + 1
                    clone_rank = next(i + 1 for i, j in enumerate(raw_order) if j in acceptable)
                    higher_clones = [int(j) for j in raw_order[:exact_rank - 1] if j in clones]
                    row = {'sample_id': sample.sample_id, 'query': sample.query, 'query_type': sample.query_type,
                           'repository': target.repository, 'snapshot_task_id': target.snapshot_task_id,
                           'base_commit': target.base_commit, 'inventory_entry_id': target.inventory_entry_id,
                           'target_function_id': target.function_id, 'target_vector_sha256': target.vector_sha256,
                           'target_embedding_key': target.embedding_key,
                           'repository_candidate_count': len(candidates), 'clone_candidate_count': len(clones),
                           'prediction': {'inventory_entry_id': targets[raw_order[0]].inventory_entry_id,
                                          'function_id': targets[raw_order[0]].function_id,
                                          'cosine_score': float(raw_scores[raw_order[0]])},
                           'higher_ranked_clone_competitor_exists': bool(higher_clones),
                           'strictly_higher_scored_clone_exists': any(raw_scores[j] > raw_scores[positive] for j in higher_clones),
                           'higher_ranked_clone_ids': [targets[j].inventory_entry_id for j in higher_clones],
                           'infonce_loss': float(losses_np[offset]),
                           'top1_minus_target_cosine': float(raw_scores[raw_order[0]] - raw_scores[positive]),
                           'top_score_tied_with_target_at_1e_minus_8': bool(abs(raw_scores[raw_order[0]] - raw_scores[positive]) <= 1e-8),
                           'truncation': {key: int(batch[key][offset]) for key in
                                          ('original_lengths', 'retained_lengths', 'dropped_tokens')}}
                    for view, order, scores in (
                        ('unmasked_exact', raw_order, raw_scores),
                        ('objective_unmasked_exact', obj_order, objective_np[offset]),
                        ('objective_masked_exact', masked_order, objective_np[offset])):
                        row[view] = {'rank': int(np.flatnonzero(order == positive)[0]) + 1,
                                     'candidate_count': len(order), 'target_score': float(scores[positive]),
                                     'top_five': _top(order, scores, targets)}
                    for view, order in (('objective_unmasked_exact', obj_order), ('objective_masked_exact', masked_order)):
                        row[view]['target_logit'] = float(full_logits_np[offset, positive])
                        for item, index in zip(row[view]['top_five'], order[:5]):
                            item['logit'] = float(full_logits_np[offset, index])
                    row['clone_aware'] = {'rank': clone_rank, 'candidate_count': len(candidates),
                        'acceptable_positive_count': len(acceptable), 'assigned_target_score': float(raw_scores[positive]),
                        'first_matching_inventory_entry_id': targets[raw_order[clone_rank - 1]].inventory_entry_id,
                        'top_five': row['unmasked_exact']['top_five']}
                    rows.append(row)
                timings['score_and_verification_wall_seconds'] += time.perf_counter() - began
    finally:
        if pooling:
            pooling.close()
        model.train(previous)
    if any(p._version != version or p.data_ptr() != pointer for p, version, pointer in initial_versions):
        raise ValueError('Model parameter version or storage changed during audit')
    if any(not torch.equal(value.detach().cpu(), initial_head[key]) for key, value in model.projection.state_dict().items()):
        raise ValueError('Projection weights changed during audit')
    checks = {'model_parameter_versions_and_storage_unchanged': True, 'projection_weights_unchanged': True,
              'query_norm_max_error': max_query_norm_error,
              'float32_vs_float64_cosine_max_abs_error': max_similarity_error,
              'infonce_vs_float64_logsumexp_max_abs_error': max_loss_error,
              'actual_training_objective_used': 'RepositoryInfoNCELoss.logits and forward',
              'pooling': pooling.summary() if pooling else {'status': 'disabled_for_toy_test_only'}}
    return {'metrics': group_summary(rows), 'fixed_checkpoint_infonce_loss': loss_total / len(rows),
            'verification': checks, 'timings': timings, 'per_query': rows}


def bank_geometry(dataset):
    """Exact normalized-vector collisions can obstruct exact-ID retrieval."""
    buckets = {}
    for index, (target, vector) in enumerate(zip(dataset.targets, dataset.candidate_vectors)):
        buckets.setdefault((target.repository, vector.tobytes()), []).append(index)
    collisions = [group for group in buckets.values() if len(group) > 1]
    affected, nonclone_affected = set(), set()
    for group in collisions:
        affected.update(group)
        for index in group:
            if any(index != other and not set(dataset.targets[index].code_review_group_ids).intersection(
                    dataset.targets[other].code_review_group_ids) for other in group):
                nonclone_affected.add(index)
    return {'exact_normalized_vector_collision_groups': len(collisions),
            'candidates_in_collision_groups': len(affected),
            'candidates_with_identical_vector_nonclone_competitor': len(nonclone_affected),
            'queries_with_identical_vector_nonclone_competitor': sum(s.target_index in nonclone_affected for s in dataset.samples),
            'scope': 'exact byte-identical normalized float32 vectors within repository; not approximate semantic similarity',
            'collision_groups': [[dataset.targets[i].inventory_entry_id for i in group] for group in collisions]}


def previous_diagnostic(path, settings, dataset):
    path = Path(path)
    blobs = {name: (path / name).read_bytes() for name in ('run.json', 'summary.json', 'per_query.jsonl')}
    run, summary = (json.loads(blobs[name]) for name in ('run.json', 'summary.json'))
    if summary.get('status') != 'complete' or summary.get('selected_epoch') != 4:
        raise ValueError('Previous diagnostic is not a completed epoch-4 run')
    for name in ('checkpoint_files_sha256', 'training_bundle_manifest_sha256', 'revision',
                 'instruction', 'max_length', 'batch_size', 'encoder_dtype'):
        if run['settings'].get(name) != settings.get(name):
            raise ValueError('Previous diagnostic input/settings mismatch: ' + name)
    old_rows = [json.loads(line) for line in blobs['per_query.jsonl'].splitlines()]
    old = {row['sample_id']: row for row in old_rows}
    if len(old) != len(dataset.samples) or len(old) != len(old_rows):
        raise ValueError('Previous diagnostic sample count or uniqueness mismatch')
    for sample in dataset.samples:
        row = old.get(sample.sample_id)
        target = dataset.targets[sample.target_index]
        if (not row or row['inventory_entry_id'] != target.inventory_entry_id
                or row['repository'] != target.repository or row['query_type'] != sample.query_type
                or row['target_function_id'] != target.function_id):
            raise ValueError('Previous query-to-target association differs')
    if summary['overall']['query_count'] != len(old_rows):
        raise ValueError('Previous summary query count differs from predictions')
    for row in old_rows:
        if type(row['target_rank']) is not int or not 1 <= row['target_rank'] <= row['candidate_count']:
            raise ValueError('Invalid previous target rank')
    expected_mrr = sum(1 / row['target_rank'] for row in old_rows) / len(old_rows)
    if abs(summary['overall']['mrr'] - expected_mrr) > 1e-12:
        raise ValueError('Previous summary MRR differs from predictions')
    for k in (1, 5, 10):
        expected_hit = sum(row['target_rank'] <= k for row in old_rows) / len(old_rows)
        if abs(summary['overall']['hit_at_k'][str(k)] - expected_hit) > 1e-12:
            raise ValueError('Previous summary Hit@k differs from predictions')
    return {'summary': summary, 'rows': old,
            'input_sha256': {name: sha256(blob) for name, blob in blobs.items()},
            'source_directory': str(path.absolute()), 'summary_bytes': blobs['summary.json']}


def failure_counts(rows):
    counts = {'query_count': len(rows),
        'exact_rank_1': sum(r['unmasked_exact']['rank'] == 1 for r in rows),
        'exact_rank_2_to_5': sum(2 <= r['unmasked_exact']['rank'] <= 5 for r in rows),
        'exact_rank_6_to_10': sum(6 <= r['unmasked_exact']['rank'] <= 10 for r in rows),
        'exact_rank_above_10': sum(r['unmasked_exact']['rank'] > 10 for r in rows),
        'higher_ranked_clone_competitor': sum(r['higher_ranked_clone_competitor_exists'] for r in rows),
        'objective_top10_misses_rescued_by_mask': sum(
            r['objective_unmasked_exact']['rank'] > 10 and r['objective_masked_exact']['rank'] <= 10 for r in rows),
        'objective_masked_rank_above_10': sum(r['objective_masked_exact']['rank'] > 10 for r in rows),
        'unmasked_misses_with_clone_aware_hit_at_10': sum(
            r['unmasked_exact']['rank'] > 10 and r['clone_aware']['rank'] <= 10 for r in rows),
        'float32_vs_float64_rank_changes': sum(r['objective_unmasked_exact']['rank'] != r['unmasked_exact']['rank'] for r in rows),
        'top1_misses_tied_with_target_at_1e_minus_8': sum(
            r['unmasked_exact']['rank'] > 1 and r['top_score_tied_with_target_at_1e_minus_8'] for r in rows),
        'truncated_queries': sum(r['truncation']['dropped_tokens'] > 0 for r in rows)}
    counts['exact_top10_miss_rate'] = counts['exact_rank_above_10'] / len(rows)
    return counts


def analysis_summary(rows):
    by_repo = {repo: failure_counts([r for r in rows if r['repository'] == repo])
               for repo in sorted({r['repository'] for r in rows})}
    by_type = {kind: failure_counts([r for r in rows if r['query_type'] == kind])
               for kind in sorted({r['query_type'] for r in rows})}
    misses = sum(r['unmasked_exact']['rank'] > 10 for r in rows)
    for groups in (by_repo, by_type):
        for item in groups.values():
            item['share_of_all_exact_top10_misses'] = item['exact_rank_above_10'] / misses if misses else 0.0
    hubs = Counter((r['repository'], r['unmasked_exact']['top_five'][0]['inventory_entry_id'],
                    r['unmasked_exact']['top_five'][0]['function_id']) for r in rows if r['unmasked_exact']['rank'] > 1)
    return {'overall': failure_counts(rows), 'by_repository': by_repo, 'by_query_type': by_type,
            'most_frequent_wrong_top1_candidates': [
                {'repository': repo, 'inventory_entry_id': entry, 'function_id': symbol, 'query_count': count}
                for (repo, entry, symbol), count in hubs.most_common(10)]}


def report_text(result):
    lines = ['# Fixed epoch-4 synthetic retrieval audit', '',
        'Training-fit diagnostics only. No retraining, tuning, query regeneration or candidate changes.', '',
        'The original exact-target metrics are preserved separately. Masked and clone-aware scores are diagnostic views, not replacements.', '',
        '## Metrics', '',
        '| Group | View | Queries | Targets | Bank sizes by repository | Hit@1 | Hit@5 | Hit@10 | MRR | Median rank |',
        '|---|---|---:|---:|---|---:|---:|---:|---:|---:|']
    original = result['previous_comparison'].get('original_overall_metrics')
    if original:
        original_hit = original['hit_at_k']
        lines[6:6] = [f"Preserved original overall: {original['query_count']} queries; MRR {original['mrr']:.6f}; Hit@1 {original_hit['1']:.2%}; Hit@5 {original_hit['5']:.2%}; Hit@10 {original_hit['10']:.2%}.", '',
            'The table below contains explicitly recomputed audit views. See the rank comparison before interpreting any difference from the original result.', '']
    metrics = result['metrics']
    groups = [('overall', metrics['overall'])]
    groups += [(repo, value) for repo, value in metrics['by_repository'].items()]
    groups += [(kind, value) for kind, value in metrics['by_query_type'].items()]
    for label, views in groups:
        for view, value in views.items():
            bank = ', '.join(f'{repo}: {size}' for repo, size in value['candidate_bank_sizes_by_repository'].items())
            hit = value['hit_at_k']
            lines.append(f"| {label} | {view} | {value['query_count']} | {value['distinct_target_count']} | {bank} | "
                         f"{hit['1']:.2%} | {hit['5']:.2%} | {hit['10']:.2%} | {value['mrr']:.4f} | {value['median_target_rank']} |")
    lines += ['', 'For clone-aware rows, rank means the first target-or-direct-group-sibling rank; it is not the assigned target rank. Effective masked bank sizes and repository × query-type groups are available in summary.json.', '',
        '## Training objective', '',
        f"Fixed-checkpoint repository-scoped InfoNCE: **{result['fixed_checkpoint_infonce_loss']:.6f}**, using the saved temperature and actual training candidate/clone masks.", '',
        'This end-of-epoch fixed-weight loss is not the online epoch-average loss logged while weights were changing. The same per-query masked loss is attached to every metric view for reference; it is not a separate clone-aware or unmasked loss.', '',
        '## Failure contributions', '',
        '| Group | Queries | Exact top-10 misses | Miss rate | Share of all misses |',
        '|---|---:|---:|---:|---:|']
    analysis = result['failure_analysis']
    for kind in ('by_repository', 'by_query_type'):
        for name, item in analysis[kind].items():
            lines.append(f"| {name} | {item['query_count']} | {item['exact_rank_above_10']} | {item['exact_top10_miss_rate']:.2%} | {item['share_of_all_exact_top10_misses']:.2%} |")
    for kind, title in (('by_repository', 'Repository'), ('by_query_type', 'Query category')):
        name, item = max(analysis[kind].items(), key=lambda pair: pair[1]['exact_rank_above_10'])
        lines += ['', f"{title} contributing the most misses by count: **{name}**, {item['exact_rank_above_10']} top-10 misses among {item['query_count']} queries. Counts reflect group size as well as difficulty."]
    overall = analysis['overall']
    lines += ['', f"{overall['higher_ranked_clone_competitor']} queries have a higher-ranked direct clone-group competitor. Removing training-excluded clones rescues {overall['objective_top10_misses_rescued_by_mask']} objective-score top-10 misses; {overall['objective_masked_rank_above_10']} queries still miss the exact target after masking.", '',
        f"The separate clone-aware view turns {overall['unmasked_misses_with_clone_aware_hit_at_10']} exact top-10 misses into group matches. Existing group membership is a proxy, not proof that those functions are interchangeable.", '',
        f"Float32 objective logits versus canonical float64 cosine change {overall['float32_vs_float64_rank_changes']} target ranks. There are {overall['top1_misses_tied_with_target_at_1e_minus_8']} top-1 misses tied with the target to 1e-8, and {overall['truncated_queries']} truncated queries.", '',
        f"Identical normalized-vector non-clone competitors affect {result['bank_geometry']['queries_with_identical_vector_nonclone_competitor']} queries. Near-vector similarity is not classified by this exact-collision check.", '',
        '## Original result preservation', '',
        f"Compared with the previous diagnostic: {result['previous_comparison']['changed_target_ranks']} target ranks changed across {result['previous_comparison']['compared_queries']} queries. The original summary is copied unchanged to previous_diagnostic_summary.json. Any changed ranks remain explicitly reported rather than replacing the earlier result.", '',
        '## Verification and limits', '',
        'verification.json records CPU source/ID/mask checks, exact projection restoration, live last-attended-token pooling/output checks, normalized cosine checks, independent log-sum-exp loss checks, and checks that parameters/checkpoint/input manifests stayed unchanged.', '',
        'This audit separates measurable failure patterns; it does not prove a particular architectural or semantic cause. Inspect exported queries and wrong candidates before attributing residual failures to projection capacity, labels or text/code domain mismatch. No final held-out results are used for these diagnostics. Batched audit timings include verification overhead and are not per-request serving latency.', '']
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--train-bundle', required=True, type=Path)
    parser.add_argument('--previous-diagnostic', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    try:
        settings, dataset, criterion, checks = prepare(args.checkpoint, args.train_bundle, args.output_dir)
        previous = previous_diagnostic(args.previous_diagnostic, settings, dataset)
        # The previous result is also an immutable input, never an output location.
        if args.output_dir.resolve().is_relative_to(args.previous_diagnostic.resolve()):
            raise ValueError('Audit output must be outside the previous diagnostic')
        geometry = bank_geometry(dataset)
        if args.dry_run:
            print(json.dumps({'mode': 'dry_run', 'settings': settings, 'query_count': len(dataset),
                'distinct_target_count': len({s.target_index for s in dataset.samples}),
                'candidate_functions': len(dataset.targets), 'static_verification': checks,
                'bank_geometry': {k: v for k, v in geometry.items() if k != 'collision_groups'}, 'previous_diagnostic_verified': True,
                'qwen_loaded': False, 'queries_scored': False, 'output_created': False}, indent=2))
            return 0
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ValueError('A BF16 CUDA GPU is required for the fixed audit')
        started = time.perf_counter()
        batcher = QueryBatchTokenizer.from_pretrained(revision=settings['revision'], instruction=settings['instruction'],
                    max_length=settings['max_length'], local_files_only=True)
        model = ProjectionQueryEncoder.from_pretrained(revision=settings['revision'], device='cuda',
                                                       dtype=torch.bfloat16, local_files_only=True)
        load_projection_checkpoint(args.checkpoint, model)
        verify_projection(args.checkpoint, model)
        if _identity(args.checkpoint) != settings['checkpoint_files_sha256']:
            raise ValueError('Checkpoint changed after preflight')
        model.requires_grad_(False)
        model.eval()
        load_seconds = time.perf_counter() - started
        output = args.output_dir.absolute()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.mkdir()
        _write(output / 'run.json', {'schema_version': 1, 'kind': 'fixed_training_retrieval_audit',
            'created_at': datetime.now(timezone.utc).isoformat(), 'settings': settings,
            'previous_diagnostic': previous['source_directory'], 'previous_input_sha256': previous['input_sha256'],
            'runtime': {'python': platform.python_version(), 'torch': str(torch.__version__),
                        'gpu': torch.cuda.get_device_name(), 'cpu_threads': torch.get_num_threads(),
                        'float32_matmul_precision': torch.get_float32_matmul_precision(),
                        'allow_tf32': torch.backends.cuda.matmul.allow_tf32},
            'qwen_load_wall_seconds': load_seconds, 'timing_note': 'Audit includes verification overhead; not serving latency.'})
        result = score_audit(model, batcher, dataset, criterion, batch_size=settings['batch_size'])
        rows = result.pop('per_query')
        verify_projection(args.checkpoint, model)
        if _identity(args.checkpoint) != settings['checkpoint_files_sha256']:
            raise ValueError('Checkpoint files changed during audit')
        # Recheck every frozen payload hash after scoring, not just the manifest.
        from .dataset import FrozenQueryDataset
        FrozenQueryDataset(args.train_bundle)
        if sha256((args.train_bundle / 'manifest.json').read_bytes()) != settings['training_bundle_manifest_sha256']:
            raise ValueError('Training manifest changed during audit')
        after_previous = previous_diagnostic(args.previous_diagnostic, settings, dataset)
        if after_previous['input_sha256'] != previous['input_sha256']:
            raise ValueError('Previous diagnostic changed during audit')
        checks.update(result.pop('verification'))
        checks.update({'exact_projection_restoration_before_and_after': True,
                       'checkpoint_files_unchanged': True, 'all_frozen_payloads_reverified': True,
                       'previous_diagnostic_inputs_unchanged': True})
        changed = [{'sample_id': row['sample_id'], 'previous_rank': previous['rows'][row['sample_id']]['target_rank'],
                    'recomputed_rank': row['unmasked_exact']['rank']} for row in rows
                   if previous['rows'][row['sample_id']]['target_rank'] != row['unmasked_exact']['rank']]
        result.update({'schema_version': 1, 'status': 'complete', 'selected_epoch': 4,
            'role': 'training_fit_audit_not_generalization_or_replacement_official_metrics',
            'policies': {'canonical': 'unmasked_exact: same float64 cosine and deterministic ties as original diagnostic',
                'objective_unmasked_exact': 'float32 training logits, repository only; isolates numeric/temperature-rounding differences',
                'objective_masked_exact': 'actual training logits and label-dependent mask; diagnostic only',
                'clone_aware': 'canonical full bank; first exact target or direct same-repository group sibling; diagnostic proxy only'},
            'bank_geometry': geometry, 'failure_analysis': analysis_summary(rows),
            'previous_comparison': {'compared_queries': len(rows), 'changed_target_ranks': len(changed),
                 'rank_changes': changed, 'original_overall_metrics': previous['summary']['overall']},
            'finished_at': datetime.now(timezone.utc).isoformat()})
        with (output / 'previous_diagnostic_summary.json').open('xb') as handle:
            handle.write(previous['summary_bytes'])
        with (output / 'per_query.jsonl').open('x') as handle:
            for row in rows:
                handle.write(json.dumps(row, allow_nan=False) + '\n')
        _write(output / 'verification.json', checks)
        with (output / 'report.md').open('x') as handle:
            handle.write(report_text(result))
        _write(output / 'summary.json', result)  # Completion marker is last.
        print(json.dumps({'overall': result['metrics']['overall'],
                          'fixed_checkpoint_infonce_loss': result['fixed_checkpoint_infonce_loss'],
                          'changed_original_ranks': len(changed)}, indent=2), flush=True)
        print(f'Saved training audit: {output}', flush=True)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AssertionError) as error:
        parser.exit(1, f'Cannot audit training retrieval: {error}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
