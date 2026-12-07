"""Measure synthetic training-pair retrieval with fixed epoch 4; never train.

This diagnostic uses repository-scoped cosine ranking without label-dependent
clone masking. It measures training fit, not held-out generalization.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

from .checkpoint import load_projection_checkpoint
from .dataset import FrozenQueryDataset, sha256
from .evaluate import _identity, _write, selected_checkpoint_settings
from .model import ProjectionQueryEncoder
from .tokenization import QueryBatchTokenizer


def preflight(checkpoint, train_bundle, output):
    checkpoint, train_bundle, output = (Path(p).absolute() for p in (checkpoint, train_bundle, output))
    if output.exists() or output.is_symlink():
        raise ValueError('Output exists; choose a fresh diagnostic directory')
    for source in (checkpoint.parent, train_bundle):
        if output.resolve().is_relative_to(source.resolve()):
            raise ValueError('Diagnostic output must be outside training run and input bundle')
    settings, metadata = selected_checkpoint_settings(checkpoint)
    manifest_bytes = (train_bundle / 'manifest.json').read_bytes()
    dataset = FrozenQueryDataset(train_bundle)
    if (train_bundle / 'manifest.json').read_bytes() != manifest_bytes:
        raise ValueError('Training manifest changed during preflight')
    manifest_hash = sha256(manifest_bytes)
    if manifest_hash != metadata['provenance']['training_bundle_manifest_sha256']:
        raise ValueError('Training bundle differs from selected checkpoint provenance')
    if (len(dataset) != metadata['provenance']['training_rows']
            or len(dataset.targets) != metadata['provenance']['candidate_functions']):
        raise ValueError('Training counts differ from selected checkpoint provenance')
    settings = dict(settings, training_bundle_manifest_sha256=manifest_hash)
    return settings, dataset


def _aggregate(rows):
    count = len(rows)
    if not count:
        raise ValueError('Empty diagnostic metric group')
    return {'query_count': count,
            'mrr': sum(1 / row['target_rank'] for row in rows) / count,
            'hit_at_k': {str(k): sum(row['target_rank'] <= k for row in rows) / count for k in (1, 5, 10)},
            'mean_target_rank': sum(row['target_rank'] for row in rows) / count}


def score_training_retrieval(model, batcher, dataset, *, batch_size=8, detailed_scores=False):
    """Rank exact targets in each repository's complete frozen candidate bank.

    Only query strings enter tokenization/model inference. No training loss,
    optimizer, source execution or known-positive clone mask is used.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('batch_size must be positive')
    if not dataset.samples:
        raise ValueError('Empty synthetic diagnostic set')
    bank = dataset.candidate_vectors.astype(np.float64)
    norms = np.linalg.norm(bank, axis=1, keepdims=True)
    if bank.shape != (len(dataset.targets), 256) or not np.isfinite(bank).all() or not (norms > 0).all():
        raise ValueError('Invalid candidate vectors')
    bank /= norms
    repositories = sorted({target.repository for target in dataset.targets})
    indices = {repo: np.array([i for i, target in enumerate(dataset.targets) if target.repository == repo])
               for repo in repositories}
    device = next(model.parameters()).device
    previous = model.training
    rows = []
    timings = {'tokenization_wall_seconds': 0.0, 'query_encode_wall_seconds': 0.0, 'search_wall_seconds': 0.0}
    model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, len(dataset.samples), batch_size):
                samples = dataset.samples[start:start + batch_size]
                began = time.perf_counter()
                batch = batcher.encode_queries([sample.query for sample in samples])
                timings['tokenization_wall_seconds'] += time.perf_counter() - began
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                began = time.perf_counter()
                encoded = model(input_ids=batch['input_ids'].to(device), attention_mask=batch['attention_mask'].to(device))
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                timings['query_encode_wall_seconds'] += time.perf_counter() - began
                if (not isinstance(encoded, torch.Tensor) or not encoded.is_floating_point()
                        or encoded.shape != (len(samples), 256) or not bool(torch.isfinite(encoded).all())):
                    raise ValueError('Invalid encoded query vectors')
                queries = encoded.detach().float().cpu().numpy().astype(np.float64)
                lengths = np.linalg.norm(queries, axis=1, keepdims=True)
                if not np.isfinite(lengths).all() or not (lengths > 0).all():
                    raise ValueError('Zero or invalid encoded query vector')
                queries /= lengths
                for i, (sample, query) in enumerate(zip(samples, queries)):
                    target = dataset.targets[sample.target_index]
                    began = time.perf_counter()
                    candidates = indices[target.repository]
                    scores = bank[candidates] @ query
                    function_ids = [dataset.targets[j].function_id for j in candidates]
                    entry_ids = [dataset.targets[j].inventory_entry_id for j in candidates]
                    order = np.lexsort((entry_ids, function_ids, -scores))
                    ranked = candidates[order]
                    rank = int(np.flatnonzero(ranked == sample.target_index)[0]) + 1
                    timings['search_wall_seconds'] += time.perf_counter() - began
                    rows.append({'sample_id': sample.sample_id, 'query_type': sample.query_type,
                        'repository': target.repository, 'target_function_id': target.function_id,
                        'inventory_entry_id': target.inventory_entry_id,
                        'candidate_count': len(candidates), 'target_rank': rank,
                        'top_inventory_entry_ids': [dataset.targets[j].inventory_entry_id for j in ranked[:10]],
                        'top_function_ids': [dataset.targets[j].function_id for j in ranked[:10]],
                        'truncation': {key: int(batch[key][i]) for key in
                            ('original_lengths', 'retained_lengths', 'dropped_tokens')}})
                    if detailed_scores:
                        competitor = next(j for j in ranked if j != sample.target_index)
                        target_score = float(bank[sample.target_index] @ query)
                        competitor_score = float(bank[competitor] @ query)
                        rows[-1].update(target_score=target_score,
                            best_competitor_score=competitor_score,
                            best_competitor_function_id=dataset.targets[competitor].function_id,
                            target_minus_best_competitor_margin=target_score-competitor_score)

    finally:
        model.train(previous)
    return {'role': 'synthetic_training_fit_diagnostic_not_generalization',
            'candidate_policy': 'all frozen inventory candidates within the query repository; no clone masking',
            'positive_policy': 'exact inventory target only; clone siblings remain separate candidates',
            'tie_breaking': 'descending cosine, lexicographic function ID, then inventory entry ID',
            'overall': _aggregate(rows),
            'by_repository': {repo: _aggregate([r for r in rows if r['repository'] == repo])
                              for repo in sorted({r['repository'] for r in rows})},
            'by_query_type': {kind: _aggregate([r for r in rows if r['query_type'] == kind])
                              for kind in sorted({r['query_type'] for r in rows})},
            'candidate_functions': len(dataset.targets),
            'candidate_counts_by_repository': {repo: len(value) for repo, value in indices.items()},
            'truncation': {'query_count': len(rows),
                           'truncated_queries': sum(r['truncation']['dropped_tokens'] > 0 for r in rows),
                           'dropped_tokens': sum(r['truncation']['dropped_tokens'] for r in rows)},
            **timings, 'per_query': rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--train-bundle', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    try:
        settings, dataset = preflight(args.checkpoint, args.train_bundle, args.output_dir)
        if args.dry_run:
            print(json.dumps({'mode': 'dry_run', 'settings': settings, 'training_queries': len(dataset),
                'candidate_functions': len(dataset.targets), 'qwen_loaded': False,
                'queries_scored': False, 'output_created': False}, indent=2))
            return 0
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ValueError('A CUDA GPU supporting BF16 is required')
        started = time.perf_counter()
        batcher = QueryBatchTokenizer.from_pretrained(revision=settings['revision'],
            instruction=settings['instruction'], max_length=settings['max_length'], local_files_only=True)
        model = ProjectionQueryEncoder.from_pretrained(revision=settings['revision'], device='cuda',
                                                       dtype=torch.bfloat16, local_files_only=True)
        load_projection_checkpoint(args.checkpoint, model)
        if _identity(args.checkpoint) != settings['checkpoint_files_sha256']:
            raise ValueError('Checkpoint changed after preflight')
        model.requires_grad_(False)
        model.eval()
        load_seconds = time.perf_counter() - started
        output = args.output_dir.absolute()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.mkdir()
        _write(output / 'run.json', {'schema_version': 1, 'kind': 'training_retrieval_diagnostic',
            'created_at': datetime.now(timezone.utc).isoformat(), 'settings': settings,
            'checkpoint': str(args.checkpoint.absolute()), 'qwen_load_wall_seconds': load_seconds,
            'runtime': {'python': platform.python_version(), 'torch': str(torch.__version__),
                'gpu': torch.cuda.get_device_name(), 'cpu_threads': torch.get_num_threads()},
            'timing_note': 'Batched component wall times, not individual-request latency. Model loading is separate; no warm-up is excluded.'})
        result = score_training_retrieval(model, batcher, dataset, batch_size=settings['batch_size'])
        rows = result.pop('per_query')
        with (output / 'per_query.jsonl').open('x') as handle:
            for row in rows:
                handle.write(json.dumps(row, allow_nan=False) + '\n')
        _write(output / 'summary.json', {'schema_version': 1, 'status': 'complete',
            'selected_epoch': 4, **result, 'finished_at': datetime.now(timezone.utc).isoformat()})
        print(json.dumps(result['overall'], indent=2), flush=True)
        print(f'Saved training diagnostic: {output}', flush=True)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        parser.exit(1, f'Cannot diagnose training retrieval: {error}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
