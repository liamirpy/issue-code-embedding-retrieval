"""Score the fixed epoch-4 projection on both final groups, without training.

Use --dry-run to verify bundles, checkpoint weights and saved settings without
loading Qwen, selecting a GPU, writing output or scoring any issue.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from types import SimpleNamespace
import time

import torch
from torch import nn

from .checkpoint import load_projection_checkpoint
from .model import DEFAULT_INSTRUCTION, MODEL_ID, ProjectionQueryEncoder
from .prepare_evaluation import FINAL_PARTITIONS, load_evaluation_bundle
from .tokenization import MAX_CONTEXT_LENGTH, QueryBatchTokenizer
from .validation import evaluate_retrieval


def _json(path):
    return json.loads(Path(path).read_text())


def _identity(checkpoint):
    return {name: hashlib.sha256((checkpoint / name).read_bytes()).hexdigest()
            for name in ('manifest.json', 'projection.safetensors')}


def selected_checkpoint_settings(checkpoint):
    """Verify the fixed selected head on CPU without reading held-out data."""
    checkpoint = Path(checkpoint).absolute()
    before = _identity(checkpoint)
    manifest = _json(checkpoint / 'manifest.json')
    revision = manifest['model']['revision']
    # The real checkpoint loader checks shapes, hashes, revision and metadata.
    # An empty backbone avoids all pretrained loading and encoder execution.
    encoder = nn.Module()
    encoder.config = SimpleNamespace(hidden_size=1024, model_type='qwen3')
    with torch.random.fork_rng(devices=[]):
        probe = ProjectionQueryEncoder(encoder, revision=revision)
    metadata = load_projection_checkpoint(checkpoint, probe)
    summary = _json(checkpoint.parent / 'summary.json')
    best = _json(checkpoint.parent / 'best.json')
    if not (summary.get('status') == 'complete' and summary.get('best_epoch') == 4
            and summary.get('best_checkpoint') == checkpoint.name == 'epoch_0004'
            and metadata.get('epoch') == 4 and best.get('epoch') == 4
            and best.get('checkpoint') == 'epoch_0004'
            and summary.get('selection_metric') == best.get('selection_metric') == 'mrr_all'
            and summary.get('best_score') == best.get('selection_score')):
        raise ValueError('Expected the completed run and its validation-selected epoch 4')
    provenance = metadata['provenance']
    tokens = provenance['tokenization']
    if not (tokens.get('model_id') == MODEL_ID and tokens.get('revision', '').lower() == revision.lower()
            and tokens.get('instruction') == DEFAULT_INSTRUCTION
            and tokens.get('padding_side') == 'left' and tokens.get('truncation_side') == 'right'
            and type(tokens.get('max_length')) is int and 1 <= tokens['max_length'] <= MAX_CONTEXT_LENGTH):
        raise ValueError('Unsupported checkpoint tokenization policy')
    dtypes = provenance['backbone_parameter_dtypes']
    if dtypes != ['torch.bfloat16']:
        raise ValueError('Expected the selected run BF16 backbone')
    batch_size = metadata['config']['validation_batch_size']
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('Invalid saved validation batch size')
    if before != _identity(checkpoint):
        raise ValueError('Checkpoint changed during preflight')
    settings = {'revision': revision, 'instruction': tokens['instruction'],
                'max_length': tokens['max_length'], 'batch_size': batch_size,
                'encoder_dtype': 'bfloat16', 'selected_epoch': 4,
                'checkpoint_files_sha256': before,
                'validation_selection_score': summary['best_score']}
    return settings, metadata


def preflight(checkpoint, bundle_root, output):
    """Validate saved head and fixed model-selection provenance on the CPU."""
    checkpoint, bundle_root, output = map(lambda p: Path(p).absolute(), (checkpoint, bundle_root, output))
    if output.exists() or output.is_symlink():
        raise ValueError('Output already exists; choose a new evaluation directory')
    for source in (checkpoint.parent, bundle_root):
        if output.resolve().is_relative_to(source.resolve()):
            raise ValueError('Evaluation output must be outside input bundles and training run')
    settings, metadata = selected_checkpoint_settings(checkpoint)
    bundles = {group: load_evaluation_bundle(bundle_root / group, partition=group)
               for group in FINAL_PARTITIONS}
    if any(bundle.split_sha256 != metadata['provenance']['validation_split_sha256']
           for bundle in bundles.values()):
        raise ValueError('Final split differs from checkpoint validation split')
    return settings, bundles


def _write(path, value):
    with Path(path).open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--bundle-root', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    try:
        settings, bundles = preflight(args.checkpoint, args.bundle_root, args.output_dir)
        if args.dry_run:
            print(json.dumps({'mode': 'dry_run', 'settings': settings,
                              'tasks': {group: len(bundle.tasks) for group, bundle in bundles.items()},
                              'qwen_loaded': False, 'issues_scored': False, 'output_created': False}, indent=2))
            return 0
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ValueError('A CUDA GPU supporting BF16 is required for the fixed evaluation')
        started = time.perf_counter()
        batcher = QueryBatchTokenizer.from_pretrained(revision=settings['revision'],
                    instruction=settings['instruction'], max_length=settings['max_length'], local_files_only=True)
        model = ProjectionQueryEncoder.from_pretrained(revision=settings['revision'], device='cuda',
                                                       dtype=torch.bfloat16, local_files_only=True)
        metadata = load_projection_checkpoint(args.checkpoint, model)
        if _identity(args.checkpoint) != settings['checkpoint_files_sha256'] or metadata['epoch'] != 4:
            raise ValueError('Checkpoint changed after preflight')
        model.requires_grad_(False)
        model.eval()
        load_seconds = time.perf_counter() - started
        output = args.output_dir.absolute()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.mkdir()  # Exclusive reservation works on scratch without rename flags.
        _write(output / 'run.json', {'schema_version': 1, 'kind': 'fixed_final_retrieval_evaluation',
               'created_at': datetime.now(timezone.utc).isoformat(), 'settings': settings,
               'checkpoint': str(args.checkpoint.absolute()), 'qwen_load_wall_seconds': load_seconds,
               'runtime': {'python': platform.python_version(), 'torch': str(torch.__version__),
                           'gpu': torch.cuda.get_device_name(), 'cpu_threads': torch.get_num_threads()},
               'timing_note': 'Component timings are batched wall times, not per-request latency; model loading is separate. No warm-up is excluded.'})
        summaries = {}
        for group, bundle in bundles.items():
            metrics = evaluate_retrieval(model, batcher, bundle, batch_size=settings['batch_size'])
            metrics.pop('selection_metric', None)
            metrics.pop('selection_score', None)
            metrics['evaluation_manifest_sha256'] = metrics.pop('validation_manifest_sha256')
            metrics['partition'] = group
            metrics['role'] = 'final_evaluation_not_for_model_selection'
            _write(output / f'{group}.json', metrics)
            summaries[group] = {key: metrics[key] for key in (
                'task_count', 'mapped_task_count', 'coverage', 'mrr_all', 'mrr_covered',
                'hit_at_k', 'recall_at_k', 'hit_at_k_covered', 'recall_at_k_covered',
                'truncation', 'query_encode_wall_seconds', 'tokenization_wall_seconds', 'search_wall_seconds')}
            print(f'{group}: MRR={metrics["mrr_all"]:.6f}; Hit@10={metrics["hit_at_k"]["10"]:.4f}', flush=True)
        _write(output / 'summary.json', {'schema_version': 1, 'status': 'complete',
               'selected_epoch': 4, 'groups': summaries,
               'finished_at': datetime.now(timezone.utc).isoformat()})
        print(f'Saved final evaluation: {output}', flush=True)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        parser.exit(1, f'Cannot evaluate: {error}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
