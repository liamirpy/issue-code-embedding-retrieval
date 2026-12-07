"""Encode issue text and rank a supplied, compatible code-vector bank offline."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .training.checkpoint import load_projection_checkpoint
from .training.model import ProjectionQueryEncoder
from .training.tokenization import QueryBatchTokenizer


def rank_files(query, vectors, paths):
    vectors = np.asarray(vectors, dtype=np.float64)
    query = np.asarray(query, dtype=np.float64)
    if vectors.ndim != 2 or vectors.shape[1] != 256 or len(paths) != len(vectors):
        raise ValueError('Expected one file path for each 256D node vector')
    norms = np.linalg.norm(vectors, axis=1)
    if query.shape != (256,) or not np.isfinite(query).all() or np.linalg.norm(query) == 0:
        raise ValueError('Invalid query vector')
    if not np.isfinite(vectors).all() or (norms == 0).any():
        raise ValueError('Invalid or zero-norm node vectors')
    scores = vectors @ query / (norms * np.linalg.norm(query))
    best = {}
    for path, score in zip(paths, scores):
        path = str(path)
        if not path:
            raise ValueError('Empty file path')
        best[path] = max(best.get(path, -float('inf')), float(score))
    return [{'rank': i, 'file_path': path, 'score': score}
            for i, (path, score) in enumerate(sorted(best.items(), key=lambda item: (-item[1], item[0])), 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--issue-text', required=True, type=Path)
    parser.add_argument('--bank', required=True, type=Path, help='NPZ with vectors [N,256] and string file_paths [N]')
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error('Choose a new output directory')
    manifest = json.loads((args.checkpoint / 'manifest.json').read_text())
    revision = manifest['model']['revision']
    model = ProjectionQueryEncoder.from_pretrained(revision=revision, device=args.device,
                                                   dtype=torch.float32, local_files_only=True)
    metadata = load_projection_checkpoint(args.checkpoint, model)
    config = metadata['provenance']['tokenization']
    tokenizer = QueryBatchTokenizer.from_pretrained(revision=revision, instruction=config['instruction'],
                                                    max_length=config['max_length'], local_files_only=True)
    batch = tokenizer.encode_queries([args.issue_text.read_text()])
    with torch.inference_mode():
        vector = model(input_ids=batch['input_ids'].to(args.device),
                       attention_mask=batch['attention_mask'].to(args.device))[0].cpu().numpy()
    with np.load(args.bank, allow_pickle=False) as bank:
        ranking = rank_files(vector, bank['vectors'], bank['file_paths'])
    args.output_dir.mkdir(parents=True)
    np.save(args.output_dir / 'query_vector.npy', vector)
    (args.output_dir / 'ranking.json').write_text(json.dumps(ranking, indent=2) + '\n')


if __name__ == '__main__':
    main()
