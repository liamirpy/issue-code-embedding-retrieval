"""Train the projection using frozen synthetic inputs and fixed real validation.

Use --dry-run for local input verification without pretrained loading or output.
Production execution requires an explicit full Qwen checkpoint revision.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re

import torch

from .dataset import FrozenQueryDataset
from .model import ProjectionQueryEncoder
from .tokenization import DEFAULT_MAX_LENGTH, QueryBatchTokenizer
from .trainer import TrainConfig, preflight_training_inputs, train_projection
from .validation import load_validation_bundle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-bundle", required=True, type=Path)
    parser.add_argument("--validation-bundle", required=True, type=Path)
    parser.add_argument("--revision", required=True, help="Full Qwen commit SHA, shared by encoder and tokenizer")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--validation-batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda", help="Explicit CPU or CUDA device for the actual run")
    parser.add_argument("--encoder-dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--allow-download", action="store_true", help="Intentionally allow pinned pretrained asset downloads")
    parser.add_argument("--dry-run", action="store_true", help="Verify local bundles/config only; load no pretrained assets")
    args = parser.parse_args(argv)
    try:
        config = TrainConfig(epochs=args.epochs, batch_size=args.batch_size,
                             validation_batch_size=args.validation_batch_size,
                             learning_rate=args.learning_rate, weight_decay=args.weight_decay,
                             gradient_clip_norm=args.gradient_clip_norm, temperature=args.temperature,
                             seed=args.seed, device=args.device)
        config.validate()
        if re.fullmatch(r"[0-9a-fA-F]{40}", args.revision) is None:
            raise ValueError("--revision must be a full immutable 40-character checkpoint SHA")
        from .tokenization import MAX_CONTEXT_LENGTH
        if not 1 <= args.max_length <= MAX_CONTEXT_LENGTH:
            raise ValueError("--max-length is outside the selected encoder's context limit")
        if args.output_dir.exists() or args.output_dir.is_symlink():
            raise ValueError("Output already exists; choose a fresh training run directory")
        dataset = FrozenQueryDataset(args.train_bundle)
        # Deliberately no user-provided split override: production selection is
        # restricted to the canonical fixed validation assignment.
        validation = load_validation_bundle(args.validation_bundle)
        dataset, _, _ = preflight_training_inputs(dataset, validation, args.output_dir, config=config)
        if args.dry_run:
            print(json.dumps({"mode": "dry_run", "config": asdict(config),
                              "training_rows": len(dataset), "candidate_functions": len(dataset.targets),
                              "validation_tasks": len(validation.tasks), "revision": args.revision,
                              "max_length": args.max_length, "output_created": False}, indent=2))
            return 0
        device = torch.device(config.device)
        cuda_devices = []
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise ValueError("CUDA was requested but is unavailable; use a GPU PyTorch environment or --device cpu")
            cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()]
        # Seed projection initialization as well as the loop's separate shuffle
        # generator. Restore caller RNG states when main is invoked as a library.
        with torch.random.fork_rng(devices=cuda_devices):
            torch.random.default_generator.manual_seed(config.seed)
            if cuda_devices:
                with torch.cuda.device(cuda_devices[0]):
                    torch.cuda.manual_seed(config.seed)
            dtype = getattr(torch, args.encoder_dtype)
            batcher = QueryBatchTokenizer.from_pretrained(revision=args.revision, max_length=args.max_length,
                                                         local_files_only=not args.allow_download)
            model = ProjectionQueryEncoder.from_pretrained(revision=args.revision, device=device,
                                                           dtype=dtype, local_files_only=not args.allow_download)
            train_projection(model, batcher, dataset, validation, args.output_dir, config=config)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Cannot train: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
