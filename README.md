<<<<<<< HEAD
# Issue-to-Code Embedding Retrieval

A standalone research package for learning a projection from issue-text embeddings to existing code-node vectors. This repository preserves historical training and evaluation results; it is separate from the APR pipeline.

## Method

A frozen `Qwen/Qwen3-Embedding-0.6B` encoder produces 1,024-dimensional query representations. A trainable linear projection maps them to the existing 256-dimensional code-vector space. Training uses repository-scoped contrastive retrieval; inference uses cosine similarity. File retrieval aggregates node evidence using MAX.

Only the projection was trained in the reported experiment, not the complete language model. See [the academic report](REPORT/report.md) for formulas, experimental settings, results, and limitations.

## Contents

| Path | Purpose |
| --- | --- |
| `synthetic_retrieval_v1/training/` | Historical training, checkpoint, tokenization and evaluation implementations |
| `synthetic_retrieval_v1/generation/`, `verification/` | Historical synthetic-data preparation utilities |
| `synthetic_retrieval_v1/configs/`, `prompts/` | Preserved configuration and generation prompts |
| `synthetic_retrieval_v1/retrieve.py` | Portable offline issue-to-vector and file-ranking entry point |
| `tests/` | Model, loss, tokenization, checkpoint and file aggregation tests |
| `results/` | Saved historical results and current verification logs |
| `REPORT/` | Method, provenance and reproducibility documentation |
| `local_data/` | Local-only bundles and checkpoint; excluded from Git |

Internal historical READMEs describe earlier milestones and original workspace commands. This root README defines standalone usage. Additional training variants in the preserved source are not the projection experiment reported here.

## Environment

Python 3.11+ is required. Install with `python -m pip install -e .` in your own environment; offline installation requires the dependencies already installed or a local wheel cache. The existing development environment can run the commands below without installation from this directory. No model is downloaded by the documented offline commands.

The recorded training environment was Python 3.12.15, PyTorch 2.13.0+cu130, Transformers 5.20.2 and NumPy 2.5.4. Dependency ranges in `pyproject.toml` are compatibility requirements, not an exact historical lockfile. A compatible CUDA environment and cached model revision are required for historical training/evaluation.

## Tests and preflight

```bash
cd /srv/issue-code-embedding-retrieval
PY=/srv/Developer_agent/.venv-baseline/bin/python
"$PY" -m unittest discover -s tests -v
"$PY" -m synthetic_retrieval_v1.training.train --train-bundle local_data/training --validation-bundle local_data/validation --revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 --output-dir runs/training --dry-run
"$PY" -m synthetic_retrieval_v1.training.evaluate --checkpoint local_data/checkpoint/epoch_0004 --bundle-root local_data/evaluation --output-dir runs/evaluation --dry-run
```

Remove `--dry-run` to train or evaluate using the existing backend. These operations have **not** been rerun while packaging. Use a fresh output directory for each experiment.

**Reproducibility caveat:** the available training bundle contains 1,135 rows, whereas the historical run records 1,165. The copied bundle is usable but is not established as the exact training input of that checkpoint. Do not describe a new training run on it as an exact reproduction.

## Encode a new issue and rank files

Provide a UTF-8 issue file and an NPZ bank with `vectors` of shape `[N,256]` and Unicode `file_paths` of shape `[N]`. The vectors must come from the same code-embedding configuration as the training targets and the intended repository snapshot. Dimensional validity alone cannot establish compatibility.

```bash
"$PY" -m synthetic_retrieval_v1.retrieve \
  --checkpoint local_data/checkpoint/epoch_0004 \
  --issue-text local_data/example_issue.txt \
  --bank local_data/repository_bank.npz \
  --output-dir runs/example --device cpu
```

Outputs: `query_vector.npy` and `ranking.json`. The convenience entry point uses float32, unlike historical BF16 inference, and alphabetical file-path tie-breaking. It does not claim bit-identical reproduction of historical rankings. The bank/example text must be supplied by the user. Source data, model cache and checkpoints are not included in Git.

## Saved results

| Evaluation | Issues | Hit@1 | Hit@5 | Hit@10 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Familiar function retrieval | 65 | 0/65 | 6/65 | 8/65 | 0.059199 |
| Unseen function retrieval | 48 | 1/48 | 1/48 | 1/48 | 0.028866 |
| Exploratory file retrieval | 129 | 5/129 | 24/129 | 37/129 | 0.123112 |

These are different evaluation units/populations, not directly comparable configurations. Missing mapped function labels remain in the all-task denominators. Consult the saved JSON for covered-only metrics.

## Publication boundaries

`.gitignore` excludes local data, checkpoints, caches and new run outputs. Historical result JSON is retained. The Git remote is `git@github.com:liamirpy/issue-code-embedding-retrieval.git`; preparing this folder does not publish it. No license grant is inferred for third-party data or model weights. Obtain appropriate redistribution permission before uploading them. No original APR files were changed.
=======
# issue-code-embedding-retrieval
>>>>>>> origin/main
