# Issue-to-Code Embedding Retrieval

This repository contains a reproducible research implementation for learning an issue-to-code retrieval projection. It is independent of the APR and Agentic_APR repositories.

The accompanying paper is [Teaching Code Retrievers with Gemma 4: Source-Grounded Synthetic Queries for GitHub Issue Localization](paper/main.tex). The paper is the authoritative description of the reported experiment; this README is the practical guide to the code and artifacts. The pipeline figure is available at [paper/pipline.png](paper/pipline.png).

![Issue-to-code retrieval pipeline](paper/pipline.png)

The central question is whether a natural-language software issue can be mapped into the same vector space as existing source-code nodes so that relevant functions and files receive high cosine-similarity scores.

## Pipeline

```text
Source snapshots, AST/code graphs, and precomputed code vectors
                         |
                         v
        Source-bound synthetic query generation
                         |
                         v
          Frozen Qwen3 issue-text encoder
          1,024-dimensional query representation
                         |
                         v
       Trainable 1,024 -> 256 projection head
                         |
                         v
       L2-normalized 256-dimensional issue vector
                         |
                         v
     Repository-scoped cosine-similarity ranking
                         |
                         v
        Function/node ranking and MAX file aggregation
                         |
                         v
              Hit@K, Recall@K, and MRR
```

The Qwen encoder and code-node vectors remain frozen. Only the linear projection is trained. The code-node embeddings are dataset-provided 256-dimensional vectors; their original generating encoder is not identified in the available metadata.

## Synthetic query generation

Synthetic queries were generated from indexed source functions and bounded source evidence. The generation process did not use real GitHub issue descriptions, developer patches, test patches, or reference labels as query-generation input.

Each candidate passed structured analysis, AST/source-evidence checks, identifier-leakage checks, schema validation, evidence-reference checks, and semantic review. The historical batch contains 1,165 automatically accepted rows. A later deterministic export contains 1,135 rows after normalized-text collision and duplicate handling. These are source-grounded synthetic examples, not human-verified bug reports.

The generated query types were functional behavior questions, source-grounded edge-case questions, and hypothetical troubleshooting questions.

## Model and training

The issue encoder is `Qwen/Qwen3-Embedding-0.6B` at revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`.

For an issue representation `h(q) in R^1024`, the implementation uses the affine projection `z(q) = normalize(W h(q) + b)`, where `W in R^(256x1024)` and `b in R^256`. The projection has 262,400 trainable parameters. The paper's compact equation omits the bias term in its notation.

The primary experiment used repository-scoped InfoNCE. Training settings were:

| Parameter | Value |
| --- | --- |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Batch size | 8 |
| Epochs | 10 |
| InfoNCE temperature | 0.07 |
| Gradient clipping | 1.0 |
| Random seed | 42 |
| Backbone | Frozen BF16 Qwen3 |
| Projection | FP32 affine 1,024 -> 256 |

The candidate bank contains 782 functions, including 642 distinct positive target functions in the historical synthetic dataset. InfoNCE uses eligible candidates from the same repository and masks direct source/AST clone-group siblings during training. Evaluation uses the complete unmasked task-specific candidate bank.

Three objectives were compared on the historical 1,165-row run: InfoNCE only, cosine alignment only, and InfoNCE plus a hardest-negative logistic ranking term. For the hybrid objective, `L_rank = softplus(-g / 0.01)` and `L_hybrid = L_InfoNCE + 1.0 * L_rank`, where `g` is the positive-minus-hardest-negative cosine gap.

## Results

The selected InfoNCE checkpoint was epoch 4, selected by development MRR `0.2844414253`. All three objective comparisons used the same historical 1,165-pair dataset; the later 1,135-row export was not used for Table 2.

| Objective on 16 real development issues | Hit@1 | Hit@5 | Hit@10 | MRR |
| --- | ---: | ---: | ---: | ---: |
| Untrained projection | 0.00% | 0.00% | 0.00% | 0.0170 |
| InfoNCE | **25.00%** | **31.25%** | 37.50% | **0.2844** |
| Cosine alignment | 6.25% | 12.50% | 12.50% | 0.0879 |
| Hybrid | 18.75% | **31.25%** | **43.75%** | 0.2569 |

InfoNCE retrieves a mapped relevant function first for 4 of 16 issues and has the highest MRR. Hybrid training retrieves a relevant function in the top ten for 7 of 16 issues, the highest Hit@10, but has lower MRR and Hit@1. These are preliminary development-set results, not downstream patch-correctness results.

## Evaluation splits and labels

The reported evaluation contains 16 real GitHub development issues from FastAPI and Requests. A separate synthetic group-holdout experiment used disjoint target/clone-connected components to test unseen positive associations in familiar repositories. A separate HTTPX experiment tested an unseen repository. Those auxiliary experiments are not part of the Table 2 numbers.

Reference-edit labels are approximate: changed old lines map to the innermost enclosing function; insertions map only when surrounding old anchors identify one existing function. Module-level edits, new files/functions, ambiguous boundaries, and missing graph/vector candidates remain unmapped.

## Repository layout

| Path | Purpose |
| --- | --- |
| `synthetic_retrieval_v1/training/` | Training, loss, checkpoint, validation, and evaluation code |
| `synthetic_retrieval_v1/generation/` | Source-grounded synthetic-query generation and export code |
| `synthetic_retrieval_v1/verification/` | Artifact and provenance verification utilities |
| `synthetic_retrieval_v1/configs/` | Frozen experiment configuration |
| `synthetic_retrieval_v1/retrieve.py` | Portable issue-vector and file-ranking entry point |
| `tests/` | Offline unit tests |
| `results/` | Historical metrics, predictions, and verification logs |
| `REPORT/` | Academic report and source manifest |
| `paper/` | Final paper source and pipeline figure |
| `data/synthetic_queries/` | Sanitized 1,135-row public synthetic-query export |
| `local_data/` | Local bundles and checkpoint; excluded from Git |

## Reproducibility

The recorded environment was Python 3.12.15, PyTorch 2.13.0+cu130, Transformers 5.20.2, and NumPy 2.5.4. The repository records dependency ranges rather than a complete lockfile. The pinned Qwen revision and compatible local model cache are required for model execution.

```bash
cd /srv/issue-code-embedding-retrieval
PY=/srv/Developer_agent/.venv-baseline/bin/python
"$PY" -m unittest discover -s tests -v
"$PY" -m synthetic_retrieval_v1.training.train --train-bundle local_data/training --validation-bundle local_data/validation --revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 --output-dir runs/training --dry-run
"$PY" -m synthetic_retrieval_v1.training.evaluate --checkpoint local_data/checkpoint/epoch_0004 --bundle-root local_data/evaluation --output-dir runs/evaluation --dry-run
```

To encode an issue and rank a compatible bank:

```bash
"$PY" -m synthetic_retrieval_v1.retrieve --checkpoint local_data/checkpoint/epoch_0004 --issue-text path/to/issue.txt --bank path/to/repository_bank.npz --output-dir runs/example --device cpu
```

The bank must contain `vectors` with shape `[N, 256]` and `file_paths` with one path per vector. The command writes `query_vector.npy` and `ranking.json`.

The packaged local bundles contain 1,135 rows, while the historical run records 1,165 rows. A new run on the copied bundle must not be described as an exact reproduction unless the original 1,165-row bundle is restored.

## Scope and limitations

- Code vectors are precomputed inputs; this repository does not train a code encoder.
- The sanitized synthetic-query export is included under `data/synthetic_queries/`; raw embeddings and repository snapshots are not.
- The original code-vector model is unspecified in the available metadata.
- Synthetic queries are automatically accepted and not human-curated.
- Reference-edit labels are approximate locations, not verified root causes.
- Missing target mappings affect coverage and all-task metrics.
- Historical training and evaluation were not rerun during packaging.
- Local data, model weights, caches, and new run outputs are excluded from Git.
- Verify third-party data and model licenses before publishing them.

See [REPORT/report.md](REPORT/report.md) for the academic method and result discussion, and [REPORT/source_manifest.json](REPORT/source_manifest.json) for copied-file hashes.

The configured remote is `git@github.com:liamirpy/issue-code-embedding-retrieval.git`. Preparing this repository does not push or publish any files.
