# Group-held-out synthetic retrieval diagnostic

Status: the fixed run completed as job **638781**. See the
[completed analysis](../results/synthetic_holdout_analysis/job638781_v1/report.md).
The launch procedure below is historical; do not resubmit this completed experiment.
Existing full-data models cannot provide valid held-out scores on these queries,
because they already trained on all 1,165.

Selected epoch seven: training MRR 0.185924, synthetic-development MRR 0.090362,
synthetic-test MRR 0.077110 with Hit@1=3/175. Real-development post-selection
MRR is 0.198771, measured under different positive/bank conventions. All 1,020
updates were training-only and target/clone groups remain disjoint. The result
supports limited new-target association generalization, not a unique sentence-
quality diagnosis. No further experiment was launched.

## Question and fixed partition

Can a fresh frozen-Qwen + affine InfoNCE model generalize from synthetic training
queries to synthetic queries for functions that have no positive training query?
This narrows the fit-versus-transfer diagnosis; it does **not** prove that wording
alone causes poor real-issue retrieval.

| Partition | Queries | Distinct positive targets | Connected components |
|---|---:|---:|---:|
| Training | 815 | 445 | 424 |
| Synthetic development | 175 | 99 | 93 |
| Synthetic test | 175 | 98 | 93 |

Query types:

| Partition | Functional | Edge-case | Hypothetical troubleshooting |
|---|---:|---:|---:|
| Training | 387 | 134 | 294 |
| Synthetic development | 83 | 28 | 64 |
| Synthetic test | 83 | 29 | 63 |

Repository query counts:

| Partition | HTTPX | FastAPI | Requests |
|---|---:|---:|---:|
| Training | 292 | 244 | 279 |
| Synthetic development | 63 | 52 | 60 |
| Synthetic test | 63 | 53 | 59 |

The roughly 70/15/15 split is fixed at seed 42 without using model performance.
Compute connected components of existing source/implementation-AST clone IDs
across **all** 782 candidates, globally across repositories; also join targets
whose normalized exact query text matches (NFKC, casefold, whitespace collapse).
No-query bank entries can bridge components. Greedy assignment balances query
counts and repository×query-type strata, with seeded SHA tie order. All target
queries and their clone-connected components stay in one partition. Exact text,
query IDs, target IDs, raw vectors and the original frozen bundle are unchanged.

These clone groups are existing syntactic proxies, not exhaustive semantic clone
annotations. Near-paraphrase/template reuse is not fully eliminated. The bank is
unchanged: all 782 vectors remain available, including held-out vectors as possible
**negatives** during training. Thus this is unseen **positive association** testing
in familiar repositories, not an unseen-repository or unseen-candidate-vector test.

Split files:
`data/synthetic_splits/group_holdout_v1/{split.json,manifest.json}`.
Split SHA256: `8a0be5b431b90d1ec7b90352134358c57ca384b65349202bf66bceaa62c08835`.
The loader verifies the hash, original bundle identity, deterministic assignment
and leakage constraints. Do not change the split after inspecting test results.

## One prespecified training run

Frozen pinned Qwen3, original instruction/format, last-attended-token pooling,
1,024-token maximum, BF16 encoder, FP32 affine 1024→256 projection and L2 output.
Original InfoNCE only, temperature 0.07, unchanged repository/direct-clone masks.
Start from **exact original epoch_0000**, not a previously trained model.
AdamW lr=0.001, weight_decay=0.0001, batch=8, clipping=1.0, seed=42, ten epochs.
No LoRA, hybrid term, new queries, dependency installation or code re-embedding.

Only the 815 training IDs produce gradients. Derive each epoch's order by filtering
the original full-data shuffle trace to those IDs, then repack at batch eight.
Each epoch has 102 batches (last has seven rows), totaling 1,020 optimizer updates.
This differs from the full-data run's 1,460 updates because data is held out.

## Selection and scoring

```text
815 synthetic training queries → projection gradients
                 ↓
175 synthetic development queries → checkpoint MRR selection, epochs 0–10
                 ↓
Freeze selected checkpoint (strict improvement; earliest tie including epoch zero)
                 ↓
175 synthetic test queries → ONE evaluation after selection
                 ↓
16 existing real development issues → ONE post-selection diagnostic
```

The real 16 issues do not choose this experiment's checkpoint or update weights.
Their final result is already-familiar development evidence, not a new blind test.
No Rich or familiar-evaluation issue group is loaded/scored.
All retrieval is unmasked exact-target ranking in the original complete repository
banks. Clone exclusions are training-only. Global target indices remain unchanged
when query views are formed.

This run cannot be interpreted as a clean comparison of generated sentence styles:
it changes which data is trained on and how the checkpoint is selected, deliberately
to test generalization. Old full-data results are contextual, not uncontaminated
holdout baselines. A later wording experiment would need its own matched controls.

## Transfer locally

Run from the local checkout where `ssh matrics` works:

```bash
cd /srv/Developer_agent
rsync -av \
  synthetic_retrieval_v1/training/synthetic_holdout.py \
  synthetic_retrieval_v1/training/train_synthetic_holdout.py \
  synthetic_retrieval_v1/training/run_synthetic_holdout.sbatch \
  synthetic_retrieval_v1/training/SYNTHETIC_HOLDOUT.md \
  matrics:/scratch/amousavi/google/Training/synthetic_retrieval_v1/training/

rsync -av \
  synthetic_retrieval_v1/data/synthetic_splits/ \
  matrics:/scratch/amousavi/google/Training/synthetic_retrieval_v1/data/synthetic_splits/
```

These are new split files and runner components, not edits to training.jsonl or
its manifest. Do not replace the whole training directory or the server's repaired
checkpoint module. Reuse the original `.venv-retrieval`, not the LoRA clone.

## Server dry run

```bash
cd /scratch/amousavi/google/Training
bash synthetic_retrieval_v1/training/run_synthetic_holdout.sbatch --dry-run
```

Expected: 815/175/175 queries, 782 candidates, 102 batches/epoch, exact original
initialization, synthetic-dev selection, one post-selection test, no model loading
or output directory creation. Dependencies and shared evaluation helpers already
exist from prior runs. Runtime enforces the original Torch/Transformers versions.

After it passes, submit one job:

```bash
mkdir -p synthetic_retrieval_v1/results/training_logs
sbatch synthetic_retrieval_v1/training/run_synthetic_holdout.sbatch
```

Log: `synthetic_retrieval_v1/results/training_logs/synthetic-holdout-JOB_ID.log`.
Output: `synthetic_retrieval_v1/results/synthetic_holdout_training/holdout_JOB_ID_TIMESTAMP_PID/`.
The user submitted job 638781; it completed. No additional job was submitted by the assistant.

## Outputs and interpretation

- run.json: configuration, input/source/split hashes, selection/test protocol.
- split_summary.json / batch_schedule.json: exact cohort and gradient-use schedule.
- steps.jsonl: training query IDs, original InfoNCE loss and preclip gradient norm.
- train_epoch_XXXX.json / synthetic_dev_epoch_XXXX.json / epochs.jsonl: training
  and development retrieval curves and per-query scores/margins by type/repository.
- epoch_XXXX/, best.json: projection checkpoints and synthetic-dev selection.
- selection_frozen.json: selected checkpoint fixed before any test/real score.
- synthetic_test_once.json: all 175 held-out query results, Hit@1/5/10, MRR,
  median rank, margins and repository/type breakdowns.
- real_development_diagnostic_once.json: original all-16 and mapped-only metrics,
  per-issue ranks, same label/denominator conventions.
- comparison.json / report.md / summary.json: selected training/dev/test and
  real-development results, limitations and completed steps.

If training fit is strong but synthetic-test retrieval is weak, memorization,
unseen-function difficulty, optimization and code geometry remain candidates.
If synthetic test is strong but real-issue retrieval is weak, distribution/input,
labels or repository-version difficulty become stronger explanations. Neither
outcome uniquely diagnoses sentence wording. The synthetic labels remain
provisional automatic acceptances. Do not tune on the held-out synthetic test
or reuse the previously inspected Rich group as a pristine benchmark. No new
query generator, loss/capacity change or follow-up run is launched automatically.
