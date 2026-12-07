# HTTPX repository holdout: training runner ready, not launched

This controlled experiment distinguishes difficulty on new functions in familiar repositories from transfer to a new repository with a related HTTP domain. It does not alone isolate repository topic, code geometry, synthetic-query quality or optimizer/capacity effects. No new model training has been performed during setup, and the running 129-task agent evaluation is unchanged.

## Fixed protocol

| Partition | Queries | Role |
|---|---:|---|
| FastAPI + Requests train | 523 | Optimizer updates |
| FastAPI + Requests synthetic_dev | 112 | Checkpoint selection only |
| FastAPI + Requests familiar_function_test | 112 | Score once after selection |
| HTTPX repository test | 418 | Score once after selection |

Start with the **exact original epoch_0000 random projection**, verified by immutable manifest/weight hashes. Epoch-4 and other trained heads are rejected because they were trained on HTTPX. Qwen3-Embedding-0.6B remains frozen, using revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, saved instruction, last-token pooling, 1,024 maximum tokens and BF16. The only trainable parameters are the existing 1,024→256 affine layer (262,400 parameters).

Ten epochs, batch 8, AdamW learning rate 0.001, weight decay 0.0001, clipping 1.0, InfoNCE temperature 0.07 and seed 42 match the original protocol. Each original epoch order is filtered to the 523 allowed IDs and repacked: **66 batches/epoch, 660 updates**. This is a fixed protocol, not a hyperparameter search.

The loss physically contains only **466 familiar-repository vectors**, with unchanged values. It maps original global target indices into the smaller bank. HTTPX vectors cannot appear as optimizer positives or negatives; attempts to use them raise an error. Original repository/direct-clone masks remain intact, positives are retained and all training queries have negatives. The full 782 catalog remains available for scoring, using the unchanged bank within each query's repository (FastAPI 231, Requests 235, HTTPX 316), with no label-dependent clone masking for retrieval.

Train/development are scored each epoch, including epoch zero. Selection is synthetic development exact-target MRR, earliest epoch on ties. A selection marker and checkpoint hashes are frozen before either test group is scored. Both tests are evaluated once afterward. No real-issue or Rich data is loaded. Candidate-bank and query-type difficulty differences remain; inspect per-query and type/repository breakdowns before attributing a gap to topic alone. Familiar held-out vectors may be negatives during training; that test measures unseen positive associations in a known catalog.

## Implementation and checks

- `train_httpx_holdout.py`: preflight, physically scoped loss, fixed schedule, selection/test gating and reports.
- `httpx_holdout.py`: fixed split construction and validation.
- `httpx_checkpoint.py`: separately versioned copy of the previously tested portable saver. It preserves no-overwrite protection, reserves an exclusive directory where native no-replace rename is unsupported, writes the integrity manifest last and verifies exact restoration. The existing checkpoint module used by the active evaluation is not edited.
- `run_httpx_holdout.sbatch` / `submit_httpx_holdout.sh`: server setup, unique output directories and job logs; no training allowed on a login node.

Eleven trainer tests pass, covering actual initialization, global/local label mapping, HTTPX rejection, loss/gradient equivalence on random test tensors, train-only batches, one-time test scoring, checkpoint tampering and portable-save fallback. No pretrained encoder or real dataset training is executed by the tests. Seven split tests previously passed. Local dry-run passes with **encoder_loaded=false, queries_scored=false, optimizer_steps=0, output_created=false**. Both shell scripts pass `bash -n`.

## Transfer to your server — commands for you, not executed automatically

From the local project root, transfer only the new runner files and prepared split. Original frozen dataset, Qwen cache and original training-run artifacts already exist on the server from earlier steps.

```bash
rsync -av --relative \
  synthetic_retrieval_v1/training/train_httpx_holdout.py \
  synthetic_retrieval_v1/training/httpx_holdout.py \
  synthetic_retrieval_v1/training/httpx_checkpoint.py \
  synthetic_retrieval_v1/training/run_httpx_holdout.sbatch \
  synthetic_retrieval_v1/training/submit_httpx_holdout.sh \
  synthetic_retrieval_v1/training/HTTPX_HOLDOUT.md \
  synthetic_retrieval_v1/data/synthetic_splits/httpx_repository_holdout_v1/ \
  matrics:/scratch/amousavi/google/Training/
```

Dependencies already transferred in earlier experiments: training `dataset.py`, `synthetic_holdout.py`, `model.py`, `loss.py`, `tokenization.py`, `diagnose_training.py`, `checkpoint.py`, `freeze_dataset.py`, `trainer.py`, `evaluate.py`, `validation.py` and their existing package dependencies. Preserve the original environment and data; do not overwrite these shared modules merely to run this experiment. The real checked loader and complete dependency path are exercised by the server dry-run. No SSH connection or transfer was made during local preparation.

On the server:

```bash
cd /scratch/amousavi/google/Training
bash synthetic_retrieval_v1/training/submit_httpx_holdout.sh --dry-run
```

The dry-run should report 523/112/112/418 queries, 466 optimizer candidates, zero HTTPX optimizer candidates and 660 planned steps. It uses the existing `.venv-retrieval`, not the LoRA environment. Actual training additionally requires the original pinned torch/transformers/numpy versions; mismatch fails rather than silently changing the experiment.

Only after reviewing that output, launch:

```bash
bash synthetic_retrieval_v1/training/submit_httpx_holdout.sh
```

This command has **not** been executed during preparation. The wrapper creates the Slurm log directory before submission. The output directory is unique per job/time/PID and never overwrites another run. No checkpoints are resumable optimizer states; do not silently restart a partial run in the same directory.

Logs:

```text
/scratch/amousavi/google/Training/synthetic_retrieval_v1/results/training_logs/httpx-holdout-<jobid>.log
```

Results:

```text
synthetic_retrieval_v1/results/httpx_holdout_training/httpx_<jobid>_<timestamp>_<pid>/
├── run.json
├── batch_schedule.json
├── steps.jsonl
├── epochs.jsonl
├── epoch_0000/ ... epoch_0010/
├── train_epoch_0000.json ... train_epoch_0010.json
├── synthetic_dev_epoch_0000.json ... synthetic_dev_epoch_0010.json
├── best.json
├── selection_frozen.json
├── familiar_function_test_once.json
├── httpx_repository_test_once.json
├── comparison.json
├── summary.json
├── report.md
└── sources/
```

The first question is whether it can fit its training examples and generalize to held-out familiar functions. Then compare HTTPX against that familiar-function result with per-type breakdowns and candidate-count caveats. This is a new experiment; it must not replace earlier full-data or Rich evaluation results.
