# Full synthetic cosine alignment versus original InfoNCE

Status: runner prepared and offline checks completed locally. Actual H200 execution and results are pending. No conclusion about full-data alignment performance is available yet.

The task is one controlled 10-epoch run on 1,165 frozen synthetic rows (553 functional, 191 edge-case, 421 hypothetical troubleshooting), 642 assigned targets and 782 candidates. Qwen revision, instruction, pooling, max length, BF16 encoder and float32 262,400-parameter affine head are unchanged. Only the objective changes to mean cosine alignment. Original epoch_0000 supplies the exact random weights: projection payload SHA256 `92f99b5ce54ed6df64ed0d0068942824a39ec0fa6a009ac22b6463681f83038e`.

The original epoch-4 InfoNCE checkpoint is evaluated read-only under the same shared ranking functions. Its training is never repeated. The new run uses AdamW lr=0.001, weight_decay=0.0001, batch_size=8, gradient_clip=1.0, seed=42 and exactly ten epochs. Every batch's query IDs must match the original 1,460 logged batches. Epoch zero is evaluated and eligible, matching the original selection policy. Strict development-MRR improvement replaces the best checkpoint; ties retain the earliest.

The only known local feature cache covers the 20-pair diagnostic with different batch contexts. It is not substituted into full-data training. Without a complete context-compatible verified cache, the runner preserves live frozen Qwen inference in the original training minibatches; evaluation uses the existing live shared functions. This also avoids assuming BF16 features are bit-identical across differently padded batches. No model download is allowed by the launcher.

Only the canonical 16-task development bundle is loaded (13 FastAPI, 3 Requests). Missing mapped positives remain in the all-issue denominator. Familiar and Rich issue contents are not loaded or evaluated. Their earlier results informed this research direction, so they are not untouched tests for future research claims.

## Transfer from the local machine

Run from the local checkout where `ssh matrics` works, not from login02:

```bash
cd /srv/Developer_agent
rsync -av \
  synthetic_retrieval_v1/training/full_alignment.py \
  synthetic_retrieval_v1/training/diagnose_training.py \
  synthetic_retrieval_v1/training/run_full_alignment.sbatch \
  synthetic_retrieval_v1/training/FULL_ALIGNMENT.md \
  matrics:/scratch/amousavi/google/Training/synthetic_retrieval_v1/training/
```

Transfer these named files rather than replacing the entire training directory: the server's checkpoint module has the filesystem compatibility repair already verified there. This change does not require replacing that module.

## Verify on the server before submission

```bash
cd /scratch/amousavi/google/Training
bash synthetic_retrieval_v1/training/run_full_alignment.sbatch --dry-run
```

Expected: 1,165 rows, 782 candidates, 16 validation issues, exact epoch-zero initialization, no Qwen loading and no output directory created. It validates input payload hashes, original configuration, the full batch trace and baseline provenance. Stop if this fails; do not substitute a different initial checkpoint.

## Launch one job

After the dry run passes:

```bash
mkdir -p synthetic_retrieval_v1/results/training_logs
sbatch synthetic_retrieval_v1/training/run_full_alignment.sbatch
```

Slurm runs after terminal disconnection. Logs:

```bash
tail -f synthetic_retrieval_v1/results/training_logs/alignment-JOB_ID.log
```

Replace `JOB_ID` with the returned job number. Results go to a fresh directory under `synthetic_retrieval_v1/results/full_alignment/alignment_JOB_ID_TIMESTAMP_PID`. No existing run is overwritten; jobs do not requeue automatically. Do not submit a second run for tuning.

## Outputs and interpretation

- `run.json`: exact configuration, initial checkpoint hashes, original input hashes and source hashes; running/failed/complete status.
- `steps.jsonl`: actual batch IDs, loss and gradient norms for all 1,460 updates.
- `epochs.jsonl`: per-epoch objective loss, synthetic overall/type/repository metrics, development metrics and stability.
- `training_epoch_XXXX.json`: all 1,165 ranks, target scores, best competitor scores/IDs, signed margins, top-10 predictions and margin quantiles by type/repository.
- `validation_epoch_XXXX.json`: all 16 issue predictions and metrics.
- `epoch_XXXX/`: separate compatible checkpoints, including untrained epoch zero.
- `best.json`, `summary.json`: selected checkpoint using development MRR only.
- `infonce_selected_training.json`, `infonce_selected_validation.json`, `baseline_reproduction.json`: original head rescored read-only; saved versus recomputed development score.
- `comparison.json`, `report.md`: selected-head comparison, separate objective-specific loss curves, stability and scientific limitations.

Narrow-margin thresholds 1e-6, 1e-5, 1e-4 are descriptive reporting thresholds; they do not alter training or select checkpoints. Stability distinguishes target-rank changes, top-1 changes and rank-1-correctness changes. Each includes a count and rate.

The development set is small, and the three Requests issues are related. Single-seed improvements and checkpoint selection across 11 epochs are uncertain; report the entire trajectory. Do not infer a generalization benefit from synthetic fitting alone. No LoRA, MLP, hybrid loss, query regeneration, final-group evaluation or additional run is launched by this script.
