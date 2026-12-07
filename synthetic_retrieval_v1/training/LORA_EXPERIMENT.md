# Controlled Qwen3 q/v LoRA + original InfoNCE

Status: GPU sanity and the fixed ten-epoch run completed (jobs 638740 / 638741).
The report-only error was repaired without retraining. See the
[completed analysis](../results/lora_analysis/job638741_v1/report.md).
The setup and repair procedures below are historical reproducibility instructions;
**do not resubmit training or rerun the completed report repair**.

At equal epoch ten, LoRA synthetic MRR is 0.273692 versus frozen InfoNCE 0.208807.
Selected development MRR is lower: 0.213374 (epoch two) versus 0.284441 (epoch four).
This configuration improves training fit, without a demonstrated development benefit.

## Fixed experiment

Base model: Qwen/Qwen3-Embedding-0.6B, revision
`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`. Keep original instruction, formatting,
1,024-token limit, last-attended-token pooling, BF16 base and existing FP32 affine
1024→256 head with L2 normalization. Only q_proj/v_proj LoRA and projection update.

LoRA rank=8, alpha=16, dropout=0, bias=none; ordinary PEFT initialization, no DoRA
or rsLoRA. Enumerate real attention module names/shapes before injection. Require
exactly q/v in every layer, reject unexpected names/types, verify attached adapter
count and audit every trainable name. Actual full-model trainable counts are
reported by the GPU sanity job; do not confuse tiny-test counts with them.

Original RepositoryInfoNCELoss only, temperature=0.07 and unchanged repository /
direct-clone masks. No alignment or hard-negative term. No model additions.
Dataset: the same 1,165 queries, 642 assigned targets, 782 candidates. No generation,
filtering or relabeling. Real issues never enter gradient training.

Optimizer groups: adapter lr=0.0002, projection lr=0.001; AdamW weight_decay=0.0001,
constant schedule, batch size 8, global clipping 1.0, seed 42, exactly ten epochs.
Restore original epoch_0000 projection, never a trained head. Verify all original
1,460 batch IDs. No accumulation, feature-cache training or gradient checkpointing.
An engineering/memory failure stops rather than silently changing these settings.

## Why a separate wrapper and environment

The baseline wrapper uses no_grad for its frozen encoder. `lora_model.py` uses
live gradient-enabled Qwen forwards while reusing the baseline's pooling and affine
implementation. Base weights remain frozen and in eval mode, preserving baseline
backbone dropout behavior; eval mode does not disable autograd. Adapters and head
are FP32. The pinned PEFT behavior is documented in the
[official LoRA reference](https://huggingface.co/docs/peft/v0.21.0/package_reference/lora)
and [PEFT model reference](https://huggingface.co/docs/peft/package_reference/peft_model).

Clone the original Conda environment rather than adding dependencies to it.
Only the additional pinned PEFT/Accelerate/psutil packages are installed in that
clone, with --no-deps to prevent implicit Torch/Transformers upgrades. Actual
GPU execution refuses Torch/Transformers versions different from the original
run. environment.json records all installed distribution versions without private
package-source URLs. The existing model cache is shared read-only/offline.

## Local verification already completed

Real PEFT 0.21.0 and a small randomly initialized Qwen3 model test FP32 and
BF16-base / FP32-adapter paths, strict targeting, normalized last-token output,
base and code freezing, adapter/projection gradients, one temporary step,
checkpoint round trip, overwrite refusal and corrupt/nonfinite checkpoint refusal.
These are offline implementation checks, not evaluation on actual bug reports.
No pretrained model is downloaded by them. The real 0.6B model still needs the
GPU sanity below.

A's initial gradient can be zero because ordinary LoRA initializes B to zero.
Sanity requires finite nonzero aggregate B and projection gradients initially,
then finite nonzero A/B/projection gradients after one temporary optimizer step.

## 1. Transfer named files locally

Run on the local machine where ssh matrics works:

```bash
cd /srv/Developer_agent
rsync -av \
  synthetic_retrieval_v1/training/lora_model.py \
  synthetic_retrieval_v1/training/lora_checkpoint.py \
  synthetic_retrieval_v1/training/lora_sanity.py \
  synthetic_retrieval_v1/training/full_lora.py \
  synthetic_retrieval_v1/training/run_full_lora.sbatch \
  synthetic_retrieval_v1/training/requirements-lora.txt \
  synthetic_retrieval_v1/training/LORA_EXPERIMENT.md \
  matrics:/scratch/amousavi/google/Training/synthetic_retrieval_v1/training/
```

Do not replace the whole training directory or the server's repaired checkpoint
module. Existing shared dataset/evaluation helpers are reused unchanged.

## 2. Clone the environment on the server

```bash
source /users/amousavi/miniconda3/etc/profile.d/conda.sh
conda create --yes \
  --prefix /scratch/amousavi/google/Training/.venv-retrieval-lora \
  --clone /scratch/amousavi/google/Training/.venv-retrieval
```

If that destination already exists, inspect it rather than overwriting it.
Then install only the listed additions into the clone:

```bash
cd /scratch/amousavi/google/Training
PYTHONNOUSERSITE=1 /scratch/amousavi/google/Training/.venv-retrieval-lora/bin/python \
  -m pip install --no-deps -r synthetic_retrieval_v1/training/requirements-lora.txt
bash synthetic_retrieval_v1/training/run_full_lora.sbatch --dry-run
```

The dry run verifies data, labels, original initialization/reference and dependency
imports. It loads no Qwen weights, attaches no adapters and creates no run directory.
Actual module names/counts cannot be certified by a dry run.

## 3. Real-model sanity on an allocated GPU

After dry-run success:

```bash
mkdir -p synthetic_retrieval_v1/results/training_logs
sbatch synthetic_retrieval_v1/training/run_full_lora.sbatch --sanity-only
```

This loads the pinned base/tokenizer and exact original head, audits trainables,
and uses only the first original synthetic minibatch. One temporary actual-group
AdamW update verifies base/code immutability and gradients; a second backward
checks A gradients without another optimizer update. Checkpoints containing both
adapters and head are saved/restored through a temporary exclusive directory.
Then all initial trainables and CPU/CUDA RNG states are restored and that optimizer
is discarded. The result is sanity_passed, with zero full-training optimizer steps.
Any critical mismatch stops. This is not a short hyperparameter trial.

Send sanity.json / log output for review before submitting the full run.

## 4. One full training job

Only after real-model sanity passes:

```bash
sbatch synthetic_retrieval_v1/training/run_full_lora.sbatch
```

The mandatory sanity is repeated in-process to validate that exact loaded model,
then fully reset before epoch zero and a fresh optimizer. It does not add a
persistent training step or change batch order. No cached embeddings are used.

Logs: `synthetic_retrieval_v1/results/training_logs/lora-JOB_ID.log`.
Fresh outputs: `synthetic_retrieval_v1/results/lora_training/lora_JOB_ID_TIMESTAMP_PID/`.
Jobs continue after disconnect and do not auto-requeue. Neither sanity nor full
job has been submitted by the assistant.

## Evaluation, artifacts and limits

Evaluate epochs 0–10 with the existing unmasked scoring functions. Save every
synthetic query's rank, target/competitor scores and margins; report Hit@1/5/10,
MRR, median rank, mean target cosine, repository/type breakdowns and nearest-code
similarity strata (including >0.9999). These strata include potential clones and
repeated targets; differences are descriptive, not causal.

Real validation is the same 16 issues, one unmapped issue retained with zero in
all-issue metrics; covered-only MRR remains separate. Select all-16 MRR with strict
improvement, earliest tie including epoch zero. Store every issue rank/Hit@k.
Three Requests cases are related, the set is small and repeatedly examined, and
labels are approximate reference-edit mappings. No strong significance or repaired-
bug claims follow from a small gain. Familiar/Rich groups are never loaded/scored.

- run.json / environment.json: protocol, runtime versions, exact trainable audit,
  input/source hashes and optimizer configuration.
- sanity.json: gradient groups, base hash, code immutability, initial zero-adapter
  output identity, checkpoint restoration and exact reset.
- steps.jsonl: InfoNCE loss, adapter-A/B/projection gradient norms, combined norm,
  actual learning rates, original sample IDs and compute wall time.
- epochs.jsonl / training_epoch_XXXX.json / validation_epoch_XXXX.json: all metrics,
  labels/ranks, score margins and trajectory.
- epoch_XXXX/: trainable.safetensors contains BOTH adapters and projection;
  manifest records revision/config/shapes/hashes. This is deliberately a different
  kind from projection-only checkpoints. It requires the matching LoRA wrapper.
  Exclusive directory/file creation refuses overwrite; manifest is written last.
- best.json / summary.json: prespecified selection and completed steps.
- comparison.json / matched_epochs.json / selected_validation_changes.json:
  selected-head baseline comparison, equal-epoch comparisons (including epoch ten),
  close-neighbor/type/repository results and rank/top-1/correctness stability.
- cost.json: loading/sanity time, loop time, training-step compute time, GPU peak
  allocated/reserved bytes and GPU type. Parameter count is in provenance/audit.
  Original total wall time has different scope (no per-epoch synthetic evaluation);
  original peak memory was not recorded. No historical memory number is invented.

At completion, frozen base parameters are hashed again and original input hashes
rechecked. Interpret fit, transfer, crowded-code discrimination, stability and
possible overfitting separately. No LoRA+hybrid, rank/alpha/LR search, data changes
or further experiment runs automatically. Report negative/inconclusive outcomes.

## Report-only recovery for job 638741

The full pinned-model sanity passed (1,146,880 adapter parameters + 262,400
projection parameters; 595,776,512 frozen base parameters). Training then completed
all ten epochs, but report assembly failed on an optional diagnosis-module import.
Do **not** resubmit training to fix this error.

`full_lora.py` now contains the small reporting helper directly. The exact original
training source was preserved locally under
`results/lora_preparation/v1/full_lora_training_original.py` (SHA256
`a34cf5a2f314069a1119ba5815a5d58335e76cb9f2e47d568635d67678ddcb9a`).

Transfer only these repair files from the local machine:

```bash
cd /srv/Developer_agent
rsync -av \
  synthetic_retrieval_v1/training/full_lora.py \
  synthetic_retrieval_v1/training/finalize_lora_report.py \
  matrics:/scratch/amousavi/google/Training/synthetic_retrieval_v1/training/
```

On the server, run this CPU-only command without a GPU allocation:

```bash
cd /scratch/amousavi/google/Training
PYTHONNOUSERSITE=1 /scratch/amousavi/google/Training/.venv-retrieval-lora/bin/python \
  -B -m synthetic_retrieval_v1.training.finalize_lora_report --job-id 638741
```

It finds exactly one matching run, checks the known report-only failure, original
training-source hash, all 1,460 batches and all eleven adapter/projection checkpoint
payloads, original input hashes and validation selection. It then writes a new
`report_repair_v1/` containing report, comparisons, matched-epoch results, completion
summary and integrity hashes. Existing run.json remains the original failure
record; use report_repair_v1/summary.json for recovered reporting completion.
No checkpoint, saved prediction or original run record is overwritten. The
finalizer rejects an existing repair directory rather than overwriting it.
