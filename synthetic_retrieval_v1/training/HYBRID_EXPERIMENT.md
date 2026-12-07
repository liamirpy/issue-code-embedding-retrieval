# One controlled InfoNCE + hard-negative experiment

Status: completed server job **638662**, followed by saved-artifact audit.
See the [completed analysis](../results/hybrid_analysis/job638662_v1/report.md).
Do not resubmit this experiment; the launch procedure below is retained for reproducibility.

At matched epoch ten, hybrid synthetic MRR is 0.353624 versus InfoNCE 0.208807,
and Hit@1 is 21.37% versus 9.61%. Under the prespecified development-MRR selection,
hybrid epoch one scores 0.256941 versus selected InfoNCE 0.284441. Synthetic gains
did not improve the selection criterion. No further parameter search was launched.

## Prespecified protocol

Architecture, pinned Qwen revision, instruction, last-attended-token pooling,
1024-token limit and frozen code vectors are unchanged. Only the 262,400 affine
projection parameters update. Restore the exact original `epoch_0000` payload;
never initialize from an already trained head. Original sample order and all
1,460 batches must match the InfoNCE trace.

- Dataset: 1,165 synthetic rows, 642 assigned targets, 782 fixed candidates.
- Optimizer: AdamW, lr 0.001, weight decay 0.0001, batch size 8, clip 1.0, seed 42.
- Budget: exactly ten epochs; evaluate epoch zero and every trained epoch.
- Total loss: original repository/clone-masked InfoNCE at temperature 0.07,
  plus **lambda 1.0** times hard-negative logistic loss at **ranking temperature 0.01**.
- Ranking term: `softplus((negative_cosine - positive_cosine) / 0.01)`.
- No fixed cosine margin, additional relevance exclusions, extra model or tuning.

Ranking temperature 0.01 is a prespecified scale to emphasize small cosine gaps;
it was not chosen through a performance search and is not claimed optimal.
InfoNCE is called through the unchanged original implementation. The added term
uses its exact candidate mask with the assigned positive explicitly removed.
Select the maximum float32 normalized cosine; ties use lexical function ID then
inventory ID. Official retrieval remains the unchanged unmasked float64 ranking.
Training masking/rounding can make its selected negative different from the
unmasked evaluation competitor. Unknown alternative positives remain possible.
The new term reweights existing InfoNCE comparisons; it is not new supervision.

## Gradient sanity and stopping

Before the first actual optimizer step, measure both components' projection
parameter gradient norms. Stop and report if either is nonfinite or below 1e-12,
or if weighted ranking / InfoNCE norm falls outside [1e-4, 1e4]. These broad
prespecified gates detect absent or extreme-scale contributions; they do not
prove an optimal balance. No lambda or temperature adjustment follows failure.
After passing, log both norms, their ratio and gradient cosine on every minibatch,
plus combined gradient norm before clipping. Nonfinite gradients always stop.

A local read-only cached-20 check at the original random head passed: InfoNCE
norm 4.177605, ranking norm 62.012308, ratio **14.843985**. Thus the ranking term
can dominate the unclipped gradient; it is not a small perturbation. No update was
made during this check. It does not replace the first actual full-data batch gate.
Protocol, local gradient record and dry-run hashes are under
`results/hybrid_preparation/v1/`.

## Transfer and dry run

Locally, where `ssh matrics` works:

```bash
cd /srv/Developer_agent
rsync -av \
  synthetic_retrieval_v1/training/hard_negative_loss.py \
  synthetic_retrieval_v1/training/full_hybrid.py \
  synthetic_retrieval_v1/training/run_full_hybrid.sbatch \
  synthetic_retrieval_v1/training/HYBRID_EXPERIMENT.md \
  matrics:/scratch/amousavi/google/Training/synthetic_retrieval_v1/training/
```

Only transfer the named files. Existing server helpers and its repaired portable
checkpoint module are retained. On the server:

```bash
cd /scratch/amousavi/google/Training
bash synthetic_retrieval_v1/training/run_full_hybrid.sbatch --dry-run
```

Expected: correct data counts, original epoch-zero initialization, ten epochs,
lambda=1, ranking_temperature=0.01, no encoder loading or output creation.
The dry run verifies hashes and input identities; the actual-data gradient gate
runs on the GPU before the first optimizer step.

After that passes, submit **one** job:

```bash
mkdir -p synthetic_retrieval_v1/results/training_logs
sbatch synthetic_retrieval_v1/training/run_full_hybrid.sbatch
```

Logs: `synthetic_retrieval_v1/results/training_logs/hybrid-JOB_ID.log`.
Fresh results: `synthetic_retrieval_v1/results/hybrid_training/hybrid_JOB_ID_TIMESTAMP_PID/`.
Slurm continues after disconnection. No auto-requeue or parameter search occurs.

## Results and scientific interpretation

- `run.json`: configuration, fixed protocol, source/input hashes, initialization identity.
- `first_batch_gradient_sanity.json`: numerical gate measurements before any update.
- `steps.jsonl`: each component and total loss, per-component projection gradient
  norms/ratio/cosine, unclipped total norm, selected negative IDs, cosine gaps and
  positive-negative code similarities for every actual training minibatch.
- `component_epochs.json`: query-weighted losses and gradient summaries; gap
  quantiles; selected hard-negative frequencies above 0.99, 0.999 and 0.9999.
- `training_epoch_XXXX.json`: all query ranks, target/competitor scores, margins,
  repository/type breakdowns, Hit@1/5/10, MRR and median ranks.
- `validation_epoch_XXXX.json`: all 16 issue ranks, Hit@k, all-issue/covered MRR.
- `epoch_XXXX/`, `best.json`, `summary.json`: separate immutable checkpoints and
  selection by development MRR; retain earliest tie including epoch zero.
- `comparison.json`, `report.md`: original selected InfoNCE, selected alignment
  and hybrid results, plus full trajectory and interpretation.
- `matched_epochs.json`: equal-epoch InfoNCE/hybrid comparisons and changes in
  target rank, top-1 identity and rank-1 correctness, especially epoch ten.
- `neighbor_analysis.json`: selected/epoch-ten performance and signed margins in
  fixed-code nearest-neighbor similarity strata. These descriptive associations
  do not establish causal effects; targets repeat and difficulty varies.

Reuse the original reference runs; do not retrain InfoNCE or alignment. The full
Qwen encoder is frozen in eval mode, retaining original live minibatch contexts.
Only projection parameters enter the optimizer; bank vectors are copied/detached.
No complete context-compatible feature cache is available to substitute here.

One validation issue has no mapped positive and remains in the all-16 denominator;
covered MRR remains separate. The three related Requests issues and small repeatedly
used development set limit checkpoint-selection evidence. Per-issue predictions
and the whole trajectory must be reported. Familiar/Rich groups are not loaded,
evaluated or used for tuning. Improved synthetic retrieval is not proof of better
real-bug localization. Report negative outcomes without silently changing settings.
