# Completed full-data objective diagnosis

Current report: [complete job638631 diagnosis](../results/full_alignment_diagnostics/job638631_complete_v2/report.md).
Figures, all-epoch type/repository breakdowns, paired score/rank comparisons,
per-issue validation influence, synthetic ranking stability and eighteen
provisional source reviews are beside that report.

The earlier `job638631_v1` report is a historical partial analysis, superseded by
`job638631_complete_v2`. No original training/evaluation artifacts were deleted.

## Evidence and outcome

Read-only server job 638636 recovered all eleven original InfoNCE checkpoints'
synthetic predictions. It performed no optimization and loaded no real issue
groups. Local analysis performed no encoder inference. Recovered epoch-4 scores
and ranks match the original saved predictions exactly; original epoch-zero ranks
also match alignment. Original input and checkpoint hashes were checked unchanged.

At matched epoch 10, synthetic MRR is 0.208807 for InfoNCE and 0.131941 for
alignment. InfoNCE leads MRR and Hit@1 at every trained epoch 1–10. Alignment
increases target cosine for all 1,165 queries, but at epoch 10 makes 748 target
ranks worse than InfoNCE, versus 374 improved and 43 unchanged. Higher target
similarity does not ensure exact-function discrimination in this crowded bank.
Both curves fluctuate; alignment's synthetic fit was still improving at the end.
Development selection is concentrated in a few issues and remains uncertain.
The report recommends a ranking-aware/hybrid hypothesis with feasible margins,
while distinguishing it from duration, supervision ambiguity and validation
limitations. No new loss or experiment was implemented or launched.

## Reproduce the complete numerical analysis

```bash
.venv-baseline/bin/python -B -m synthetic_retrieval_v1.training.diagnose_full_alignment \
  --run-dir synthetic_retrieval_v1/results/full_alignment/alignment_638631_20261025T163819710108798_78088 \
  --original-run /home/amir/retrieval_training_backup/slurm_637294_20261024T193932372128501_84950_17145 \
  --train-bundle synthetic_retrieval_v1/data/training_sets/full_inventory_v1_recovered_frozen \
  --infonce-predictions synthetic_retrieval_v1/results/infonce_history/history_638636_20261025T170413868224821_78794 \
  --output-dir /tmp/fresh_complete_alignment_diagnosis
```

The output must be fresh. This command consumes existing predictions, verifies
inputs and computes new summaries; it does not perform semantic review. Report
assembly, plotting and source-review snapshots are stored beside the final report.
New source-based relevance judgments are provisional assistant assessments, not
independent human confirmations. The examples were deliberately selected for
inspection and do not estimate dataset-wide ambiguity rates.

`score_infonce_history.py` and `run_infonce_history.sbatch` preserve the read-only
recovery procedure for reproducibility. That job has already completed; do not
submit it again for this diagnosis. The familiar and Rich issue groups were not
used or scored. They were previously examined and are not untouched future tests.
