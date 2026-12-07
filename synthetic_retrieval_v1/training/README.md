# Projection retrieval training

This folder contains the query model, frozen dataset loader, tokenizer/batch preparer, InfoNCE objective, optimizer loop, held-out validation, projection checkpoint tools and Slurm launchers for the synthetic retrieval experiment. The completed training export and fixed validation bundle are prepared and hash-checked. These components have offline checks; no pretrained model has been scored or fitted. Follow [SERVER_SETUP.md](SERVER_SETUP.md) to copy the inputs, prepare a separate GPU environment, pin/cache Qwen and submit the first server check.

```text
Task instruction + query text
    → Frozen Qwen3-Embedding-0.6B
    → Last non-padding token representation: 1024D
    → Trainable linear projection: 1024 → 256, with bias
    → L2-normalized float32 vector
```

[model.py](model.py) implements `ProjectionQueryEncoder`, `format_queries` and `last_token_pool`. Query formatting and pooling follow the [official Qwen model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B#usage). The learned projection is our proposed alignment component; Qwen's ability to truncate native embeddings does not align them with the competition's vectors automatically.

## What learns

All backbone parameters have gradients disabled and stay in evaluation mode, including after `model.train()`. The encoder forward pass runs under `torch.no_grad()`. Only the projection is intended for the optimizer: **262400 parameters** (1024 × 256 weights plus 256 biases). Existing function vectors remain external, fixed training targets; they are not parameters of this model.

The projected vector is normalized, and the retrieval loss compares it with normalized target vectors. The linear layer can learn a new coordinate mapping; changing dimensionality alone would not establish text/code compatibility. Training success and generalization remain unmeasured.

The helper supports left/right padding and finds the last attended position for each row. Empty/all-padding inputs, invalid masks and nonfinite/zero projected outputs fail explicitly. The head is initialized in float32 and accepts features from a BF16/FP16 backbone. Device placement is explicit; importing the module selects no GPU and loads no weights.

## Loading and inputs

`ProjectionQueryEncoder.from_pretrained(revision=...)` requires a full immutable 40-character Hugging Face checkpoint commit. It defaults to `local_files_only=True` and CPU placement, with safe-tensor weights and remote model code disabled. Missing cached weights fail rather than silently downloading. Set `local_files_only=False` only when intentionally downloading on the training server. Actual checkpoint loading has not yet been tested with pretrained weights.

The wrapper accepts tokenized `input_ids` and `attention_mask`. `format_queries` applies the same fixed task instruction and `Instruct: …\nQuery:…` structure to synthetic queries and later issue text. It preserves the original query content. [tokenization.py](tokenization.py) now implements explicit tokenizer loading and batch preparation with the same format; the model itself loads no tokenizer automatically.

The trainer uses `model.trainable_parameters()` to select the projection. Saving the wrapper's complete `state_dict()` would also include frozen Qwen weights. [checkpoint.py](checkpoint.py) instead saves only the projection, together with the pinned backbone identity and run/tokenization/data provenance.

## Frozen dataset loader

```text
Completed, unlocked generation batch
    → Verify pinned inventory, compact export and NPZ hashes
    → Copy inputs into a new portable bundle
    → Validate every query/target association and candidate vector
    → Atomically publish the bundle, refusing an existing destination
    → Load original query text + target index + normalized 256D vector
```

[freeze_dataset.py](freeze_dataset.py) prepares the bundle. It acquires the existing runner lock without creating or editing that lock, requires `status: complete`, and checks that all planned jobs are terminal. A completed batch may contain errors or rejections; only the existing accepted, deduplicated `training.jsonl` rows become query examples. There is no retry or re-generation here. Linux `flock` and `renameat2(RENAME_NOREPLACE)` protect against concurrent generation and destination replacement. Unsupported publication fails without an overwrite fallback.

The helper copies the full frozen eligible inventory and its three referenced training-repository NPZ files, including candidates without accepted queries. It also saves the compact export and source export/batch/progress manifests. It excludes raw snapshots, graph archives and detailed generation logs; original `run_record` strings remain audit references to the local generation results. The source files are never rewritten. Temporary output is removed if validation fails, and an existing bundle is never overwritten.

**The completed production export is now frozen** at [data/training_sets/full_inventory_v1_frozen](../data/training_sets/full_inventory_v1_frozen). Generation finished all 2346 planned jobs before the copy was made. Freezing preserves `provisional_automatic_acceptances; not human-curated or a verified-bug dataset`. It does not perform semantic or human review. This version freezes the compact export exactly; it does not apply a new curation policy. Inspect the final corpus and its quality limitations before starting training.

From the project root, the command used to create this snapshot was:

```bash
.venv-baseline/bin/python -B -m synthetic_retrieval_v1.training.freeze_dataset \
  --batch-dir synthetic_retrieval_v1/results/generation_batches/full_inventory_v1 \
  --output-dir synthetic_retrieval_v1/data/training_sets/full_inventory_v1_frozen
```

This command refuses a running/incomplete batch and an existing destination. The snapshot above already exists; use its directory for loading and a fresh output name for any different snapshot.

The resulting bundle is self-contained:

```text
full_inventory_v1_frozen/
├── manifest.json           # Bundle file hashes, counts, portable embedding map
├── training.jsonl          # Original compact query/target associations
├── inventory.jsonl         # Every eligible candidate, in fixed index order
├── source_export.json      # Original export policy, counts and hashes
├── source_batch.json       # Original batch plan and pinned input hashes
├── source_progress.json    # Completion evidence captured under the runner lock
└── embeddings/*.npz        # Three original training-repository archives
```

The prepared snapshot contains **1135 synthetic query rows**, associated with **634 distinct functions**. Its candidate bank still includes all **782 eligible functions**, including 148 without retained query supervision. The original three NPZ archives and all compact-export/inventory/source-manifest copies are byte-identical to their completed source artifacts. Both bundle loaders and the local training-input preflight passed; no model/tokenizer assets were loaded.

| Query type | Rows |
|---|---:|
| Functional | 542 |
| Edge-case | 181 |
| Hypothetical troubleshooting | 412 |
| Total | 1135 |

| Repository | Queries | Supervised functions | Candidate functions |
|---|---:|---:|---:|
| HTTPX | 415 | 247 | 316 |
| FastAPI | 330 | 181 | 231 |
| Requests | 390 | 206 | 235 |

The source batch recorded 1308 automatic acceptances. Its fixed text-collision policy held 64 ambiguous groups (173 rows) outside the single-positive training export, leaving 1135 rows. Other terminal outcomes remain in original generation logs and are not converted into training examples. The frozen bundle has **9 files / 10088369 bytes**. Its `manifest.json` SHA256 is `963d2739b694d6ba6e2c690a5d8dabca1a6240d4e4ce8941d20e5911bfe6d18a`.

[dataset.py](dataset.py) implements `FrozenQueryDataset(bundle_dir)`. Loading verifies file hashes and source provenance, then matches each row to its inventory entry: repository, snapshot, commit, function, original embedding path/key, raw vector hash and code-review groups. It rejects unknown query types, blank queries, duplicate sample IDs, normalized query collisions and repositories outside the agreed synthetic pool. Rich is excluded. It does not read real issue reports or create a new split.

NPZ loading disables pickle. Each candidate must be a finite, nonzero float32 vector of shape `(256,)`. SHA256 checks use the original raw bytes **before** normalization. Norms use float64 arithmetic to avoid float32 overflow, and returned vectors are normalized float32. All eligible candidates retain distinct identities; matching-code groups are metadata, not an instruction to merge targets or treat other candidates as negatives.

Example API, once a bundle exists:

```python
from synthetic_retrieval_v1.training.dataset import FrozenQueryDataset
from synthetic_retrieval_v1.training.model import format_queries

dataset = FrozenQueryDataset("synthetic_retrieval_v1/data/training_sets/full_inventory_v1_frozen")
item = dataset[0]
encoder_text = format_queries([item["query"]])  # Only query text goes to Qwen.
label_vector = item["target_vector"]           # Independent float32 (256,) copy.
target = dataset.targets[item["target_index"]] # Immutable identity/provenance.
```

`dataset.samples` contains immutable query records; `dataset.targets` contains immutable candidate identities and clone-review groups. `dataset.candidate_vectors` is a read-only `[candidate_count, 256]` array, in inventory order. Multiple queries for the same inventory entry share one target index. Each indexed item returns a fresh vector copy, so a training collator cannot accidentally modify the fixed bank. The separate batch preparer below handles tokenization and labels; query sampling remains trainer work. The loss defines candidate eligibility.

Copying the **whole bundle directory** to a different server preserves loading without the original project data paths. The code still requires NumPy, and model training will require an appropriate GPU PyTorch environment plus the pinned Qwen weights/tokenizer. Copying this bundle alone does not provide the later validation candidate index, training script or Slurm launcher. Stored hashes check consistency; they are not a signed authenticity guarantee.

## Query tokenization and batching

[tokenization.py](tokenization.py) implements `QueryBatchTokenizer`. It converts dataset rows into CPU tensors while keeping label and audit metadata separate from the encoded text.

```text
Dataset rows: query + target index + sample ID/type
    → Apply the fixed instruction/query format to query text only
    → Measure complete token lengths, including instruction and special tokens
    → Tokenize with right truncation and dynamic left padding
    → Check that actual query content remains
    → Return input IDs, attention masks, target indices and truncation records
    → Trainer moves model inputs to the device
```

`QueryBatchTokenizer.from_pretrained(revision=...)` requires the full 40-character commit SHA for `Qwen/Qwen3-Embedding-0.6B`. It defaults to `local_files_only=True`, requires a fast tokenizer and disables remote model code. The trainer enforces the **same commit SHA for the encoder and tokenizer**. Only an explicit `local_files_only=False` opts into downloading tokenizer assets. The loader does not load model weights. Construction with an injected local tokenizer supports offline software checks; its optional revision is metadata, not proof that the fixture is Qwen's actual tokenizer.

The component owns a deep copy of the tokenizer, sets left padding and right truncation, and requires an existing padding token. It uses the ordinary embedding input format and delegates special-token insertion to the tokenizer. It adds no chat template or manual EOS token. This follows the [official Qwen embedding example](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B#transformers-usage); generic padding and truncation behavior follows the [Transformers tokenizer API](https://huggingface.co/docs/transformers/main_classes/tokenizer).

The initial `max_length` is **1024 tokens**, configurable up to the smaller of the selected model's 32768-token cap and the tokenizer's declared limit. This is a starting experiment setting, not a validated optimum. The limit applies to the complete formatted input, including the instruction and special tokens. Query tails are truncated when needed. Original texts remain in the frozen dataset.

Each batch exposes:

| Field | Shape/type | Purpose |
|---|---|---|
| `input_ids` | int64 `[batch, padded_length]` | Token IDs supplied to Qwen |
| `attention_mask` | int64, same shape | 1 for real tokens, 0 for padding |
| `target_indices` | int64 `[batch]` | Correct candidate-bank index for InfoNCE |
| `sample_ids`, `query_types` | Tuples in input order | Join outputs back to original examples |
| `original_lengths` | int64 `[batch]` | Full untruncated token counts |
| `retained_lengths` | int64 `[batch]` | Actual retained counts, excluding padding |
| `dropped_tokens` | int64 `[batch]` | Original minus retained counts |
| `truncated` | bool `[batch]` | Whether tokens were removed |

Counts include the instruction and tokenizer-added special tokens. The preparer measures lengths without truncation, then performs actual tokenization with the configured limit; this requires two tokenizer calls per batch. It returns these records for later logging but does not write log files itself. Fast-tokenizer character offsets check that at least one non-whitespace query character survives, including cases where a token spans the instruction/query boundary. A prefix-only result fails with an instruction to increase the limit.

Target indices and sample IDs preserve row order; repeated rows or targets are permitted for future sampling with replacement. Only `query` is formatted and tokenized. Function names, vectors, repository paths and other metadata fields are ignored by this text path. Floating, negative or overflowing labels fail rather than being silently converted. The loss subsequently checks label bounds against its candidate bank.

After a tokenizer checkpoint is pinned and cached, the future training code can wire it as a DataLoader collator:

```python
from torch.utils.data import DataLoader
from synthetic_retrieval_v1.training.tokenization import QueryBatchTokenizer

# checkpoint_revision is the same immutable commit used for the Qwen encoder.
batcher = QueryBatchTokenizer.from_pretrained(
    revision=checkpoint_revision, max_length=1024,
)
loader = DataLoader(dataset, batch_size=8, collate_fn=batcher)
batch = next(iter(loader))

query_vectors = model(
    input_ids=batch["input_ids"].to(device),
    attention_mask=batch["attention_mask"].to(device),
)
loss = criterion(query_vectors, batch["target_indices"])
```

Pass the two model-input fields explicitly; labels and truncation metadata are not model keyword arguments. `batcher.encode_queries(query_texts)` uses the same format and tokenization policy without requiring labels, for later validation/inference reuse. Keep the instruction, max length, padding/truncation policy and pinned revision in the future run/checkpoint metadata. Inspect truncation coverage before choosing the final length setting.

All tokenization tests use local fixtures and mocked pretrained loading. The actual Qwen tokenizer assets have not been downloaded or exercised locally. The following trainer integrates the interface; the [Slurm launcher](#slurm-launcher-and-server-setup) provides its server entry point.

## Repository-scoped InfoNCE loss

[loss.py](loss.py) implements `RepositoryInfoNCELoss`. It is a one-way query-to-function contrastive cross-entropy objective. Functional, edge-case and hypothetical troubleshooting examples use the same objective and their existing exact function labels.

```text
Query → Frozen Qwen → Trainable projection → Normalized 256D query vector
    → Cosine similarities with the fixed eligible function bank
    → Keep same-repository candidates; exclude direct clone siblings
    → Divide scores by temperature
    → Cross-entropy for the labelled function
    → Gradients through the query projection
```

For query `i`, the positive is its exact inventory target `p(i)`. `C(i)` contains that positive and eligible competing functions. The mean batch loss is:

```text
score(i, j) = cosine(query_vector_i, function_vector_j) / temperature
loss_i = -log(exp(score(i, p(i))) / sum(exp(score(i, j)) for j in C(i)))
loss = mean(loss_i)
```

The implementation uses PyTorch's stable cross-entropy rather than explicitly evaluating the exponentials above. The initial configurable temperature is **0.07**; it is a starting setting, not a validated optimum. Later selection must use the agreed validation split and keep final Rich evaluation untouched.

Candidate handling follows the agreed first experiment:

- Use every eligible inventory function from the query target's repository as a candidate, subject to the clone exclusion below. All other repositories are excluded.
- Keep each function identity once. Multiple query rows for one function share that positive index and never introduce duplicate candidate columns.
- Exclude a different candidate when it shares at least one exact-source or implementation-AST review group ID with the positive. This is direct overlap, not transitive grouping. The positive always remains eligible; excluded siblings are not automatically labelled as additional positives.
- Require at least one competing candidate after masking. A queried target with no remaining negatives raises an error rather than silently contributing a zero loss.
- Apply the same objective to all query types. No hard-negative mining or additional loss term is implemented in this first version.

These are our experiment choices. Duplication and other potentially relevant functions can create false negatives in code search; clone masking reduces known cases but does not certify that every remaining candidate is irrelevant. See [Rethinking Negative Pairs in Code Search](https://arxiv.org/abs/2310.08069). Repository filtering also does not establish that a shared projection will generalize across the existing vector spaces; that still needs empirical evaluation.

The constructor copies, detaches and normalizes the supplied candidate matrix. It holds fixed vectors and a boolean eligibility mask as buffers, with no trainable parameters. Only query vectors retain gradients; together with the model's frozen backbone, that leaves the projection trainable. Candidate and query normalization uses float64 norm/division and produces float32 scores. The model-compatible query norm minimum is `1e-12`; invalid dimensions, zero/nonfinite vectors, duplicate identities and invalid indices fail explicitly. Temperature must fit the positive normal float32 range, and eligible scores/loss must remain finite.

Example loss wiring, once `dataset`, `query_vectors` and batch labels exist:

```python
import torch
from synthetic_retrieval_v1.training.loss import RepositoryInfoNCELoss

# Copy the loader's read-only array; do not alias it with torch.from_numpy.
criterion = RepositoryInfoNCELoss(
    torch.tensor(dataset.candidate_vectors), dataset.targets, temperature=0.07,
).to(device)

# query_vectors: model output [batch, 256]; target_indices: integer [batch].
loss = criterion(query_vectors, target_indices)
```

Move the criterion using `.to(device)` with its bank kept in float32. Casting that bank to FP16/BF16 or another dtype is rejected when used. Caller autocast is supported, with float32 similarity scores and cross-entropy. Integer target indices may originate on the CPU and are moved internally; floating labels are rejected.

`criterion.logits(...)` exposes masked training scores for debugging. **Do not use those scores to report validation or final retrieval metrics:** the clone mask depends on the known positive label. Evaluation must score the repository's candidate index without answer-dependent masking. The later evaluation index must use the correct task snapshot and its own mapped positives; the training inventory is not a substitute for that index.

Implementing this objective does not establish retrieval quality. Corpus review, the actual pretrained encoder/tokenizer, trainer and agreed held-out evaluation remain necessary before reporting results.

## Held-out validation bundle

[validation.py](validation.py) implements portable validation preparation/loading and function retrieval scoring. [prepare_validation.py](prepare_validation.py) exposes the preparation command. The production path reads only the fixed validation assignment in [real_issue_split.yaml](../configs/real_issue_split.yaml): **16 reports, comprising 13 FastAPI and 3 Requests tasks**. Final familiar-repository reports and Rich are excluded from the bundle and from checkpoint selection. The production CLI has no split override.

For each selected task, the builder uses its own base commit, graph, NPZ archive and snapshot. It indexes all unambiguous source/graph function candidates with finite, nonzero float32 256D vectors, including stubs that were unsuitable for synthetic generation. It never executes repository code. Only `problem_statement` becomes query text; hints, reference patch contents and official test patch contents are not copied into the portable bundle or encoded.

Reference edits provide **approximate function-location labels**, not exhaustive relevance or verified causal bug locations. Changed old source lines map to the innermost enclosing function. An insertion maps only when both adjacent old source anchors unambiguously belong to the same existing function. Module-level edits, new files/functions, ambiguous boundaries and missing graph/vector candidates are recorded as unmapped. Package-source indexing excludes tests/docs from the candidate bank; all edit exclusions remain in the mapping audit.

Preparation copies only selected reports, candidate metadata, raw candidate matrices and derived labels. Source input hashes, per-vector hashes, label-policy version and the exact split bytes are pinned in the bundle. Loading verifies all files, raw vectors and exact agreement with the local split manifest before normalizing vectors. It requires no original snapshots, graphs or task file on the training server. Keep those original artifacts locally for audit.

```text
Fixed validation task IDs
    → Own snapshot + graph + vectors for each task
    → problem_statement as query; reference old edits as approximate labels
    → Portable, hashed validation bundle
    → Encode query without gradients
    → Rank the full task-specific candidate bank by cosine similarity
    → MRR, Hit@k, Recall@k, coverage, timing and per-task mapping audit
```

The evaluator does not apply training clone masks or use labels to filter competitors. Ties break by lexicographic function ID after descending cosine similarity. It reports function metrics at `k = 1, 5, 10`:

- **MRR:** reciprocal rank of the first mapped positive, averaged across tasks.
- **Hit@k:** whether any mapped positive appears in the top k.
- **Recall@k:** fraction of that task's mapped positives in the top k.
- **Coverage:** tasks with at least one mapped positive divided by all validation tasks.

Primary `mrr_all` retains the complete 16-task denominator, with zero contribution from unmapped tasks. Covered-only MRR/Hit/Recall are reported separately, along with positive ranks and unmapped-edit explanations. Zero total positive coverage refuses checkpoint selection. These metrics are relative to approximate edit-derived labels; the audit must accompany interpretation. File-level retrieval metrics and final repair evaluation are outside this first trainer.

Validation records tokenization, query-encoding and CPU candidate-scoring/sorting wall time separately, plus query truncation counts. These are component wall times, not GPU compute billing. Validation runs under inference mode and restores the model's prior mode.

After inspecting the generated corpus, a later local preparation command is:

```bash
.venv-baseline/bin/python -B -m synthetic_retrieval_v1.training.prepare_validation \
  --output-dir synthetic_retrieval_v1/data/validation_sets/real_issue_split_v001
```

It creates a fresh directory containing `manifest.json`, `split.yaml`, `validation.jsonl` and `vectors/<task_id>.npy`. The initial production validation bundle is now prepared at [data/validation_sets/real_issue_split_v001](../data/validation_sets/real_issue_split_v001). Its file/vector hashes and original snapshot/graph/embedding provenance have been checked; no model was loaded or scored.

| Prepared validation contents | Count |
|---|---:|
| Real reports | 16: 13 FastAPI, 3 Requests |
| Candidate function rows across task-specific indexes | 3800 |
| Mapped positive functions across tasks | 34 |
| Tasks with at least one mapped positive | 15/16 (93.75%) |
| Files / total bytes | 19 / 4994008 |

The validation `manifest.json` SHA256 is `9a2cbe8cb72c5088f1d73534dca411a8df565ac266d19bac4d98178aa771b344`.

`fastapi_14303` has no mapped positive because its edited function, `fastapi.dependencies.utils._extract_form_body`, has no usable function node in the supplied graph. It remains in the bundle and all-task denominator. `fastapi_14077`, `fastapi_14306` and `fastapi_14986` also have partially unavailable edited-function targets. The original version hashes match; the audit records these provided-candidate limitations rather than inventing labels. The bundle contains only selected `problem_statement` text and derived labels, with no hints/reference-patch/test-patch text copied.

## Optimizer loop and checkpoint selection

[trainer.py](trainer.py) implements `TrainConfig`, local readiness checks and `train_projection`. [train.py](train.py) provides the command-line entry point. Training accepts the verified frozen synthetic dataset as one input and a separate validation bundle as another. Real validation reports are used only under inference mode for model selection; they never enter the loss or optimizer batches.

```text
Verify frozen training + validation inputs and pinned model/tokenizer revision
    → Evaluate/save epoch 0 before any weight update
    → Shuffle synthetic query rows with a dedicated seeded generator
    → Tokenize batch → frozen Qwen → trainable projection → InfoNCE
    → Backpropagate, check/clip gradients, update projection with AdamW
    → Validate and save the projection after each epoch
    → Update best.json only for strictly higher validation mrr_all
```

The initial configurable settings are:

| Setting | Initial value |
|---|---:|
| Epochs | 10 |
| Training / validation batch size | 8 / 8 |
| AdamW learning rate | 0.001 |
| Weight decay | 0.0001 |
| Gradient L2 clipping threshold | 1.0 |
| InfoNCE temperature | 0.07 |
| Shuffle seed | 42 |
| Token limit | 1024 |

These are starting experiment settings, not selected hyperparameters. The CLI defaults to CUDA and a BF16 backbone; the small projection stays float32. The low-level `TrainConfig` defaults to CPU for explicitly injected offline checks. Each epoch visits every retained synthetic row once, with shuffling and without replacement or dropping the final batch. The bank contains every eligible inventory function. Query type/repository balancing, early stopping, scheduling, feature caching and distributed training are not implemented in this first loop.

The best checkpoint is the epoch with the highest `mrr_all`; exact ties retain the earlier epoch. Epoch zero is eligible, so a complete run may select the initial untrained projection if updates do not improve validation. The in-memory head remains at the last epoch; load the directory named by `best.json` when using the selected model. A decreasing training loss alone does not establish held-out retrieval improvement.

[checkpoint.py](checkpoint.py) exposes `save_projection_checkpoint` and `load_projection_checkpoint`. Each immutable checkpoint contains `projection.safetensors` (262400 float32 parameters, approximately 1 MiB) and a hashed `manifest.json`. It saves no Qwen weights, candidate bank or optimizer state. Loading checks revision, tensor names, shapes, dtype, finite values and hashes before restoring only the head. Output publication is atomic and refuses existing destinations. This restores a projection for inference/evaluation; it is not exact optimizer resume.

Run/checkpoint metadata records the backbone revision and actual parameter dtypes, tokenizer instruction/length/padding policy, frozen training/validation/split hashes, provisional training quality status, settings, runtime versions, epoch and validation metrics. Step logs retain sample IDs/types, loss, pre-clipping gradient norm, token lengths/truncation and wall time. Failures preserve completed logs/checkpoints and mark `run.json` failed when writable; restarting the CLI requires a fresh run directory.

A run creates:

```text
results/training_runs/<run_id>/
├── run.json                 # Settings, provenance and running/complete/failed state
├── steps.jsonl              # Per-optimizer-step diagnostics and sample IDs
├── epochs.jsonl             # Epoch 0 and each epoch's loss/validation metrics
├── best.json                # Relative checkpoint directory and selection score
├── summary.json             # Written on successful completion
├── epoch_0000/              # Initial projection before training
│   ├── manifest.json
│   └── projection.safetensors
└── epoch_0001/, ...          # One immutable projection checkpoint per epoch
```

Once both bundles exist and `QWEN_CHECKPOINT_REVISION` is set to the chosen actual 40-character commit, local input verification can run without pretrained assets:

```bash
.venv-baseline/bin/python -B -m synthetic_retrieval_v1.training.train \
  --train-bundle synthetic_retrieval_v1/data/training_sets/full_inventory_v1_frozen \
  --validation-bundle synthetic_retrieval_v1/data/validation_sets/real_issue_split_v001 \
  --revision "$QWEN_CHECKPOINT_REVISION" \
  --output-dir synthetic_retrieval_v1/results/training_runs/projection_v001 \
  --dry-run
```

Dry-run verifies input integrity, available negatives, nonzero validation label coverage, configuration and destination separation. It creates no output and loads no pretrained model/tokenizer. It does not benchmark the GPU or prove that cached pretrained assets are available.

In an activated compatible **GPU Python environment on the training server**, the same command with `python` and without `--dry-run` starts training. Both encoder and tokenizer use that one pinned revision and local cached assets by default. `--allow-download` explicitly permits fetching those assets. Other supported flags include `--device`, `--encoder-dtype`, `--epochs`, `--batch-size`, `--validation-batch-size`, `--learning-rate`, `--weight-decay`, `--gradient-clip-norm`, `--temperature`, `--seed` and `--max-length`.

The local CPU-only `.venv-baseline` is for these offline checks and data preparation; it should not be copied as the GPU training environment. The server setup guide and Slurm scripts below are prepared. Installation and actual GPU/checkpoint loading remain to be performed on the server. No production training command above was executed here.

## Slurm launcher and server setup

[SERVER_SETUP.md](SERVER_SETUP.md) gives the full sequence: transfer code and both bundles, create `.venv-retrieval` with Python 3.11+, install driver-compatible CUDA PyTorch and [requirements-server.txt](requirements-server.txt), pin/cache Qwen, validate inputs, submit one epoch, inspect outputs, then launch the planned run.

[submit_training.sh](submit_training.sh) runs the local input preflight before calling Slurm. It creates `results/training_logs/` before submission, passes an absolute project/log path and preserves previous logs. [run_training.sbatch](run_training.sbatch) requests one GPU in `bi-h200`, eight CPUs and 128 GB RAM, using your existing 90-hour allocation ceiling. The limit is configurable and is not a runtime prediction. It checks CUDA/BF16 inside the job, records packages, then starts the trainer with offline model/tokenizer loading. Every execution gets a fresh `results/training_runs/slurm_<job_id>_<unique>/` directory. Automatic requeue and exact optimizer resume are disabled/unsupported.

After the guide's server setup and environment exports:

```bash
# Local data/configuration check; no model loading, GPU, outputs or job submission.
bash synthetic_retrieval_v1/training/submit_training.sh --dry-run

# First server check: a separate job that runs initial validation and one epoch.
bash synthetic_retrieval_v1/training/submit_training.sh --epochs 1

# After inspecting the first job: a new run with the default ten epochs.
bash synthetic_retrieval_v1/training/submit_training.sh
```

Required `QWEN_CHECKPOINT_REVISION` is a full 40-character immutable checkpoint SHA. Optional `RETRIEVAL_PYTHON` defaults to `<project-root>/.venv-retrieval/bin/python`; it never falls back to the local CPU environment. `HF_HOME` defaults to the ignored `synthetic_retrieval_v1/.cache/huggingface/` directory. Set an absolute cache path visible on compute nodes. `RETRIEVAL_PROJECT_ROOT` is exported by the submit helper, so the job does not infer the project location from Slurm's spooled copy of the script.

Hyperparameter flags are forwarded as literal arguments. The wrapper fixes input bundles, output location, checkpoint revision and CUDA placement, and disallows downloads and abbreviated/unknown options. No job or pretrained download is performed by implementing or testing these scripts. Actual server environment compatibility is still unverified.

## Offline checks

From the project root:

```bash
.venv-baseline/bin/python -B -m unittest synthetic_retrieval_v1.tests.test_training_model -v
.venv-baseline/bin/python -B -m unittest synthetic_retrieval_v1.tests.test_training_dataset -v
.venv-baseline/bin/python -B -m unittest synthetic_retrieval_v1.tests.test_training_loss -v
.venv-baseline/bin/python -B -m unittest synthetic_retrieval_v1.tests.test_training_tokenization -v
.venv-baseline/bin/python -B -m unittest synthetic_retrieval_v1.tests.test_training_validation -v
.venv-baseline/bin/python -B -m unittest synthetic_retrieval_v1.tests.test_training_checkpoint -v
.venv-baseline/bin/python -B -m unittest synthetic_retrieval_v1.tests.test_training_trainer -v
.venv-baseline/bin/python -B -m unittest synthetic_retrieval_v1.tests.test_training_slurm -v
```

The checks use an injected toy encoder and a tiny random Qwen configuration on the CPU. They check pooling, dimensions, finite/unit outputs, frozen/dropout behavior and gradient flow. Loader calls are mocked: no pretrained checkpoints are downloaded, no server is contacted and no GPU training is launched. A synthetic backward/update test checks software behavior, not retrieval quality or pretrained-model compatibility.

The **22 model checks** cover tiny/overflowing norm rejection, BF16 autocast and early device validation. Dataset checks use temporary fixture batches and invented queries/vectors to exercise relocation, completion/locking, unchanged source files, target identity, corruption rejection, clone metadata and independent storage. These checks do not measure the quality of generated queries or retrieval performance.

The **25 dataset checks** cover frozen-input integrity. The **25 loss checks** cover an independently calculated cross-entropy example, correct-target ranking, repeated positives, candidate-order/scaling invariance, repository/direct-clone masks, invalid inputs, float32 autocast and projection-only gradients. Loss checks use invented local vectors and an injected toy encoder; no production corpus is loaded and no pretrained model is fitted.

The **30 tokenizer checks** use a locally constructed fast tokenizer with explicit BOS/EOS handling. They cover exact IDs/masks, left padding, right truncation, length records, query-boundary offsets, original-tokenizer isolation, metadata exclusion, paired labels, repeated samples and pinned offline loader calls. These are software contract checks; they do not validate pretrained Qwen retrieval quality.

The **30 validation checks** use invented task files, snapshots, graphs and vectors. They check split isolation, source/patch mapping, portability, tamper rejection, full unmasked ranking, deterministic ties, metric denominators and inference mode. The **26 checkpoint checks** exercise safe projection-only round trips and corrupt/pin-mismatched input rejection. The **27 trainer checks** cover real fixture optimizer updates, frozen backbone, seeded batching, metadata, selection/ties, failure states, dry-run gates and an unmocked local trainer/evaluator integration. Controlled validation scores in other loop checks test selection behavior; they are not research results.

The **24 launcher checks** use fake Python and Slurm executables in temporary projects. They verify shell syntax, pinning, offline variables, input failure gates, fixed arguments, literal paths, virtual environment symlinks, Slurm spool directories, unique output/log records and submission preflight. They allocate no GPU and submit no jobs.

The complete offline approach suite passes **565 tests** (541 previous checks plus 24 launcher checks). No production dataset or pretrained assets are used by these new checks.

Separately, the documented minimal server layout was copied into a temporary directory with both real bundles, all training Python modules and the fixed split. The submit helper's data-only dry-run passed with 1135 queries, 782 candidates and 16 validation issues. It created no outputs/cache and loaded no pretrained assets. That check used a syntactically valid placeholder revision; it did not choose or verify a real checkpoint commit.

The loader needs NumPy; batch preparation uses PyTorch, and tokenizer loading needs Transformers and its fast-tokenizer backend. Model dependencies include PyTorch and, for actual checkpoint loading, Transformers with Qwen3 support and safetensors. Qwen's model card documents Transformers 4.51.0 or newer. The server requirements use Transformers 5.x for this loader's API and record actual packages per job; they are compatibility ranges, not a GPU-tested lock. No dependencies or remote server configuration were changed locally.

## Scope and next step

Both data bundles and the Slurm entry point are prepared and checked. Next, follow [SERVER_SETUP.md](SERVER_SETUP.md): copy the complete bundles, training code and fixed split, prepare the server environment and pin/cache the checkpoint. Inspect the final corpus before fitting, then check the real GPU/checkpoint path with one epoch before the planned run. The model, loader, tokenizer, loss, optimizer loop, validation and checkpoint interfaces are implemented and checked offline. No pretrained downloads or production weight updates were performed. The generation protocol and inputs remain unchanged. Real server/checkpoint loading and experiment performance remain untested.

This is the local retrieval research model. Compatibility of an auxiliary encoder with Kaggle submission rules remains unconfirmed; adding this module does not package or submit a competition agent.

## Fixed final-evaluation data preparation

After selecting epoch 4 from training run `637294` using only the 16 validation
issues, prepare the two final groups separately. This step reads the public
source snapshots, graphs, embeddings and reference edits. It does not load Qwen,
score retrieval, run repository code, or update model weights.

```bash
.venv-baseline/bin/python -B -m synthetic_retrieval_v1.training.prepare_evaluation \
  --partition familiar_evaluation \
  --output-dir synthetic_retrieval_v1/data/evaluation_sets/real_issue_split_v001/familiar_evaluation

.venv-baseline/bin/python -B -m synthetic_retrieval_v1.training.prepare_evaluation \
  --partition unseen_evaluation \
  --output-dir synthetic_retrieval_v1/data/evaluation_sets/real_issue_split_v001/unseen_evaluation
```

The familiar group contains 65 issues (54 FastAPI, 10 Requests, 1 HTTPX); the
unseen group contains 48 Rich issues. Assignment is pinned by the existing
`configs/real_issue_split.yaml`; the 16 validation issues remain excluded.

Each destination must be new. It contains `evaluation.jsonl`, `split.yaml`,
`manifest.json`, and one raw float32 `[candidate_functions, 256]` vector bank
per issue under `vectors/`. The manifest records the group, split hash and
payload hashes. Candidate selection and approximate reference-edit labels use
the exact same helpers as validation. Only `query` (the original issue text)
is an encoder input; reference patch contents, test patches and hints are not
exported. Mapping audits and positive IDs are scoring metadata only.

`load_evaluation_bundle(..., partition=...)` verifies the intended fixed group
and every payload before use. The training validation loader rejects final
bundles, and the training launcher still uses only its original validation
partition. The scorer should report all-task metrics and covered-only metrics
separately, retaining issues with no mapped positives in the all-task denominator.
Reference-edit labels approximate relevant functions rather than exhaustively
identifying bug causes. These public issues were used in earlier baseline work;
they are held out from this retrieval experiment's training and model selection,
not previously untouched project data. Do not select a different checkpoint or
tune settings using final-group results. Preparing these bundles does not by
itself run final retrieval evaluation or establish bug-fixing success.

## Server runner for the fixed epoch-4 evaluation

`evaluate.py` is an inference-only entry point for both final groups. Before
loading Qwen it verifies the selected projection's safetensors and manifest,
completed-run summary and best-checkpoint record, tokenizer policy, original
validation split hash, and both final data bundles. It restores the projection
and uses the saved revision, instruction, token limit and validation batch size.
It offers no training, checkpoint-selection, download or tuning flags.

`run_final_evaluation.sbatch` is deliberately specific to the existing
`/scratch/amousavi/google/Training` environment on `matrics`. It is separate
from `run_training.sbatch`; do not overwrite the customized training launcher
or server's portable checkpoint fix when transferring this addition.

From the local project root, transfer only these additions and shared bundle
helpers (the existing checkpoint module is not transferred):

```bash
rsync -avR \
  synthetic_retrieval_v1/training/validation.py \
  synthetic_retrieval_v1/training/prepare_evaluation.py \
  synthetic_retrieval_v1/training/evaluate.py \
  synthetic_retrieval_v1/training/run_final_evaluation.sbatch \
  synthetic_retrieval_v1/data/evaluation_sets/real_issue_split_v001 \
  matrics:/scratch/amousavi/google/Training/
```

Then, in the server terminal:

```bash
cd /scratch/amousavi/google/Training
bash synthetic_retrieval_v1/training/run_final_evaluation.sbatch --dry-run
```

Dry-run verifies the local projection weights on CPU and data manifests, without
loading Qwen or checking CUDA, scoring issues, submitting a job or writing output.
Review that result before submitting the actual GPU job:

```bash
mkdir -p synthetic_retrieval_v1/results/training_logs
sbatch synthetic_retrieval_v1/training/run_final_evaluation.sbatch
```

The new job logs to `results/training_logs/final-evaluation-JOBID.log`, relative
to the approach directory. It creates a fresh run under
`results/final_evaluations/epoch4_JOBID_TIMESTAMP_PID/`. Each group gets a detailed
JSON with per-issue ranks, aggregate metrics, coverage, truncation and component
timings. `summary.json` with `status: complete` is written only after both groups
finish. Earlier partial outputs, if any, remain distinguishable by the absence
of that complete summary. This runner does not modify or save model checkpoints.

Tokenization, encoding and search times are batched component wall times, not
individual-request latency. Model loading is recorded separately; no warm-up is
excluded. Fixed familiar-then-unseen execution can affect timing comparisons.
This is a retrieval experiment and does not run patch generation or bug-fix tests.

## Training-pair retrieval diagnostic for epoch 4

`diagnose_training.py` checks how well the selected projection retrieves the
functions attached to its own 1,165 synthetic training queries. It uses the
original recovered frozen bundle (782 candidate functions) and verifies its
manifest hash against the selected checkpoint's training provenance. It reads
no final-evaluation reports or scores. This is training-fit measurement, not
new validation or evidence of generalization. It does not update any weights,
create an optimizer, modify source datasets, or save a replacement checkpoint.

The checkpoint-only CPU preflight is shared with `evaluate.py`; final scoring
behavior remains unchanged. Saved tokenizer revision, instruction, max length,
BF16 dtype and validation batch size are reused. Only query text enters the
model. For each query, rank its exact target against all inventory candidates
in the same repository using cosine similarity. Clone siblings remain separate
competitors; no positive-dependent mask from the training loss is used. Ties
sort by function ID and inventory entry ID, without favoring the target.

These candidate banks are the synthetic inventory, not all functions in every
real-issue snapshot. Multiple synthetic queries can share one target. Results
therefore describe query-weighted training fit and are not directly comparable
to real-issue retrieval percentages as if difficulty and labels were identical.
An exact-target miss can also reflect an interchangeable clone ranking higher.
The diagnostic alone cannot identify the cause of weak real-issue performance.

From the local project root, transfer only the updated shared checkpoint
preflight and the two new runner files:

```bash
rsync -avR \
  synthetic_retrieval_v1/training/evaluate.py \
  synthetic_retrieval_v1/training/diagnose_training.py \
  synthetic_retrieval_v1/training/run_training_diagnostic.sbatch \
  matrics:/scratch/amousavi/google/Training/
```

On the server, first perform a CPU-only preflight (no Qwen loading, scoring,
output directory or job submission):

```bash
cd /scratch/amousavi/google/Training
bash synthetic_retrieval_v1/training/run_training_diagnostic.sbatch --dry-run
```

After reviewing that output, the separate GPU job can be submitted with:

```bash
mkdir -p synthetic_retrieval_v1/results/training_logs
sbatch synthetic_retrieval_v1/training/run_training_diagnostic.sbatch
```

The log is `results/training_logs/training-diagnostic-JOBID.log`, relative to
this approach directory. A fresh result directory is created under
`results/training_diagnostics/epoch4_JOBID_TIMESTAMP_PID/`. `run.json` records
input hashes, saved settings, device and model-load time; `per_query.jsonl`
records target ranks and top candidates; `summary.json` reports MRR, Hit@1/5/10,
mean rank, counts, truncation and component timings. Metrics are also grouped
by repository and query type. A complete summary appears only after scoring
finishes. No individual-request latency claim is made from batched wall times.

## Comprehensive fixed-checkpoint training audit

The separate `audit_training.py` entry point extends diagnosis without modifying
`diagnose_training.py`, training code, the frozen data, code vectors or saved
checkpoints. `run_training_audit.sbatch` locates the original completed diagnostic
from job `638472` and writes a fresh `epoch4_audit_JOBID_TIMESTAMP_PID` directory
under `results/training_diagnostics/`. Original results are never overwritten.
The wrapper uses the same server environment, fixed epoch 4, cached pinned Qwen,
saved tokenizer settings and saved validation batch size. No optimizer exists
in this audit. A new query-forward pass is required because the first diagnostic
did not save query embeddings or all candidate scores.

Four views are reported separately:

1. `unmasked_exact`: original repository-scoped float64 cosine ranking and
   exact inventory target, preserving deterministic function-ID/entry-ID ties.
2. `objective_unmasked_exact`: float32 training logits at the saved temperature,
   with repository scope but no clone exclusion. This controls numerical and
   temperature-rounding differences when comparing masks.
3. `objective_masked_exact`: the actual `RepositoryInfoNCELoss` logits and exact
   repository/direct-clone mask used by training. This view requires knowledge
   of the positive label and is a diagnostic, not an inference metric.
4. `clone_aware`: full canonical unmasked bank, accepting either the exact target
   or a same-repository candidate directly sharing an existing clone-group ID.
   No transitive closure is used. These group definitions are a relevance proxy,
   not proof of semantic interchangeability; this is not an official score.

Every view includes query counts, distinct assigned targets, bank sizes by
repository, effective candidate-size ranges, Hit@1/5/10, MRR, median and mean
rank. Groups cover repository, query type and repository × query type. For the
clone-aware view, rank means first accepted group member, not assigned-target
rank. Fixed-checkpoint InfoNCE is query-weighted across batches using the actual
training loss implementation and saved temperature, with independent scalar
log-sum-exp checks. It is not the online epoch-average loss recorded while the
projection was changing. Per-group loss refers to this same masked objective,
including when displayed alongside a different ranking view.

Verification includes frozen payload and raw vector hashes, query/inventory/NPZ
ID alignment, independently rebuilt masks with positive retention, normalized
vectors, exact projection restoration, and a hook on the live Qwen backbone.
The hook independently gathers each last attended hidden state, checks pooling,
and compares the corresponding normalized projection to the actual wrapper
output. All queries participate in the live check. Parameter versions/storage
and projection tensors are checked for changes; checkpoint, input payloads and
original diagnostic hashes are rechecked afterward. No source repository code
is executed. Exact-vector collisions are recorded without changing any vectors.

The output files are:

- `run.json`: saved settings, input identity, runtime and model-load time.
- `previous_diagnostic_summary.json`: byte-for-byte copy of the original summary.
- `per_query.jsonl`: original query/target identity; predicted IDs; target rank,
  score and top-five IDs/scores for each view; objective logits and per-query
  loss; truncation; higher-ranked and strictly higher-scored clone flags.
- `verification.json`: integrity, mask, normalization, pooling and weight checks.
- `report.md`: metric tables and numerical failure-contribution analysis.
- `summary.json`: complete structured results, including repository × query-type
  groups, prior-rank comparison, collisions and frequent wrong top-1 candidates.
  This completion marker is written last.

The report distinguishes clone rescues, failures remaining after clone exclusion,
near misses, ties, truncation and numerical rank changes. It reports miss counts,
rates and shares so large groups are not confused with difficult groups. These
patterns do not prove semantic label correctness or isolate architecture as the
cause. Audit timing includes additional verification and is not serving latency.
The original summary and per-query ranks are verified before use; any recomputed
rank changes remain explicit. Final held-out results are not read for this audit.

From the local project root, transfer just the new audit files:

```bash
rsync -avR \
  synthetic_retrieval_v1/training/audit_training.py \
  synthetic_retrieval_v1/training/run_training_audit.sbatch \
  matrics:/scratch/amousavi/google/Training/
```

Then perform a server dry-run:

```bash
cd /scratch/amousavi/google/Training
bash synthetic_retrieval_v1/training/run_training_audit.sbatch --dry-run
```

Dry-run validates the real saved head, frozen training bundle, training masks and
previous diagnostic, without loading Qwen, scoring queries, writing output or
submitting a job. After reviewing it, submit the separate audit with:

```bash
mkdir -p synthetic_retrieval_v1/results/training_logs
sbatch synthetic_retrieval_v1/training/run_training_audit.sbatch
```

Follow `results/training_logs/training-audit-JOBID.log` relative to this approach.
The real numerical report requires this server inference pass. Local CPU static
checks and toy tests alone do not establish the requested retrieval results.

## Twenty manually verified pairs: fixed linear fitting experiment

The user confirmed all four displayed batches of five query–target pairs. The
confirmation scope is direct relevance, not every candidate label in the earlier
60-case source review and not exhaustive uniqueness. The proposed subset has
20 distinct targets: 6 functional, 10 edge-case and 4 hypothetical troubleshooting
queries; 6 HTTPX, 7 Requests and 7 FastAPI. The cookie-to-dictionary query R01 was
excluded when a competing implementation was found. R03 and R53 were also
excluded for wording concerns. No original training query was rewritten.

Verification inputs are stored in
`results/retrieval_review/epoch4_seed42_v1/manual_verification_20_v1/`:
`proposed_pairs.json` and `human_confirmation_log.jsonl`. The earlier 60-case
candidate annotations remain provisional. The user's subsequent instruction
specifically authorizes a fitting experiment after these 20 target-pair checks;
that narrower human-verification gate is now satisfied.

`small_fit.py` runs one fixed protocol with no tuning flags:

- Load the same pinned frozen Qwen3 and initialize a separate head from epoch 4.
- Keep the existing affine 1024→256 projection and L2 normalization unchanged.
- Capture the actual FP32 pooled inputs of the existing projection, once for
  the 20 queries. Compare cached-feature projection outputs against live Qwen
  wrapper outputs. No Qwen forward calls occur during subsequent head updates.
- Train only that copied head using the original AdamW settings: learning rate
  0.001, weight decay 0.0001, batch size 8, temperature 0.07, gradient clipping
  1.0 and seed 42. Training uses the original repository/direct-clone mask.
- Run a fixed 1,000 epochs (3,000 optimizer steps), without early model selection
  or a hyperparameter search. Log epoch 0 and every completed epoch.
- Measure full unmasked repository-bank loss, exact Hit@1, Hit@5 and MRR on the
  same 20 training queries. The complete unchanged inventory bank is retained;
  it is not reduced to the 20 positives. Masked loss/retrieval is a separate
  diagnostic to expose possible candidate competition.

The feature cache avoids repeating an unchanged backbone. It is not a new
encoder, normalized feature substitute, adapter or model architecture. Only a
new experiment's linear weights change. Original checkpoint, frozen code
embeddings, synthetic dataset and final held-out evaluation groups are untouched.
A perfect result shows fitting capacity on these training pairs only. A failure
within this one budget does not prove a linear head cannot fit them or justify
LoRA. Epoch-0 performance is recorded so pre-existing exact matches remain clear.

Transfer only the new code and confirmed verification inputs, from the local
project root:

```bash
rsync -avR \
  synthetic_retrieval_v1/training/small_fit.py \
  synthetic_retrieval_v1/training/run_small_fit20.sbatch \
  synthetic_retrieval_v1/results/retrieval_review/epoch4_seed42_v1/manual_verification_20_v1/proposed_pairs.json \
  synthetic_retrieval_v1/results/retrieval_review/epoch4_seed42_v1/manual_verification_20_v1/human_confirmation_log.jsonl \
  matrics:/scratch/amousavi/google/Training/
```

On the server, first run:

```bash
cd /scratch/amousavi/google/Training
bash synthetic_retrieval_v1/training/run_small_fit20.sbatch --dry-run
```

This verifies all 20 confirmations, distinct targets, exact query/source bindings,
original candidate payloads, checkpoint identity and training-mask eligibility.
It does not load Qwen, write output or start fitting. After reviewing it:

```bash
mkdir -p synthetic_retrieval_v1/results/training_logs
sbatch synthetic_retrieval_v1/training/run_small_fit20.sbatch
```

The log is `results/training_logs/small-fit20-JOBID.log` relative to the approach.
The new run is `results/small_fit_runs/epoch4_verified20_JOBID_TIMESTAMP_PID/`.
It saves `run.json`, a hashed `features.safetensors` cache and manifest,
`epochs.jsonl`, `curves.csv`, `verification.json`, `fitted_projection/`, and a
short `report.md`. The final `summary.json` is written last only after successful
checkpoint saving and unchanged-input/backbone checks. It reports the first
perfect full-bank epoch, whether perfect retrieval occurred at all, and final
retrieval. No checkpoint from this experiment replaces epoch 4.

The existing portable checkpoint fix on the server is reused and not transferred
over. Matplotlib is not required for fitting. After downloading a completed run,
`plot_small_fit.py RUN_DIRECTORY` can render PNG/PDF curves in an environment
with Matplotlib. Until that rendering step, `curves.csv` and `epochs.jsonl`
contain the complete numerical curves; no plot is claimed to exist.

## Diagnostic: affine capacity on the verified 20 pairs

The completed CPU-only analysis is in
[`../results/small_fit_analysis/job638499_v1/report.md`](../results/small_fit_analysis/job638499_v1/report.md).
Its source-reviewed failure appendix, numerical tables, integrity checks and PNG/PDF figures
are beside the report. Original checkpoints and metrics remain unchanged.

`analyze_small_fit.py` compares restored heads with a temporary SVD least-squares
solution using cached Qwen features and unchanged repository banks. It performs no
Qwen forwards or optimizer steps and does not save the analytical solution as a model.
Run its `--help` for required paths; `--output-dir` must name a fresh directory.
The utility produces numerical diagnostics; competitor relevance assessments in the
completed report are separate assistant source reviews, not automated or human-confirmed labels.

The augmented feature matrix has rank 20 and condition number 4.41. Least squares
achieves 20/20 exact-target retrieval, whereas the saved AdamW head achieves 9/20
with lower InfoNCE. The report includes a conservative convex bound for the original
masked, unit-normalized float64 data objective; it excludes weight decay and makes
no generalization claim. Toy mathematical controls and the full 684-test offline
suite passed.

## Controlled loss comparison on the verified 20 pairs

The [fixed-budget report](../results/loss_comparison/verified20_v1/report.md)
compares the saved 1,000-epoch InfoNCE run with a cosine-alignment run from the same
epoch-4 head. Both use the same cached Qwen features, repository banks and AdamW
settings. Alignment uses CPU instead of the baseline GPU; no encoder is loaded.
Final alignment Hit@1 is 20/20, versus 9/20 for InfoNCE, with a minimum winning
margin of about 5.23e-6. This is a training-fit diagnostic, not evidence of improved
real-issue retrieval.

Implementation: `compare_small_fit_losses.py` (fixed experiment input paths and
fresh output directory required). Outputs include per-query scores/ranks,
all-bank nearest neighbors, hub counts, source-reviewed representative pairs,
training curves, and a separate diagnostic head. It never replaces original
checkpoints. No optional ranking objective or full-dataset run was launched.

## Full-data alignment experiment

See [FULL_ALIGNMENT.md](FULL_ALIGNMENT.md) for the fixed protocol, exact recovered
random initialization, server transfer, dry run, Slurm launch and output files.
The runner is `full_alignment.py`; `run_full_alignment.sbatch` uses the existing
H200 environment. Local preparation is complete; full-data results are pending
server execution. The old InfoNCE run and all held-out results remain unchanged.

### Full-data alignment diagnosis

See the [completed saved-result diagnosis and reproduction procedure](FULL_ALIGNMENT_DIAGNOSIS.md).
The complete report preserves all original results, includes recovered InfoNCE
synthetic metrics for epochs 0–10, and contains eighteen provisional source reviews.
Recovery was read-only; no further training was performed.

### Prespecified hard-negative hybrid experiment

See [HYBRID_EXPERIMENT.md](HYBRID_EXPERIMENT.md) for the fixed InfoNCE + hard-negative
protocol, deterministic tests, gradient sanity, server procedure and outputs.
The fixed run completed as job 638662. It improves epoch-ten synthetic retrieval
but does not improve selected development MRR. Lambda remained 1.0 and ranking
temperature 0.01; no further tuning or run was launched.

The [completed hybrid analysis](../results/hybrid_analysis/job638662_v1/report.md) contains selected/equal-budget comparisons,
component-gradient audits, close-neighbor margins, ranking stability and per-issue
validation analysis. Original experiment artifacts are preserved.

### Controlled LoRA with original InfoNCE

The [LoRA protocol](LORA_EXPERIMENT.md) adds only rank-8 q/v adapters to the pinned Qwen3
base, plus the existing affine head. GPU sanity and all ten training epochs completed. The report-only error was repaired
without retraining. LoRA improves epoch-ten synthetic fit but not selected real
development retrieval. Original checkpoints and environments remain preserved.

The [completed LoRA report](../results/lora_analysis/job638741_v1/report.md) includes selected/equal-budget comparisons,
full curves, per-issue validation changes, crowded-code behavior, gradient/weight
audits, measured compute and GPU memory, and scientific limitations. No further
experiment was launched.

### Group-held-out synthetic diagnostic

The [fixed synthetic holdout protocol](SYNTHETIC_HOLDOUT.md) prepares a fresh projection-only
InfoNCE run: 815 training queries, 175 synthetic-development queries and 175
synthetic-test queries, separated by target/clone-connected groups. Selection uses
synthetic development only; test is scored once afterward, then real development
only as a diagnostic. Full candidate banks and original data are unchanged.
Job 638781 completed; the selected model scored synthetic-test MRR 0.077110
and Hit@1 3/175, with all gradient-query isolation checks passing. No follow-up run
was launched.

The [completed synthetic holdout report](../results/synthetic_holdout_analysis/job638781_v1/report.md) contains train/development/test
curves, target/repository/type breakdowns, protocol audits and interpretation limits.
The test holds out function associations as well as queries; it does not isolate
generated wording alone.

## Repository topic shift versus generalization

The read-only [saved-rank diagnosis](../results/generalization_diagnosis/epoch4_v1/report.md) combines the original epoch-4 familiar/Rich evaluation with candidate-bank-size sensitivity and the separate grouped synthetic holdout evidence. It distinguishes oracle diagnostic bank reductions from preserved official scores and proposes a leave-HTTPX-out nearby-domain experiment. No additional model training or query generation was launched; the concurrent agent batch remains unchanged. Reproduction script: `synthetic_retrieval_v1/analysis/generalization_diagnosis.py`.

## Fixed HTTPX repository holdout

Prepared split: [httpx_repository_holdout_v1](../data/synthetic_splits/httpx_repository_holdout_v1/README.md). The original 1,165 queries are accounted for as 523 train, 112 synthetic development, 112 familiar-function test, and 418 HTTPX repository test; no clone-connected familiar query needed embargo. Seven split/integrity tests pass. No training or inference was launched for preparation.

This is a different protocol from the previous three-way grouped holdout. A future trainer must honor the declared optimizer candidate indices (466 FastAPI/Requests vectors, zero HTTPX vectors), keep global indices stable, initialize from the original random epoch_0000 head rather than the HTTPX-exposed epoch-4 head, and select using synthetic development only. Original data and the running agent batch remain unchanged. Builder: `training/httpx_holdout.py`.

### HTTPX holdout training readiness

The separate [HTTPX trainer and server instructions](HTTPX_HOLDOUT.md) are prepared. Eleven trainer isolation/checkpoint tests pass in addition to the seven split tests. Dry-run evidence is saved under `results/httpx_holdout_preparation/v1/`: 523 training queries, 466 optimizer vectors with zero HTTPX, 66 batches per epoch and 660 planned updates. No Qwen encoder was loaded, no query was scored and no optimizer update or server submission was performed. Transfer only the new files and split using the documented commands, review a server dry-run, and then submit explicitly. The existing local agent batch and its frozen inputs are unchanged.
