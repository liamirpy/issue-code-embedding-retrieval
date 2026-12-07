# Run projection training on the H200 server

The launcher and the portable data bundles are ready. **No server installation, model download, Slurm submission or training has been performed by adding these files.** Follow these steps on your server when ready. Commands below start from the project root, the directory containing `synthetic_retrieval_v1/`.

The experiment freezes Qwen3-Embedding-0.6B and trains only its **1024 → 256 projection** (262400 parameters). Training uses 1135 synthetic queries and a fixed bank of 782 functions. Checkpoint selection uses 16 real validation issues, including one with no mapped function label; it does not use the held-out final issues or Rich.

## 1. Copy the code and both complete bundles

Create a project directory on server storage visible to both the login and GPU nodes. Copy the following paths, preserving their relative layout:

```text
project-root/
└── synthetic_retrieval_v1/
    ├── training/                              # All files in this folder
    ├── configs/real_issue_split.yaml           # Exact fixed split
    └── data/
        ├── training_sets/full_inventory_v1_frozen/  # Complete 9-file directory
        └── validation_sets/real_issue_split_v001/   # Complete 19-file directory
```

The two bundles total approximately 15.1 MB in decimal units. Copy every file inside them, including `embeddings/` and `vectors/`; these directories are excluded from Git. A Git clone alone will not contain the bundles. You do not need the original snapshots, graphs, Gemma generation logs, local virtual environment or original competition task file for this training run. Leave the frozen bundles unchanged.

For example, on **this local machine**, after replacing `USER@SERVER` and `/absolute/server/project-root/` with your destination:

```bash
rsync -avR \
  synthetic_retrieval_v1/training \
  synthetic_retrieval_v1/configs/real_issue_split.yaml \
  synthetic_retrieval_v1/data/training_sets/full_inventory_v1_frozen \
  synthetic_retrieval_v1/data/validation_sets/real_issue_split_v001 \
  USER@SERVER:/absolute/server/project-root/
```

`rsync -R` preserves the displayed directory structure. These are example transfer commands, not an automatic upload. Use a new destination or inspect an existing destination before transferring.

## 2. Create a separate Python environment on the server

Use **Python 3.11 or newer**. Load your cluster's Python/CUDA modules first if required by its documentation, then:

```bash
python3 --version
python3 -m venv .venv-retrieval
export RETRIEVAL_PYTHON="$PWD/.venv-retrieval/bin/python"
"$RETRIEVAL_PYTHON" -m pip install --upgrade pip
```

Keep this environment separate from the environment serving Gemma. Do not copy `.venv-baseline`: its local PyTorch installation is for CPU checks. A virtual environment's interpreter must be used through its own `bin/python` path; the launcher preserves that path even when it is a symlink.

## 3. Install CUDA PyTorch and the remaining packages

Check the server driver with `nvidia-smi` on a node where GPUs are visible. Install a CUDA-enabled PyTorch build using the command selected for that server by the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). The correct CUDA wheel depends on the driver; its version has not been established here. Do not install a CPU-only wheel for this GPU job.

After installing PyTorch into `.venv-retrieval`:

```bash
"$RETRIEVAL_PYTHON" -m pip install \
  -r synthetic_retrieval_v1/training/requirements-server.txt
"$RETRIEVAL_PYTHON" -m pip check
"$RETRIEVAL_PYTHON" -c \
  'import sys, torch, transformers; print(sys.version); print("torch", torch.__version__, "CUDA build", torch.version.cuda); print("transformers", transformers.__version__)'
```

The requirements file contains compatibility ranges, **not a GPU-tested dependency lock**. Each real job saves `pip freeze` so the installed environment can be recorded and reproduced. A login node may have no visible GPU even with a correct installation; the launcher checks CUDA visibility and BF16 support inside the allocated job. Any cluster modules needed by that environment must also be available in the batch job.

## 4. Pin and cache Qwen once, before submission

Use network access on the login/download node to choose one immutable checkpoint and cache its model/tokenizer files. The cache must be on storage also visible to the GPU node. Set an absolute path, and use that same path for both downloading and submission:

```bash
export HF_HOME="$PWD/synthetic_retrieval_v1/.cache/huggingface"
mkdir -p synthetic_retrieval_v1/results/server_setup

# This command queries Hugging Face once. The returned commit becomes the pin.
export QWEN_CHECKPOINT_REVISION=$(
  HF_HUB_OFFLINE=0 "$RETRIEVAL_PYTHON" -c \
    'from huggingface_hub import HfApi; print(HfApi().model_info("Qwen/Qwen3-Embedding-0.6B").sha)'
)
printf '%s\n' "$QWEN_CHECKPOINT_REVISION" > \
  synthetic_retrieval_v1/results/server_setup/qwen_revision.txt

HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 \
  .venv-retrieval/bin/hf download Qwen/Qwen3-Embedding-0.6B \
    --revision "$QWEN_CHECKPOINT_REVISION" \
    --include 'config.json' 'model*.safetensors' 'model*.json' \
      'tokenizer*' 'vocab*' 'merges.txt' 'special_tokens_map.json' \
      'added_tokens.json' 'sentencepiece*.model'
```

The [Hugging Face CLI documentation](https://huggingface.co/docs/huggingface_hub/guides/cli) describes `hf download`, revision selection and cache usage. This download includes the Transformers model/tokenizer assets rather than every optional format in the repository. Retain the complete cache, including its links and blob storage, rather than copying only a snapshot's symlinks.

Keep the resulting 40-character SHA for this experiment; do not replace it with `main` for later jobs. Encoder and tokenizer use the same SHA. The launcher forces offline mode, and the trainer uses `local_files_only=True`: missing cached files fail rather than being downloaded on a compute node. No Hugging Face access token is needed in the launcher itself; use your usual authenticated download environment if access requires one.

In a new terminal, restore the settings before using the scripts:

```bash
export RETRIEVAL_PYTHON="$PWD/.venv-retrieval/bin/python"
export HF_HOME="$PWD/synthetic_retrieval_v1/.cache/huggingface"
export QWEN_CHECKPOINT_REVISION=$(cat \
  synthetic_retrieval_v1/results/server_setup/qwen_revision.txt)
```

## 5. Check the local inputs without submitting

```bash
bash synthetic_retrieval_v1/training/submit_training.sh --dry-run
```

This verifies the bundle files/hashes, fixed split, configuration, usable validation coverage and fresh output path. It does not create logs or a run directory, load a tokenizer/model, check cached weights, require a GPU, or call `sbatch`. Consequently, passing this check does not establish GPU or pretrained-checkpoint compatibility.

## 6. Submit one initial epoch

```bash
bash synthetic_retrieval_v1/training/submit_training.sh --epochs 1
```

The helper first repeats the local input check, creates the Slurm log parent and submits one independent job. It prints `Submitted batch job JOB_ID`; that means queued, not completed. Slurm continues managing the job after the terminal closes; `nohup` is unnecessary. Use your cluster's `squeue -u "$USER"` to see its state.

The batch file starts from your existing allocation pattern:

| Resource | Default |
|---|---|
| Partition | `bi-h200` |
| Nodes / tasks | 1 / 1 |
| GPUs | 1 |
| CPUs | 8 |
| RAM | 128 GB |
| Time limit | 90 hours |
| Encoder dtype | BF16 |

The time limit is a scheduler ceiling copied from your known allocation, not an estimate of training duration. The model here is much smaller than the Gemma serving model. For a different ceiling, for example, use `SBATCH_TIMELIMIT=04:00:00 bash synthetic_retrieval_v1/training/submit_training.sh --epochs 1`; the cluster's partition limits still apply. Slurm documents resource/environment handling and batch behavior in its [sbatch reference](https://slurm.schedmd.com/sbatch.html).

This job requests its own allocated GPU. If your serving job still occupies the available GPU, training may wait in the queue. The scripts do not stop Gemma or submit training onto its occupied allocation.

## 7. Inspect the first job

Replace `JOB_ID` with the numeric ID returned by Slurm:

```bash
tail -f synthetic_retrieval_v1/results/training_logs/slurm-JOB_ID.log
```

The job checks Python, CUDA and the selected encoder dtype, records packages, then loads the cached checkpoint. Its log prints the exact unique run directory. Initial validation runs before any projection update, followed by the requested training epoch and validation.

```text
results/
├── training_logs/
│   ├── slurm-JOB_ID.log
│   └── environment-slurm_JOB_ID_<unique>.txt
└── training_runs/
    └── slurm_JOB_ID_<unique>/
        ├── run.json
        ├── steps.jsonl
        ├── epochs.jsonl
        ├── best.json
        ├── summary.json
        ├── epoch_0000/             # Initial projection checkpoint
        └── epoch_0001/, ...        # Subsequent projection checkpoints
```

Slurm logs use job IDs and append mode. Every launcher execution chooses a new run directory and environment record; previous experiment outputs remain available. `best.json` identifies the selected projection, including epoch zero if it scores best. Inspect errors and truncation records as well as retrieval scores. A completed run should have `run.json` marked complete and `summary.json` present. These metrics describe retrieval; this training step does not run bug fixing or measure issue resolution.

Exact optimizer resume is not implemented. The launcher requests no automatic requeue; a retry starts a new run. To cancel a submitted job, use `scancel JOB_ID`. Checkpoint directories contain the projection and metadata, not a copy of the frozen Qwen weights.

## 8. Start the planned run after the server check succeeds

```bash
bash synthetic_retrieval_v1/training/submit_training.sh
```

The trainer defaults to 10 epochs, batch sizes 8, learning rate 0.001, temperature 0.07, seed 42 and maximum formatted query length 1024 tokens. The full settings and selection rules are described in the [training README](README.md#optimizer-loop-and-checkpoint-selection). Supported hyperparameters can be passed explicitly; use `--help` to see the launcher interface. Dataset paths, CUDA placement, checkpoint revision and fresh output paths are controlled by the launcher. Training jobs cannot opt into downloading through this wrapper.

A one-epoch check and the planned run are separate experiments. Copy selected results back for analysis when they finish. Leave the held-out final familiar-repository issues and Rich untouched until the model and settings are chosen.

## What has been checked locally

The complete offline suite passes 565 tests, including 24 launcher checks. These exercise shell syntax, dry-run behavior, fixed inputs and revision, literal argument forwarding, virtual environment paths, Slurm spool paths, failure handling, log preservation and submission commands using fake Python/Slurm executables. They submit no jobs and use no pretrained assets.

The minimal layout in step 1 was also tested in a temporary project using copies of both real bundles. Its data-only dry-run passed with 1135 queries, 782 candidates and 16 validation issues, without creating outputs or loading Qwen. That check used a placeholder revision only to exercise syntax validation, not a real cached checkpoint. Actual installation, GPU loading, shared-filesystem checkpoint publication and training quality must be checked on the server with the first job above.
