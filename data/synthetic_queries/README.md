# Public synthetic query export

This directory contains the sanitized, single-positive synthetic query export used by the packaged research artifacts.

`queries_1135.jsonl` contains 1,135 source-grounded query--function records. Each record includes the generated query, query type, repository and snapshot identity, target function identity, vector dimension and hash, and source-review group identifiers. Local generation paths and embedding archive paths were removed so the file is portable and does not expose the original workstation layout.

The records are **provisional automatic acceptances**, not human-curated bug reports. They were generated from indexed Python source functions using the Gemma 4 analysis, query-writing, source-evidence validation, and semantic-review pipeline described in the root README and final paper.

The historical objective-comparison runs used the earlier 1,165-row automatic-acceptance batch. This directory contains the later deterministic 1,135-row export after normalized-text collision and duplicate handling. It does not contain repository snapshots, source-code bodies, graph files, code-vector `.npz` archives, or model checkpoints.

## Integrity

```text
queries_1135.jsonl
SHA-256: 09a290d78c2dd0b49317247f5d23997043756e41781d50f6d3fc626ac006f4c7

manifest.json
SHA-256: fee642ef99a0c45fb7f58ffa7717e3b48a59042520d8c5ebcb6cf20ad5825918
```

The query file can be read as JSON Lines:

```bash
python - <<'PY'
import json
from pathlib import Path

path = Path("data/synthetic_queries/queries_1135.jsonl")
rows = [json.loads(line) for line in path.read_text().splitlines()]
print(len(rows), rows[0]["query_type"], rows[0]["function_id"])
PY
```

The code vectors and original repository snapshots remain local because their redistribution permissions and original download provenance are not established in the experiment metadata.
