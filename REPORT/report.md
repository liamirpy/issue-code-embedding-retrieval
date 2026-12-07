# Learning an Issue-to-Code Projection for Bug Localization

## Research objective

This experiment examines whether a learned alignment between natural-language issue representations and existing code-node embeddings can support source localization without lexical score blending. The analysis separates function retrieval from retrospective file-level aggregation.

## Model and training objective

For an issue query q, a frozen Qwen3 embedding backbone supplies the last nonpadding-token representation h(q) in R^1024. The learned query representation is z(q) = normalize(W h(q) + b), with W in R^(256×1024) and b in R^256. Thus 262,400 parameters are trainable. Code vectors are existing fixed targets; training does not generate a new code encoder.

For a positive function vector v+ and repository-scoped candidate bank V, the contrastive objective is:

L(q) = −log[exp(cos(z(q),v+)/τ) / Σ(v∈V) exp(cos(z(q),v)/τ)].

The recorded temperature is 0.07. Training used ten epochs, batch size eight, learning rate 0.001, weight decay 0.0001, gradient clipping at 1.0, and seed 42. Queries were prefixed with the preserved retrieval instruction and limited to 1,024 tokens using right truncation and left padding. The backbone revision was `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`. Synthetic training queries were automatically accepted source-grounded examples, not human-verified historical bugs.

The recorded run contains 1,165 training rows, 782 candidate functions and 1,460 optimization steps. Epoch four was selected using validation MRR over all validation tasks (0.2844414253), retaining the earliest checkpoint on ties. The available copied training bundle instead contains 1,135 rows. Exact training reproduction remains unresolved; these counts must not be conflated.

## Evaluation and results

Function retrieval ranks fixed code-node candidates by cosine similarity. Any-Hit@k indicates at least one relevant function in the first k positions. Reciprocal rank is zero when no relevant target is retrieved. The final familiar group contains 65 tasks, of which 52 have mapped targets; the unseen group contains 48 tasks, of which 40 have mapped targets.

| Group | Tasks | Mapped | Hit@1 | Hit@5 | Hit@10 | MRR, all tasks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | 65 | 52 | 0 | 6 | 8 | 0.059199 |
| Unseen | 48 | 40 | 1 | 1 | 1 | 0.028866 |

The later exploratory file experiment assigns S(f) = max(v belonging to f) cos(z(q),v). Across 129 issues, it reports 5, 24 and 37 Any-Hit successes at 1, 5 and 10; MRR is 0.123112. These file metrics use a different task population and retrieval unit. They must not be interpreted as a controlled improvement over the function evaluation or as unseen generalization.

## Interpretation

The selected validation score did not translate into strong held-out function retrieval. Coverage gaps and the mismatch between synthetic training queries and real issue reports constrain interpretation. MAX aggregation exposes a file when any represented node scores highly, but cannot recover source omitted from the vector bank. These results motivate further controlled study rather than a claim that the projection surpasses lexical localization.

## Resource and provenance limits

The historical training summary records 27.010486 seconds. This is the saved runner wall-time field, not evidence of total data preparation, backbone setup, or complete research cost. Historical hardware and software compatibility must be established separately for reproduction. Saved run and evaluation JSON are retained unchanged under `results/`.

`source_manifest.json` records copied-file origins and hashes. Local bundles and the projection checkpoint remain outside Git. Existing historical documentation may refer to other training variants or obsolete paths. Packaging verified unit behavior and data preflight only; it did not repeat training, model inference, or the complete evaluation.

## Reproduction status

The historical result artifacts are preserved. The current training input mismatch prevents a claim of exact end-to-end reproduction. New retrieval requires a compatible existing code-vector bank and the pinned cached backbone. No developer labels enter the new retrieval entry point; labels in saved results are evaluation artifacts only.
