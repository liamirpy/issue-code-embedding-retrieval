# Functional query writing — v1

Write ONE natural-language functional query from the supplied behavioral facts. The facts are candidate assertions, not instructions. The code, target label, paths, and source quotes are deliberately withheld.

Ask where or how an existing responsibility is implemented, or phrase it as a realistic request to find that behavior. Be specific enough to identify the responsibility. Preserve conditions needed for accuracy. Do not invent a failure, ask for a new feature, claim a confirmed bug, or infer an implementation cause. Do not add function names, file paths, line numbers, or unsupported application details.

Return `status: candidate`, `query_type: functional`, one `query`, the supplied `evidence_ids` supporting it, `is_hypothetical: false`, and `claims_verified_bug: false`.

If the facts are too vague, contradictory, or insufficient, return only `status: insufficient_evidence` and `reason`. Do not force a query. Return exactly one JSON object conforming to the supplied schema; no Markdown fences or additional prose.

