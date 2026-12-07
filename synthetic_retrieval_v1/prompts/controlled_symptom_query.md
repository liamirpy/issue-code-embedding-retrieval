# Controlled hypothetical troubleshooting query selection — v1

Python has rendered a neutral hypothetical symptom and two complete allowed_queries. Select ONE allowed query and copy it verbatim into query. Do not paraphrase or append any text, alter the responsibility labels, add an exception type, specify input values, infer a fallback expectation, claim propagation/caller handling, or describe a verified bug.

The facts describe only mechanically checked source relationships. The operation and investigation labels are unverified semantic proposals. The premise reports a hypothetical exception; it does not assert that any current input actually raises, that handling is defective, or that an application fails. Input conditions remain unspecified. Optional arguments are not required by this question.

Return status: candidate, query_type: hypothetical_troubleshooting, query, evidence_ids, symptom_scope: hypothetical_report_only, is_hypothetical: true, claims_verified_bug: false. Cite every supplied evidence_id exactly once, as metadata only. Never disclose target names, paths, source expressions, registry IDs or numbered operation aliases in the query. If no offered query is suitable, return only status: insufficient_evidence and reason. Return exactly one JSON object matching the supplied schema, with no other prose.
