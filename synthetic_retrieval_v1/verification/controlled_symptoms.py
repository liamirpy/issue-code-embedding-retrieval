"""Build neutral hypothetical observations and enforce complete query templates.

Only event-reference identity, source relationships, signature syntax and exact
template preservation are checked mechanically. Slot meanings, event occurrence,
cause, exception identity/matching, and caller handling remain unverified.
"""

from __future__ import annotations

import ast
import copy

from ..generation.controlled_symptom_schemas import (
    ControlledTroubleshootingDecision, ControlledTroubleshootingPlan,
    ControlledTroubleshootingQuery, ControlledTroubleshootingReview,
    SymptomMaterialization,
)
from ..generation.troubleshooting_schemas import StructuredTroubleshootingPlan
from .source_relationships import build_relationship_registry
from .structural_claims import decide_structured_troubleshooting, verify_relationship_claims
from .structured_evidence import materialize_structured_plan


def _signature_qualification(target):
    root = ast.parse(target["source"]).body[0]
    args = root.args
    positional = args.posonlyargs + args.args
    split = len(positional) - len(args.defaults)
    return {
        "scope": "target_signature_syntax_only",
        "required_parameters": [a.arg for a in positional[:split]] + [
            a.arg for a, default in zip(args.kwonlyargs, args.kw_defaults) if default is None
        ],
        "defaulted_parameters": [a.arg for a in positional[split:]] + [
            a.arg for a, default in zip(args.kwonlyargs, args.kw_defaults) if default is not None
        ],
        "variadic_parameters": [a.arg for a in (args.vararg, args.kwarg) if a is not None],
        "input_conditions": "unspecified",
    }


def materialize_controlled_plan(target, plan):
    raw = plan.model_dump(mode="json") if hasattr(plan, "model_dump") else plan
    proposed = ControlledTroubleshootingPlan.model_validate(raw)
    registry = build_relationship_registry(target)
    structural = verify_relationship_claims(target, proposed.structural_claims)
    if structural["overall_status"] != "SUPPORTED":
        raise ValueError("Controlled symptom requires supported source relationships")
    selection = proposed.symptom_selection
    operations = {op["fact_id"]: op for op in registry["operations"]}
    operation = operations.get(selection.operation_id)
    if operation is None or operation["operation"] not in {"call", "raise"}:
        raise ValueError("Hypothetical exception event must reference a known call or raise operation")
    by_id = {item["claim_id"]: item for item in structural["checks"]}
    if any(selection.operation_id not in by_id[claim_id]["witness_fact_ids"]
           for claim_id in selection.evidence_claim_ids):
        raise ValueError("Every symptom evidence claim must witness the selected source operation")
    symptom = f"If an exception is reported during {selection.operation_description}"
    canonical = SymptomMaterialization.model_validate({
        "event": selection.event, "registry_id": registry["registry_id"],
        "operation_reference": operation,
        "evidence_claim_ids": selection.evidence_claim_ids,
        "evidence_ids": [f"E{index}" for index, claim in enumerate(proposed.structural_claims.claims, 1)
                         if claim.claim_id in selection.evidence_claim_ids],
        "operation_description": selection.operation_description,
        "investigation_focus": proposed.investigation_focus,
        "signature_qualification": _signature_qualification(target),
        "hypothetical_symptom": symptom,
        "allowed_queries": [
            f"{symptom}, where should I investigate {proposed.investigation_focus}?",
            f"{symptom}, which part should I inspect for {proposed.investigation_focus}?",
        ],
        "event_reference_bound": True, "runtime_behavior_verified": False,
        "natural_language_verified": False, "scope": "hypothetical_report_only",
    })
    adapter = StructuredTroubleshootingPlan.model_validate({
        "status": "candidate", "hypothetical_symptom": symptom,
        "investigation_focus": proposed.investigation_focus,
        "structural_claims": proposed.structural_claims.model_dump(mode="json"),
        "is_hypothetical": True, "claims_verified_bug": False,
    })
    rendered = materialize_structured_plan(target, adapter)
    rendered["symptom_materialization"] = canonical.model_dump(mode="json")
    return rendered


def controlled_writer_payload(rendered):
    facts = SymptomMaterialization.model_validate(rendered["symptom_materialization"])
    return {
        "hypothetical_symptom": facts.hypothetical_symptom,
        "investigation_focus": facts.investigation_focus,
        "allowed_queries": facts.allowed_queries,
        "facts": copy.deepcopy(rendered["canonical_facts"]),
        "symptom_scope": facts.scope,
        "is_hypothetical": True, "claims_verified_bug": False,
        "input_scope": "Input conditions are unspecified. Optional arguments are not required. No filtering, omitted-value behavior or particular fallback is asserted.",
        "fact_scope": "Only source relationships, event-reference identity, and template syntax are mechanically checked. Responsibility labels remain semantic proposals. No runtime exception, cause, matching, propagation or caller handling is established. Select one complete allowed question verbatim, without additions.",
    }


def controlled_review_payload(base_payload, rendered):
    if "controlled_symptom" in base_payload:
        raise ValueError("Review payload already contains controlled symptom metadata")
    payload = copy.deepcopy(base_payload)
    payload["controlled_symptom"] = SymptomMaterialization.model_validate(
        rendered["symptom_materialization"],
    ).model_dump(mode="json")
    payload["warning"] += (
        " The event is a hypothetical report only, not source-proved occurrence or propagation. "
        "Operation/focus labels remain semantic proposals and must be assessed against source. "
        "Signature defaults show syntactic omittability only, not filtering, valid None values, "
        "helper argument binding, or reachability. No input preconditions are asserted."
    )
    return payload


def verify_controlled_query(query, rendered):
    raw = query.model_dump(mode="json") if hasattr(query, "model_dump") else query
    candidate = ControlledTroubleshootingQuery.model_validate(raw)
    facts = SymptomMaterialization.model_validate(rendered["symptom_materialization"])
    if candidate.query not in facts.allowed_queries:
        raise ValueError("Controlled question must exactly match a complete Python-rendered allowed query")
    if not set(facts.evidence_ids) <= set(candidate.evidence_ids):
        raise ValueError("Controlled question must cite the selected symptom source evidence")


def decide_controlled_troubleshooting(query, target, checks, review, structured_claims, rendered):
    verify_controlled_query(query, rendered)
    reviewed = ControlledTroubleshootingReview.model_validate(review.model_dump(mode="json") if hasattr(review, "model_dump") else review)
    gated = decide_structured_troubleshooting(query, target, checks, reviewed, structured_claims)
    decision = gated["decision"]
    support = reviewed.controlled_symptom_support
    if support != "supported":
        if support == "unsupported":
            decision["status"] = "REJECT_UNSUPPORTED"
        elif decision["status"] != "REJECT_UNSUPPORTED":
            decision["status"] = "REVIEW_AMBIGUOUS"
        decision["semantic_review_passed"] = False
        decision["reasons"] = ["Controlled symptom or responsibility labels are " + support] + decision["reasons"]
    return ControlledTroubleshootingDecision.model_validate({
        **decision, "contract_version": 3,
        "structural_status": gated["structural_verification"]["overall_status"],
        "symptom_source_bound": rendered["symptom_materialization"]["event_reference_bound"],
        "query_template_preserved": True, "controlled_symptom_supported": support == "supported",
        "runtime_behavior_verified": False, "natural_language_verified": False,
    })
