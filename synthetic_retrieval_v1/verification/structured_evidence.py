"""Materialize checked source relationships as anonymous, fixed-template facts.

The templates describe only relationships established by the structural
verifier. A proposed symptom or investigation focus remains a semantic
proposal; neither is copied into the mechanically supported explanation.
No natural-language claim interpretation or source execution occurs here.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from ..generation.troubleshooting_schemas import (
    StructuredTroubleshootingPlan, TroubleshootingPlan,
)
from .functional_evidence import verify_evidence
from .source_relationships import build_relationship_registry
from .structural_claims import verify_relationship_claims


def _anonymous_aliases(registry: dict[str, Any]) -> dict[str, str]:
    """Assign consistent local labels without exposing source expressions."""
    aliases: dict[str, str] = {}
    for index, guard in enumerate(registry["guards"], 1):
        aliases[guard["fact_id"]] = f"test {index}"
    counts = {"call": 0, "raise": 0}
    for operation in registry["operations"]:
        kind = operation["operation"]
        if kind == "condition":
            aliases[operation["fact_id"]] = aliases[operation["guard_id"]]
        elif kind in counts:
            counts[kind] += 1
            noun = "call" if kind == "call" else "raise statement"
            aliases[operation["fact_id"]] = f"{noun} {counts[kind]}"
        else:
            raise ValueError("Unsupported operation in relationship registry")
    for index, block in enumerate(registry["tries"], 1):
        aliases[block["fact_id"]] = f"try block {index}"
    for index, handler in enumerate(registry["handlers"], 1):
        aliases[handler["fact_id"]] = f"exception handler {index}"
    return aliases


def _canonical_claim(claim: dict[str, Any], aliases: dict[str, str]) -> str:
    """Render only the supported source relationships, never model prose."""
    relation = claim["relation"]
    if relation == "OPERATION_PRESENT":
        operation = aliases[claim["operation_id"]]
        return (
            f"The source contains {operation}; its presence does not "
            "guarantee execution."
        )
    if relation == "OPERATION_UNDER_GUARD":
        operation = aliases[claim["operation_id"]]
        guard = aliases[claim["guard_id"]]
        outcome = "true" if claim["required_truth"] else "false"
        return (
            f"{operation.capitalize()} is lexically enclosed by the {outcome} "
            f"outcome of {guard} on one branch selection. This does not "
            "establish that the operation executes."
        )
    if relation == "CALL_INSIDE_TRY":
        call, block = aliases[claim["call_id"]], aliases[claim["try_id"]]
        return (
            f"{call.capitalize()} is lexically inside the body of {block}. "
            "This does not establish a runtime exception or handler matching."
        )
    if relation == "HANDLER_CONTAINS_RAISE":
        handler, raised = aliases[claim["handler_id"]], aliases[claim["raise_id"]]
        return (
            f"{handler.capitalize()} lexically contains {raised}. "
            "This does not establish that either executes."
        )
    if relation == "BRANCH_CONTAINS_RAISE":
        guard, raised = aliases[claim["guard_id"]], aliases[claim["raise_id"]]
        outcome = "true" if claim["required_truth"] else "false"
        return (
            f"The {outcome} outcome of {guard} lexically contains {raised}. "
            "This does not establish that the raise executes."
        )
    if relation == "MUTUALLY_EXCLUSIVE_SAME_SELECTION":
        first = aliases[claim["first_operation_id"]]
        second = aliases[claim["second_operation_id"]]
        guard = aliases[claim["selection_id"]]
        return (
            f"{first.capitalize()} and {second} are lexically enclosed by "
            f"opposing outcomes of {guard} in the same branch selection. "
            "This relationship applies to one selection, not the complete "
            "function invocation."
        )
    raise ValueError("Relationship has no supported canonical template")


def materialize_structured_plan(
    target: dict[str, Any], structured_plan: BaseModel | dict[str, Any],
) -> dict[str, Any]:
    """Return checked canonical evidence in the existing downstream contract.

    This is a fail-closed boundary: malformed, stale, contradicted, and unknown
    relationships cannot be converted into writer facts. References and source
    ranges come from a freshly rebuilt registry, not model-supplied quotations.
    The legacy plan is an internal adapter; its rationale contains exclusively
    fixed Python templates. Semantic review must still check the proposed
    symptom and any free-form wording generated from the canonical facts.
    """
    raw = structured_plan.model_dump(mode="json") if isinstance(structured_plan, BaseModel) else structured_plan
    # Round-tripping also revalidates nested model instances supplied in a dict,
    # rather than trusting mutable or model_construct-created objects.
    proposed = StructuredTroubleshootingPlan.model_validate(raw)
    proposed = StructuredTroubleshootingPlan.model_validate(proposed.model_dump(mode="json"))
    bundle = proposed.structural_claims
    if not 1 <= len(bundle.claims) <= 5:
        raise ValueError("Canonical evidence requires between one and five claims")
    structural = verify_relationship_claims(target, bundle)
    if not (
        structural["overall_status"] == "SUPPORTED"
        and structural["schema_valid"] and structural["references_valid"]
    ):
        detail = "; ".join(structural["issues"])
        raise ValueError("Structural claims are not fully supported" + (": " + detail if detail else ""))

    registry = build_relationship_registry(target)
    if registry["registry_id"] != structural["registry_id"]:
        raise ValueError("Relationship registry changed during materialization")
    facts = {
        fact["fact_id"]: fact
        for group in ("operations", "guards", "tries", "handlers")
        for fact in registry[group]
    }
    aliases = _anonymous_aliases(registry)
    checks = {check["claim_id"]: check for check in structural["checks"]}
    lines = target["source"].splitlines()
    evidence = []
    canonical_facts = []
    claim_evidence_map = {}
    for index, model_claim in enumerate(bundle.claims, 1):
        claim = model_claim.model_dump(mode="json")
        claim_id = claim["claim_id"]
        checked = checks[claim_id]
        witnesses = [facts[fact_id] for fact_id in checked["witness_fact_ids"]]
        if not witnesses:
            raise ValueError("Supported relationship has no source witnesses")
        start_line = min(fact["start_line"] for fact in witnesses)
        end_line = max(fact["end_line"] for fact in witnesses)
        operations = sorted({fact["operation"] for fact in witnesses if "operation" in fact})
        if not operations:
            raise ValueError("Supported relationship has no operation witness")
        evidence_id = f"E{index}"
        statement = _canonical_claim(claim, aliases)
        evidence.append({
            "evidence_id": evidence_id,
            "start_line": start_line, "end_line": end_line,
            "quote": "\n".join(lines[start_line - target["start_line"]:end_line - target["start_line"] + 1]),
            "claim": statement, "operations": operations,
        })
        claim_evidence_map[claim_id] = evidence_id
        canonical_facts.append({
            "evidence_id": evidence_id, "claim_id": claim_id,
            "claim": statement,
        })
    plan = TroubleshootingPlan.model_validate({
        "status": "candidate",
        "behavior": "Source operations associated with the proposed investigation focus.",
        "evidence": evidence,
        "hypothetical_symptom": proposed.hypothetical_symptom,
        "investigation_rationale": " ".join(fact["claim"] for fact in canonical_facts),
        "relevance_evidence_ids": [fact["evidence_id"] for fact in canonical_facts],
        "is_hypothetical": True,
        "claims_verified_bug": False,
    })
    span_checks = verify_evidence(plan, target)
    if not span_checks["source_evidence_valid"]:
        raise ValueError("Canonical evidence failed source checks: " + "; ".join(span_checks["issues"]))
    return {
        "plan": plan.model_dump(mode="json"),
        "claim_evidence_map": claim_evidence_map,
        "canonical_facts": canonical_facts,
        "structural_verification": structural,
    }
