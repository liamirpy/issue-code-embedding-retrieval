"""Source-bound relationship checks for offline and generation decision gates.

Explicit structured assertions can be checked before query generation. These
checks never interpret arbitrary prose, call a model, or execute target source.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

# Re-export the original import surface for archival/offline callers.
from ..generation.relationship_schemas import (
    BranchContainsRaise, CallAlwaysRaises, CallInsideTry, ClaimId, CoOccurs,
    GuardId, HandlerContainsRaise, HandlerId, MutuallyExclusive, OperationId,
    OperationPresent, RelationshipClaim, RelationshipClaims, SelectionPair,
    TryId, UnderGuard,
)
from ..generation.troubleshooting_schemas import TroubleshootingDecision
from .source_relationships import build_relationship_registry
from .troubleshooting_evidence import decide_troubleshooting




VERIFICATION_SCOPE = (
    "Lexical containment and opposing outcomes of the specified guard on one "
    "branch selection only. No complete reachability, runtime exception, "
    "execution-order, dataflow, or natural-language proof. Different loop "
    "visits may choose different branches. Compatible guards do not prove "
    "co-occurrence. Facts are rebuilt from the target source, not supplied by "
    "the claimant. CO_OCCURS_IN_SAME_SELECTION and CALL_ALWAYS_RAISES are "
    "negative/unknown diagnostic probes, not supported generation templates."
)


def _check_claim(claim, registry: dict[str, Any]) -> dict[str, Any]:
    groups = {name: {fact["fact_id"]: fact for fact in registry[name]}
              for name in ("operations", "guards", "tries", "handlers")}
    references: list[tuple[str, str]] = []
    if isinstance(claim, OperationPresent):
        references = [("operations", claim.operation_id)]
    elif isinstance(claim, UnderGuard):
        references = [("operations", claim.operation_id), ("guards", claim.guard_id)]
    elif isinstance(claim, CallInsideTry):
        references = [("operations", claim.call_id), ("tries", claim.try_id)]
    elif isinstance(claim, HandlerContainsRaise):
        references = [("handlers", claim.handler_id), ("operations", claim.raise_id)]
    elif isinstance(claim, BranchContainsRaise):
        references = [("guards", claim.guard_id), ("operations", claim.raise_id)]
    elif isinstance(claim, SelectionPair):
        references = [("operations", claim.first_operation_id), ("operations", claim.second_operation_id), ("guards", claim.selection_id)]
    elif isinstance(claim, CallAlwaysRaises):
        references = [("operations", claim.call_id)]

    def result(status, reason, *, references_valid=True, witness=None):
        return {
            "claim_id": claim.claim_id, "relation": claim.relation,
            "status": status, "reason": reason,
            "references_valid": references_valid,
            "witness_fact_ids": witness if witness is not None else [ref for _, ref in references],
        }

    missing = [ref for group, ref in references if ref not in groups[group]]
    if missing:
        return result("UNKNOWN", "Unknown source fact references: " + ", ".join(missing), references_valid=False, witness=[])

    def required(operation, guard_id):
        return next((item["required_truth"] for item in operation["guard_requirements"]
                     if item["guard_id"] == guard_id), None)

    if isinstance(claim, OperationPresent):
        return result("SUPPORTED", "The source lexically contains this operation; reachability and runtime behavior are not proved.")

    if isinstance(claim, UnderGuard):
        operation = groups["operations"][claim.operation_id]
        truth = required(operation, claim.guard_id)
        if truth is None:
            return result("CONTRADICTED", "The operation is not lexically enclosed by this guard's branch; evaluating a test does not require its own outcome.")
        if truth != claim.required_truth:
            return result("CONTRADICTED", "The enclosing guard requires the opposite truth outcome.")
        return result("SUPPORTED", "The operation is lexically inside the specified guard outcome.")

    if isinstance(claim, CallInsideTry):
        operation = groups["operations"][claim.call_id]
        if operation["operation"] != "call":
            return result("CONTRADICTED", "The referenced operation is not a call.")
        if claim.try_id not in operation["try_ids"]:
            return result("CONTRADICTED", "The call is not lexically inside this try body; its handlers, else, and finally are separate suites.")
        return result("SUPPORTED", "The call is lexically inside this try body. Its runtime exceptions and handler matching are not proved.")

    if isinstance(claim, HandlerContainsRaise):
        operation = groups["operations"][claim.raise_id]
        if operation["operation"] != "raise":
            return result("CONTRADICTED", "The referenced operation is not a raise statement.")
        if claim.handler_id not in operation["handler_ids"]:
            return result("CONTRADICTED", "The raise statement is not lexically inside this exception handler.")
        return result("SUPPORTED", "The handler lexically contains this raise statement; execution of the handler or raise is not guaranteed.")

    if isinstance(claim, BranchContainsRaise):
        operation = groups["operations"][claim.raise_id]
        if operation["operation"] != "raise":
            return result("CONTRADICTED", "The referenced operation is not a raise statement.")
        truth = required(operation, claim.guard_id)
        if truth is None or truth != claim.required_truth:
            return result("CONTRADICTED", "This raise is not lexically inside the specified guard outcome.")
        return result("SUPPORTED", "This guard outcome lexically contains the raise; reaching it is not guaranteed.")

    if isinstance(claim, SelectionPair):
        first = groups["operations"][claim.first_operation_id]
        second = groups["operations"][claim.second_operation_id]
        left, right = required(first, claim.selection_id), required(second, claim.selection_id)
        opposite = left is not None and right is not None and left != right
        if opposite:
            if isinstance(claim, MutuallyExclusive):
                return result("SUPPORTED", "The operations require opposite outcomes of the same guard and cannot both occur during that branch selection. This is not a whole-invocation claim.")
            return result("CONTRADICTED", "The operations require opposite outcomes of the same guard. The claimed co-occurrence, necessary for the annotated sequence, is impossible during that branch selection.")
        return result("UNKNOWN", "No opposite outcomes are established for this selection. Compatible or absent requirements do not prove co-occurrence, exclusion, reachability, or execution order.")

    if isinstance(claim, CallAlwaysRaises):
        if groups["operations"][claim.call_id]["operation"] != "call":
            return result("CONTRADICTED", "The referenced operation is not a call.")
        return result("UNKNOWN", "The implemented analysis does not establish that this call always raises the named exception or what inputs it rejects.")
    raise ValueError("Unimplemented relationship claim")


def verify_relationship_claims(target: dict[str, Any], bundle: dict[str, Any] | RelationshipClaims) -> dict[str, Any]:
    """Rebuild trusted facts and check explicit claims; never parse NL assertions.

    Invalid or source-mismatched claims are UNKNOWN and cannot pass the gate.
    Invalid target source hashes/bounds raise the existing validation errors.
    """
    registry = build_relationship_registry(target)
    base = {
        "registry_id": registry["registry_id"], "scope": VERIFICATION_SCOPE,
        "natural_language_verified": False, "runtime_behavior_verified": False,
    }
    try:
        # Revalidate even a supplied model instance rather than trusting a
        # mutated instance or model_construct bypass of Pydantic validation.
        raw = bundle.model_dump(mode="json") if isinstance(bundle, RelationshipClaims) else bundle
        validated = RelationshipClaims.model_validate(raw)
    except ValidationError as error:
        return dict(base, overall_status="UNKNOWN", schema_valid=False,
                    references_valid=False, checks=[], issues=[str(error)])
    if validated.registry_id != registry["registry_id"]:
        return dict(base, overall_status="UNKNOWN", schema_valid=True,
                    references_valid=False, checks=[],
                    issues=["Claim registry does not match this function source identity"])
    checks = [_check_claim(claim, registry) for claim in validated.claims]
    statuses = {check["status"] for check in checks}
    overall = "CONTRADICTED" if "CONTRADICTED" in statuses else "UNKNOWN" if "UNKNOWN" in statuses else "SUPPORTED"
    return dict(base, overall_status=overall, schema_valid=True,
                references_valid=all(check["references_valid"] for check in checks),
                checks=checks, issues=[check["reason"] for check in checks if check["status"] != "SUPPORTED"])


def decide_structured_troubleshooting(query, target, source_checks, review, bundle) -> dict[str, Any]:
    """Compatibility gate: semantic approval cannot override these checks.

    Requires explicit claim annotations. Supported claims do not validate an
    attached prose rationale or certify the completeness of its annotation.
    """
    structural = verify_relationship_claims(target, bundle)
    decision = decide_troubleshooting(query, target, source_checks, review).model_dump(mode="json")
    if structural["overall_status"] == "CONTRADICTED":
        decision.update(status="REJECT_UNSUPPORTED", semantic_review_passed=False)
        decision["reasons"] = ["Deterministic source relationship contradiction"] + structural["issues"]
    elif structural["overall_status"] == "UNKNOWN":
        if decision["status"] != "REJECT_UNSUPPORTED":
            decision.update(status="REVIEW_AMBIGUOUS", semantic_review_passed=False)
        decision["reasons"] = ["Structural claims are unverified; semantic approval cannot establish them"] + structural["issues"] + decision["reasons"]
    return {
        "structural_verification": structural,
        "decision": TroubleshootingDecision.model_validate(decision).model_dump(mode="json"),
    }
