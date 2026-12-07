"""One grounded query: analyze, anonymize, verify, review, decide, and export.

Default execution previews locally. --execute --context-reviewed enables at
most three model calls for one function, with no retries or repository tests.
Each live run gets a new directory and preserves raw outputs before validation.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable
from uuid import uuid4

import yaml
from pydantic import ValidationError

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from synthetic_retrieval_v1.generation.functional_schemas import (
    Abstention, FunctionalDecision, FunctionalSample, PLAN_ADAPTER, QUERY_ADAPTER,
    BehaviorPlan, GroundedDecision, GroundedSample, SemanticReview,
)
from synthetic_retrieval_v1.generation.functional_guard_schemas import (
    FUNCTIONAL_V2_PLAN_ADAPTER, GuardedFunctionalDecision, GuardedFunctionalPlan,
    GuardedFunctionalSample,
)
from synthetic_retrieval_v1.verification.functional_guards import (
    verify_functional_guards, materialize_functional_guards,
)
from synthetic_retrieval_v1.generation.edge_case_schemas import (
    EDGE_PLAN_ADAPTER, EDGE_QUERY_ADAPTER, EdgeCaseDecision, EdgeCasePlan, EdgeCaseReview,
    EdgeCaseSample,
)
from synthetic_retrieval_v1.generation.edge_operation_schemas import (
    EDGE_V2_PLAN_ADAPTER, OperationEdgePlan, EdgeV2Decision, EdgeV2Sample,
)
from synthetic_retrieval_v1.generation.edge_scope_schemas import (
    SCOPED_EDGE_PLAN_ADAPTER, SCOPED_EDGE_QUERY_ADAPTER, ScopedEdgeReview,
    ScopedEdgeDecision, ScopedEdgeSample, SCOPE_KIND, SCOPE_PREFIX,
)
from synthetic_retrieval_v1.verification.edge_scope import (
    materialize_scoped_edge, scope_payload, decide_scoped_edge,
)
from synthetic_retrieval_v1.generation.troubleshooting_schemas import (
    STRUCTURED_TROUBLESHOOTING_PLAN_ADAPTER, TROUBLESHOOTING_QUERY_ADAPTER,
    StructuredTroubleshootingDecision, StructuredTroubleshootingSample,
    TroubleshootingDecision, TroubleshootingPlan, TroubleshootingReview,
)
from synthetic_retrieval_v1.generation.controlled_symptom_schemas import (
    CONTROLLED_TROUBLESHOOTING_PLAN_ADAPTER, CONTROLLED_TROUBLESHOOTING_QUERY_ADAPTER,
    ControlledTroubleshootingDecision, ControlledTroubleshootingReview,
    ControlledTroubleshootingSample,
)
from synthetic_retrieval_v1.verification.controlled_symptoms import (
    materialize_controlled_plan, controlled_writer_payload, controlled_review_payload,
    verify_controlled_query, decide_controlled_troubleshooting,
)
from synthetic_retrieval_v1.generation.model_client import (
    count_input_tokens, execution_settings, json_sha256, parse_generated_json,
    request_json,
)
from synthetic_retrieval_v1.generation.prepare_context import prepare, project_path, sha256_file
from synthetic_retrieval_v1.generation.review_payload import compact_source_checks
from synthetic_retrieval_v1.generation.analysis_payload import (
    OPERATION_TABLE_ENCODING, compact_analysis_input, compact_operation_table,
    expand_analysis_input,
)
from synthetic_retrieval_v1.verification.functional_evidence import (
    EXECUTION_CONDITION_SCOPE, decide, identifier_leaks, operation_inventory,
    verify_evidence,
)
from synthetic_retrieval_v1.verification.edge_case_evidence import (
    decide_edge_case, verify_edge_evidence,
)
from synthetic_retrieval_v1.verification.string_replacements import literal_replacement_inventory
from synthetic_retrieval_v1.verification.exception_handlers import exception_handler_inventory
from synthetic_retrieval_v1.verification.edge_operations import (
    build_edge_operation_registry, materialize_edge_operation_plan,
)
from synthetic_retrieval_v1.verification.source_relationships import build_relationship_registry
from synthetic_retrieval_v1.verification.structural_claims import (
    decide_structured_troubleshooting, verify_relationship_claims,
)
from synthetic_retrieval_v1.verification.structured_evidence import materialize_structured_plan


STAGES = ("analysis", "query", "review")
FUNCTIONAL_REVIEW_SCOPE = "full_analysis_v1"


def functional_review_input(payload: dict[str, Any], analysis: dict[str, Any]) -> dict[str, Any]:
    """Expose every anonymous writer claim to the opted-in functional review."""
    if "analysis_proposal" in payload:
        raise ValueError("Functional review already contains an analysis proposal")
    plan = PLAN_ADAPTER.validate_python(analysis)
    if isinstance(plan, Abstention):
        raise ValueError("An abstention cannot supply a functional review proposal")
    result = copy.deepcopy(payload)
    result["analysis_proposal"] = {
        "behavior": plan.behavior,
        "evidence_claims": [
            {"evidence_id": item.evidence_id, "claim": item.claim}
            for item in plan.evidence
        ],
    }
    return result


def build_request_messages(
    prompt_text: str, response_schema: dict[str, Any], user_payload: dict[str, Any],
    *, query_type: str,
) -> list[dict[str, str]]:
    """Share live/preflight messages; compact structured analyst JSON losslessly."""
    payload_text = (
        json.dumps(user_payload, ensure_ascii=False, separators=(",", ":"))
        if query_type == "hypothetical_troubleshooting" or (query_type in {"edge_case", "functional"} and "operation_registry" in user_payload)
        else json.dumps(user_payload, ensure_ascii=False, indent=2)
    )
    return [
        {"role": "system", "content": prompt_text + "\n\nRequired JSON schema:\n" + json.dumps(response_schema, ensure_ascii=False)},
        {"role": "user", "content": payload_text},
    ]


def contracts(query_type: str, generation_contract_version: int | None = None):
    """Keep category-specific validation while sharing transport and control flow."""
    version = generation_contract_version if generation_contract_version is not None else (2 if query_type == "hypothetical_troubleshooting" else 1)
    if type(version) is not int or version not in (1, 2, 3):
        raise ValueError("Unsupported generation contract version")
    if query_type == "functional":
        if version == 3:
            raise ValueError("Functional generation supports contracts 1 and 2")
        if version == 2:
            return FUNCTIONAL_V2_PLAN_ADAPTER, QUERY_ADAPTER, SemanticReview, GuardedFunctionalDecision, GuardedFunctionalSample
        return PLAN_ADAPTER, QUERY_ADAPTER, SemanticReview, FunctionalDecision, FunctionalSample
    if query_type == "edge_case":
        if version == 3:
            return SCOPED_EDGE_PLAN_ADAPTER, SCOPED_EDGE_QUERY_ADAPTER, ScopedEdgeReview, ScopedEdgeDecision, ScopedEdgeSample
        if version == 2:
            return EDGE_V2_PLAN_ADAPTER, EDGE_QUERY_ADAPTER, EdgeCaseReview, EdgeV2Decision, EdgeV2Sample
        return EDGE_PLAN_ADAPTER, EDGE_QUERY_ADAPTER, EdgeCaseReview, EdgeCaseDecision, EdgeCaseSample
    if query_type == "hypothetical_troubleshooting":
        if version == 3:
            return (
                CONTROLLED_TROUBLESHOOTING_PLAN_ADAPTER, CONTROLLED_TROUBLESHOOTING_QUERY_ADAPTER,
                ControlledTroubleshootingReview, ControlledTroubleshootingDecision, ControlledTroubleshootingSample,
            )
        if version != 2:
            raise ValueError("Troubleshooting generation supports contracts 2 and 3")
        return (
            STRUCTURED_TROUBLESHOOTING_PLAN_ADAPTER, TROUBLESHOOTING_QUERY_ADAPTER,
            TroubleshootingReview, StructuredTroubleshootingDecision, StructuredTroubleshootingSample,
        )
    raise ValueError(f"Unsupported query category: {query_type}")


def numbered_source(target: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"line": target["start_line"] + index, "text": line}
        for index, line in enumerate(target["source"].splitlines())
    ]


def _snapshot_identity(packet):
    return {
        "snapshot_task_id": packet["model_input"].get("snapshot_task_id"),
        "base_commit": packet["model_input"].get("task_base_commit"),
        "snapshot_sha256": packet["provenance"].get("snapshot_sha256"),
    }


def analysis_input(
    packet: dict[str, Any], *, query_type: str = "functional",
    generation_contract_version: int | None = None,
) -> dict[str, Any]:
    if query_type == "hypothetical_troubleshooting":
        value = {
            "source_context": packet["model_input"],
            "numbered_target_source": numbered_source(packet["model_input"]["target"]),
            "target_relationship_registry": build_relationship_registry(packet["model_input"]["target"]),
        }
        if generation_contract_version == 3:
            value["controlled_symptom_contract"] = {
                "event": "exception_reported", "input_conditions": "unspecified",
                "operation_kinds": ["call", "raise"],
                "scope": "Select a source operation and supported witness claims. Python builds a hypothetical report; source presence does not prove an exception. Operation and focus labels remain semantic proposals. No free symptom, input requirement, expected fallback, cause or propagation assertion is accepted.",
            }
        return value
    value = {
        "source_context": packet["model_input"],
        "numbered_target_source": numbered_source(packet["model_input"]["target"]),
        "target_ast_operations": operation_inventory(packet["model_input"]["target"]),
        "execution_condition_scope": EXECUTION_CONDITION_SCOPE,
    }
    if query_type == "edge_case":
        value["target_literal_string_replacements"] = literal_replacement_inventory(
            packet["model_input"]["target"], packet["model_input"],
        )
        value["target_exception_handlers"] = exception_handler_inventory(packet["model_input"]["target"])
        if generation_contract_version in (2, 3):
            registry = build_edge_operation_registry(packet["model_input"]["target"], _snapshot_identity(packet))
            value["target_ast_operations"] = registry["operations"]
            value["operation_registry"] = {key: item for key, item in registry.items() if key != "operations"}
    if query_type == "functional" and generation_contract_version == 2:
        registry = build_edge_operation_registry(packet["model_input"]["target"], _snapshot_identity(packet))
        value["target_ast_operations"] = registry["operations"]
        value["operation_registry"] = {key: item for key, item in registry.items() if key != "operations"}
    return compact_analysis_input(value)


def _functional_guard_writer_payload(plan):
    return {
        "behavior": plan.behavior,
        "facts": [{"evidence_id": e.evidence_id, "claim": e.claim} for e in plan.evidence],
        "proposal_scope": "Behavior is an unverified responsibility proposal. Facts establish lexical structure only. Write one broad functional responsibility question, without inventing execution guarantees, helper results, causal claims, or numbered technical aliases. Cite every supplied evidence ID. Paraphrases do not inherit structural verification.",
    }


def _functional_guard_review_payload(packet, operation_plan, plan, query, checks, rendered):
    return {
        "candidate": query.model_dump(mode="json"), "source_context": packet["model_input"],
        "checked_evidence": [e.model_dump(mode="json") for e in plan.evidence],
        "static_evidence_checks": checks,
        "semantic_proposals": {"behavior": operation_plan.behavior},
        "structural_verification": rendered["structural_verification"],
        "structural_explanation": rendered["structural_explanation"],
        "warning": "Structural support proves source identity and necessary lexical guard selections only. Runtime reachability, current values, helper semantics, dataflow, and all natural-language proposals remain unverified. Broad questions and their explanations require separate semantic assessment.",
    }


def _edge_review_payload(packet, plan, query, checks, operation_plan=None, operation_resolution=None):
    payload = {
        "candidate": query.model_dump(mode="json"),
        "source_context": packet["model_input"],
        "checked_evidence": [item.model_dump(mode="json") for item in plan.evidence if item.evidence_id in query.evidence_ids],
        "static_evidence_checks": checks,
        "warning": "Spans, operation membership, and enclosing branch requirements are checked; natural-language claims and complete execution paths remain unverified.",
        "proposed_edge_case": {
            "edge_condition": plan.edge_condition, "expected_outcome": plan.expected_outcome,
            "condition_evidence_ids": plan.condition_evidence_ids,
            "outcome_evidence_ids": plan.outcome_evidence_ids,
            "evidence_route": plan.evidence_route,
            "literal_replacement": plan.literal_replacement.model_dump(mode="json") if plan.literal_replacement else None,
            "exception_handler": plan.exception_handler.model_dump(mode="json") if plan.exception_handler else None,
        },
    }
    if operation_plan is not None:
        payload["operation_selection"] = operation_plan.operation_selection.model_dump(mode="json")
        payload["operation_resolution"] = operation_resolution
        payload["semantic_proposals"] = {
            key: getattr(operation_plan, key) for key in ("behavior", "edge_condition", "expected_outcome")
        }
        payload["warning"] += " Selected IDs prove source identity and necessary lexical relationships only. Behavior, condition, and expected outcome are unverified semantic proposals. Selecting assignments does not prove dataflow or exact error-message values."
    return payload


def _edge_writer_payload(plan, operation_plan=None):
    payload = {
        "behavior": plan.behavior,
        "facts": [{"evidence_id": item.evidence_id, "claim": item.claim} for item in plan.evidence],
        "edge_condition": plan.edge_condition, "expected_outcome": plan.expected_outcome,
        "condition_evidence_ids": plan.condition_evidence_ids,
        "outcome_evidence_ids": plan.outcome_evidence_ids,
    }
    if operation_plan is not None:
        payload["proposal_scope"] = "Behavior, edge condition, and expected outcome are unverified semantic proposals. Facts describe only source-derived lexical structure; retain qualifications and do not invent a cause or verified defect. Cite every supplied evidence ID, including supporting evidence."
    return payload


def _troubleshooting_review_payload(
    packet, plan, structured_plan, query, source_checks,
    structural_verification, claim_evidence_map,
) -> dict[str, Any]:
    """One construction path for review and export-time input binding."""
    return {
        "candidate": query.model_dump(mode="json"),
        "source_context": packet["model_input"],
        "checked_evidence": [
            item.model_dump(mode="json") for item in plan.evidence
            if item.evidence_id in query.evidence_ids
        ],
        "static_evidence_checks": compact_source_checks(source_checks),
        "warning": "Spans, operation membership, and enclosing branch requirements are checked; natural-language claims and complete execution paths remain unverified.",
        "structural_claims": structured_plan.structural_claims.model_dump(mode="json"),
        "structural_verification": structural_verification,
        "claim_evidence_map": claim_evidence_map,
        "proposed_troubleshooting": {
            "hypothetical_symptom": plan.hypothetical_symptom,
            "investigation_focus": structured_plan.investigation_focus,
            "investigation_rationale": plan.investigation_rationale,
            "relevance_evidence_ids": plan.relevance_evidence_ids,
            "is_hypothetical": True, "claims_verified_bug": False,
        },
    }


def grounded_pipeline(
    packet: dict[str, Any], ask: Callable[[str, dict[str, Any]], dict[str, Any]],
    state: dict[str, Any] | None = None, *, query_type: str = "functional",
    generation_contract_version: int | None = None,
) -> dict[str, Any]:
    """The callback supplies model dictionaries; validation and policy stay here."""
    state = state if state is not None else {}
    target = packet["model_input"]["target"]
    plan_adapter, query_adapter, review_model, decision_model, _ = contracts(query_type, generation_contract_version)
    edge = query_type == "edge_case"
    edge_v2 = edge and generation_contract_version in (2, 3)
    scoped_edge = edge and generation_contract_version == 3
    functional_v2 = query_type == "functional" and generation_contract_version == 2
    troubleshooting = query_type == "hypothetical_troubleshooting"
    controlled_troubleshooting = troubleshooting and generation_contract_version == 3
    if edge_v2 or functional_v2 or controlled_troubleshooting:
        state["generation_contract_version"] = generation_contract_version

    def finish(decision: GroundedDecision) -> dict[str, Any]:
        if functional_v2:
            decision = decision_model.model_validate({
                **decision.model_dump(mode="json"), "contract_version": 2,
                "structural_status": state.get("structural_verification", {}).get("overall_status"),
            })
        if troubleshooting:
            decision = decision_model.model_validate({
                **decision.model_dump(mode="json"), "contract_version": 3 if controlled_troubleshooting else 2,
                "structural_status": state.get("structural_verification", {}).get("overall_status"),
                **({
                    "symptom_source_bound": state.get("symptom_materialization", {}).get("event_reference_bound", False),
                    "query_template_preserved": state.get("query_template_preserved", False),
                    "controlled_symptom_supported": state.get("semantic_review", {}).get("controlled_symptom_support") == "supported",
                } if controlled_troubleshooting else {}),
            })
        if edge:
            decision = decision_model.model_validate({
                **decision.model_dump(mode="json"),
                "evidence_route": state.get("analysis", {}).get("evidence_route"),
                "literal_replacement_verified": state.get("source_checks", {}).get("edge_case_checks", {}).get("literal_replacement_verified", False),
                "exception_handler_verified": state.get("source_checks", {}).get("edge_case_checks", {}).get("exception_handler_verified", False),
                **({"contract_version": generation_contract_version, "operation_selection_verified": state.get("operation_resolution", {}).get("overall_status") == "SUPPORTED"} if edge_v2 else {}),
                **({"execution_scope": state.get("execution_scope", {}).get("kind"),
                    "scope_preserved": state.get("candidate", {}).get("execution_scope") == SCOPE_KIND and state.get("candidate", {}).get("query", "").startswith(SCOPE_PREFIX),
                    "execution_scope_supported": state.get("semantic_review", {}).get("execution_scope_support") == "supported"} if scoped_edge else {}),
            })
        state["decision"] = decision.model_dump(mode="json")
        return state

    try:
        plan = plan_adapter.validate_python(ask("analysis", analysis_input(packet, query_type=query_type, generation_contract_version=generation_contract_version)))
        state["analysis"] = plan.model_dump(mode="json")
        if isinstance(plan, Abstention):
            return finish(decision_model(status="INSUFFICIENT_EVIDENCE", reasons=[plan.reason]))
        functional_plan = plan if functional_v2 else None
        if functional_v2:
            verified = verify_functional_guards(target, plan, _snapshot_identity(packet))
            state["structural_verification"] = verified
            if verified["overall_status"] != "SUPPORTED":
                status = "REVIEW_AMBIGUOUS" if verified["overall_status"] == "UNKNOWN" else "REJECT_UNSUPPORTED"
                return finish(decision_model(status=status, reasons=verified["issues"]))
            rendered = materialize_functional_guards(target, plan, _snapshot_identity(packet))
            for key in ("canonical_facts", "structural_explanation"):
                state[key] = rendered[key]
            state["grounded_analysis"] = rendered["plan"]
            plan = BehaviorPlan.model_validate(rendered["plan"])
        structured_plan = plan if troubleshooting else None
        operation_plan = plan if isinstance(plan, OperationEdgePlan) else None
        if scoped_edge:
            try:
                rendered = materialize_scoped_edge(target, plan, _snapshot_identity(packet))
            except ValueError as error:
                state["operation_resolution"] = {"overall_status": "UNSUPPORTED", "issues": [str(error)]}
                return finish(decision_model(status="REJECT_UNSUPPORTED", reasons=[str(error)]))
            state["grounded_analysis"] = rendered["plan"]
            state["canonical_facts"] = rendered["canonical_facts"]
            state["execution_scope"] = rendered["execution_scope"]
            if "operation_resolution" in rendered:
                state["operation_resolution"] = rendered["operation_resolution"]
            plan = EdgeCasePlan.model_validate(rendered["plan"])
        elif operation_plan is not None:
            try:
                rendered = materialize_edge_operation_plan(target, operation_plan, _snapshot_identity(packet))
            except ValueError as error:
                state["operation_resolution"] = {"overall_status": "UNSUPPORTED", "issues": [str(error)]}
                return finish(decision_model(status="REJECT_UNSUPPORTED", reasons=[str(error)]))
            state["grounded_analysis"] = rendered["plan"]
            state["canonical_facts"] = rendered["canonical_facts"]
            state["operation_resolution"] = rendered["operation_resolution"]
            plan = EdgeCasePlan.model_validate(rendered["plan"])
        if troubleshooting:
            structural = verify_relationship_claims(target, structured_plan.structural_claims)
            state["structural_verification"] = structural
            if structural["overall_status"] != "SUPPORTED":
                status = "REJECT_UNSUPPORTED" if structural["overall_status"] == "CONTRADICTED" else "REVIEW_AMBIGUOUS"
                return finish(decision_model(
                    status=status,
                    reasons=["Structural claims must pass before query writing"] + structural["issues"],
                ))
            rendered = (materialize_controlled_plan(target, structured_plan) if controlled_troubleshooting
                        else materialize_structured_plan(target, structured_plan))
            if controlled_troubleshooting:
                state["symptom_materialization"] = rendered["symptom_materialization"]
            state["grounded_analysis"] = rendered["plan"]
            state["claim_evidence_map"] = rendered["claim_evidence_map"]
            state["canonical_facts"] = rendered["canonical_facts"]
            plan = TroubleshootingPlan.model_validate(rendered["plan"])
        checks = verify_edge_evidence(plan, target, packet["model_input"]) if edge else verify_evidence(plan, target)
        state["source_checks"] = checks
        if not checks["source_evidence_valid"]:
            return finish(decision_model(status="REJECT_UNSUPPORTED", reasons=checks["issues"]))
        # Only anonymous natural-language facts cross the writing boundary.
        facts = [{"evidence_id": item.evidence_id, "claim": item.claim} for item in plan.evidence]
        writer_payload = {"behavior": plan.behavior, "facts": facts}
        if functional_v2:
            writer_payload = _functional_guard_writer_payload(plan)
        if edge:
            writer_payload = _edge_writer_payload(plan, operation_plan)
            if scoped_edge:
                writer_payload = scope_payload(writer_payload, state["execution_scope"])
        if troubleshooting:
            writer_payload = {
                "hypothetical_symptom": plan.hypothetical_symptom,
                "investigation_focus": structured_plan.investigation_focus,
                "facts": state["canonical_facts"],
                "is_hypothetical": True, "claims_verified_bug": False,
                "fact_scope": "Python verified the anonymous source relationships only. The symptom and investigation focus are unverified semantic proposals; their wording and relevance require review.",
            }
            if controlled_troubleshooting:
                writer_payload = controlled_writer_payload(rendered)
        leaks = identifier_leaks(json.dumps(writer_payload, ensure_ascii=False), target)
        if leaks:
            return finish(decision_model(
                status="REJECT_UNSUPPORTED", source_evidence_valid=True,
                identifier_leakage=leaks, reasons=["Behavior facts disclose a target identifier; writer was not called"],
            ))
        query = query_adapter.validate_python(ask("query", writer_payload))
        state["candidate"] = query.model_dump(mode="json")
        if isinstance(query, Abstention):
            return finish(decision_model(status="INSUFFICIENT_EVIDENCE", source_evidence_valid=True, reasons=[query.reason]))
        if controlled_troubleshooting:
            verify_controlled_query(query, rendered)
            state["query_template_preserved"] = True
        known = {item.evidence_id for item in plan.evidence}
        if not set(query.evidence_ids) <= known:
            return finish(decision_model(status="REJECT_UNSUPPORTED", source_evidence_valid=True, reasons=["Query cites unknown evidence IDs"]))
        if functional_v2 and set(query.evidence_ids) != known:
            return finish(decision_model(status="REJECT_UNSUPPORTED", source_evidence_valid=True, reasons=["Functional contract 2 query must cite every selected structural fact"]))
        if edge and not (set(plan.condition_evidence_ids) | set(plan.outcome_evidence_ids)) <= set(query.evidence_ids):
            return finish(decision_model(
                status="REJECT_UNSUPPORTED", source_evidence_valid=True,
                reasons=["Edge-case query must cite the evidence for both condition and outcome"],
            ))
        if operation_plan is not None and set(query.evidence_ids) != known:
            return finish(decision_model(
                status="REJECT_UNSUPPORTED", source_evidence_valid=True,
                reasons=["Version 2 source query must cite every selected evidence item, including supporting evidence"],
            ))
        if troubleshooting and not set(plan.relevance_evidence_ids) <= set(query.evidence_ids):
            return finish(decision_model(
                status="REJECT_UNSUPPORTED", source_evidence_valid=True,
                reasons=["Troubleshooting query must cite the evidence supporting investigation relevance"],
            ))
        leaks = identifier_leaks(query.query, target)
        if leaks:
            return finish(decision_model(
                status="REJECT_UNSUPPORTED", source_evidence_valid=True,
                identifier_leakage=leaks, reasons=["Query exposes a target identifier; semantic reviewer was not called"],
            ))
        selected = [item.model_dump(mode="json") for item in plan.evidence if item.evidence_id in query.evidence_ids]
        review_payload = {
            "candidate": query.model_dump(mode="json"),
            "source_context": packet["model_input"],
            "checked_evidence": selected,
            "static_evidence_checks": checks,
            "warning": "Spans, operation membership, and enclosing branch requirements are checked; natural-language claims and complete execution paths remain unverified.",
        }
        if edge:
            review_payload = _edge_review_payload(packet, plan, query, checks, operation_plan, state.get("operation_resolution"))
            if scoped_edge:
                review_payload = scope_payload(review_payload, state["execution_scope"])
            if edge_v2:
                state["review_input_sha256"] = json_sha256(review_payload)
        if functional_v2:
            review_payload = _functional_guard_review_payload(packet, functional_plan, plan, query, checks, rendered)
            state["review_input_sha256"] = json_sha256(review_payload)
        if troubleshooting:
            review_payload = _troubleshooting_review_payload(
                packet, plan, structured_plan, query, checks,
                state["structural_verification"], state["claim_evidence_map"],
            )
            if controlled_troubleshooting:
                review_payload = controlled_review_payload(review_payload, rendered)
            state["review_input_sha256"] = json_sha256(review_payload)
        review = review_model.model_validate(ask("review", review_payload))
        state["semantic_review"] = review.model_dump(mode="json")
        if edge_v2 or functional_v2:
            state["semantic_review_sha256"] = json_sha256(state["semantic_review"])
        if troubleshooting:
            state["semantic_review_sha256"] = json_sha256(state["semantic_review"])
            if controlled_troubleshooting:
                return finish(decide_controlled_troubleshooting(
                    query, target, checks, review, structured_plan.structural_claims, rendered,
                ))
            gated = decide_structured_troubleshooting(
                query, target, checks, review, structured_plan.structural_claims,
            )
            state["structural_verification"] = gated["structural_verification"]
            return finish(TroubleshootingDecision.model_validate(gated["decision"]))
        if edge:
            if scoped_edge:
                return finish(decide_scoped_edge(query, target, checks, review, state.get("operation_resolution", {}).get("overall_status") == "SUPPORTED"))
            return finish(decide_edge_case(query, target, checks, review))
        return finish(decide(query, target, checks, review))
    except (ValidationError, ValueError, OSError) as error:
        return finish(decision_model(status="ERROR", reasons=[str(error)]))


def functional_pipeline(packet, ask, state=None):
    """Preserve the functional entry point for existing callers."""
    return grounded_pipeline(packet, ask, state, query_type="functional")


def make_sample(
    packet: dict[str, Any], state: dict[str, Any], run_record: str,
    *, query_type: str = "functional", generation_contract_version: int | None = None,
) -> GroundedSample | None:
    version = generation_contract_version
    if version is None:
        version = state.get("generation_contract_version", 2 if query_type == "hypothetical_troubleshooting" else 1)
    plan_adapter, query_adapter, review_model, decision_model, sample_model = contracts(query_type, version)
    decision = decision_model.model_validate(state["decision"])
    if decision.status != "ACCEPT_GROUNDED":
        return None
    query = query_adapter.validate_python(state["candidate"])
    plan = plan_adapter.validate_python(state["analysis"])
    structured_plan = plan if query_type == "hypothetical_troubleshooting" else None
    operation_plan = plan if isinstance(plan, OperationEdgePlan) else None
    functional_plan = plan if isinstance(plan, GuardedFunctionalPlan) else None
    if functional_plan is not None:
        target = packet["model_input"]["target"]
        rendered = materialize_functional_guards(target, functional_plan, _snapshot_identity(packet))
        for key in ("canonical_facts", "structural_explanation", "structural_verification"):
            if state.get(key) != rendered[key]:
                raise ValueError("Stored " + key + " differs from source-derived functional facts")
        if state.get("grounded_analysis") != rendered["plan"]:
            raise ValueError("Stored functional explanation differs from canonical facts")
        plan = BehaviorPlan.model_validate(rendered["plan"])
        if set(query.evidence_ids) != {e.evidence_id for e in plan.evidence}:
            raise ValueError("Functional export must cite every selected fact")
        if identifier_leaks(json.dumps(_functional_guard_writer_payload(plan), ensure_ascii=False), target):
            raise ValueError("Functional export proposal exposes a target identifier")
        fresh = verify_evidence(plan, target)
        if state.get("source_checks") != fresh:
            raise ValueError("Stored functional source checks differ from source-derived checks")
        payload = _functional_guard_review_payload(packet, functional_plan, plan, query, fresh, rendered)
        if state.get("review_input_sha256") != json_sha256(payload):
            raise ValueError("Functional export differs from the input supplied for semantic review")
        review = review_model.model_validate(state.get("semantic_review"))
        if state.get("semantic_review_sha256") != json_sha256(review.model_dump(mode="json")):
            raise ValueError("Stored functional review differs from the reviewed response")
        fresh_decision = decision_model.model_validate({
            **decide(query, target, fresh, review).model_dump(mode="json"),
            "contract_version": 2, "structural_status": rendered["structural_verification"]["overall_status"],
        })
        if decision != fresh_decision:
            raise ValueError("Functional export decision differs from recomputed gates")
    if query_type == "edge_case" and version in (2, 3):
        if version == 3:
            rendered = materialize_scoped_edge(packet["model_input"]["target"], plan, _snapshot_identity(packet))
            for key in ("canonical_facts", "execution_scope"):
                if state.get(key) != rendered[key]:
                    raise ValueError("Stored " + key + " differs from source-derived scoped edge evidence")
            if state.get("grounded_analysis") != rendered["plan"] or state.get("operation_resolution") != rendered.get("operation_resolution"):
                raise ValueError("Stored scoped edge materialization differs from source-derived evidence")
            plan = EdgeCasePlan.model_validate(rendered["plan"])
        elif operation_plan is not None:
            rendered = materialize_edge_operation_plan(packet["model_input"]["target"], operation_plan, _snapshot_identity(packet))
            for key in ("grounded_analysis", "canonical_facts", "operation_resolution"):
                fresh = rendered["plan"] if key == "grounded_analysis" else rendered[key]
                if state.get(key) != fresh:
                    raise ValueError("Stored " + key + " differs from source-derived operation evidence")
            plan = EdgeCasePlan.model_validate(rendered["plan"])
        known = {item.evidence_id for item in plan.evidence}
        cited = set(query.evidence_ids)
        required = set(plan.condition_evidence_ids) | set(plan.outcome_evidence_ids)
        if not cited <= known or not required <= cited or (operation_plan is not None and cited != known):
            raise ValueError("Export query does not cover the required source-derived edge evidence")
        writer = _edge_writer_payload(plan, operation_plan)
        if version == 3:
            writer = scope_payload(writer, rendered["execution_scope"])
        if identifier_leaks(json.dumps(writer, ensure_ascii=False), packet["model_input"]["target"]):
            raise ValueError("Export semantic proposals disclose a target identifier")
        fresh_checks = verify_edge_evidence(plan, packet["model_input"]["target"], packet["model_input"])
        if state.get("source_checks") != fresh_checks:
            raise ValueError("Stored source checks differ from source-derived edge evidence")
        review_payload = _edge_review_payload(packet, plan, query, fresh_checks, operation_plan, state.get("operation_resolution"))
        if version == 3:
            review_payload = scope_payload(review_payload, rendered["execution_scope"])
        if state.get("review_input_sha256") != json_sha256(review_payload):
            raise ValueError("Export fields differ from the input supplied for edge semantic review")
        review = review_model.model_validate(state.get("semantic_review"))
        if state.get("semantic_review_sha256") != json_sha256(review.model_dump(mode="json")):
            raise ValueError("Stored edge semantic assessment differs from the reviewed response")
        verified = state.get("operation_resolution", {}).get("overall_status") == "SUPPORTED"
        if version == 3:
            fresh_decision = decide_scoped_edge(query, packet["model_input"]["target"], fresh_checks, review, verified)
        else:
            fresh_decision = decide_edge_case(query, packet["model_input"]["target"], fresh_checks, review)
            fresh_decision = EdgeV2Decision.model_validate({
                **fresh_decision.model_dump(mode="json"), "contract_version": 2,
                "operation_selection_verified": verified,
            })
        if fresh_decision != decision:
            raise ValueError("Stored edge export decision differs from recomputed source and semantic gates")
    if structured_plan is not None:
        # Recompute before exporting; a stored supported flag or modified
        # canonical explanation is not a substitute for the source proof.
        controlled = version == 3
        rendered = (materialize_controlled_plan(packet["model_input"]["target"], structured_plan) if controlled
                    else materialize_structured_plan(packet["model_input"]["target"], structured_plan))
        if controlled:
            if state.get("symptom_materialization") != rendered["symptom_materialization"]:
                raise ValueError("Stored controlled symptom differs from source-derived materialization")
            verify_controlled_query(query, rendered)
            if state.get("query_template_preserved") is not True:
                raise ValueError("Stored controlled question lacks template preservation")
            if identifier_leaks(json.dumps(controlled_writer_payload(rendered), ensure_ascii=False), packet["model_input"]["target"]):
                raise ValueError("Controlled export proposal exposes a target identifier")
        for key in ("structural_verification", "canonical_facts", "claim_evidence_map"):
            if state.get(key) != rendered[key]:
                raise ValueError("Stored " + key + " differs from source-derived structured evidence")
        if state.get("grounded_analysis") != rendered["plan"]:
            raise ValueError("Stored factual explanation differs from source-derived templates")
        plan = TroubleshootingPlan.model_validate(rendered["plan"])
        fresh_checks = verify_evidence(plan, packet["model_input"]["target"])
        if state.get("source_checks") != fresh_checks:
            raise ValueError("Stored source checks differ from source-derived evidence")
        review_payload = _troubleshooting_review_payload(
            packet, plan, structured_plan, query, fresh_checks,
            rendered["structural_verification"], rendered["claim_evidence_map"],
        )
        if controlled:
            review_payload = controlled_review_payload(review_payload, rendered)
        if state.get("review_input_sha256") != json_sha256(review_payload):
            raise ValueError("Export fields differ from the input supplied for semantic review")
        review = review_model.model_validate(state.get("semantic_review"))
        if state.get("semantic_review_sha256") != json_sha256(review.model_dump(mode="json")):
            raise ValueError("Stored semantic assessment differs from the reviewed response")
        if controlled:
            fresh_decision = decide_controlled_troubleshooting(
                query, packet["model_input"]["target"], fresh_checks, review,
                structured_plan.structural_claims, rendered,
            )
        else:
            gated = decide_structured_troubleshooting(
                query, packet["model_input"]["target"], fresh_checks,
                review, structured_plan.structural_claims,
            )
            fresh_decision = decision_model.model_validate({
                **gated["decision"], "contract_version": 2,
                "structural_status": gated["structural_verification"]["overall_status"],
            })
        if decision != fresh_decision:
            raise ValueError("Stored export decision differs from recomputed source and semantic gates")
    identity = {
        "snapshot_sha256": packet["provenance"]["snapshot_sha256"],
        "function_id": packet["model_input"]["target"]["function_id"],
        "query": query.query,
    }
    extra = {}
    if functional_plan is not None:
        extra = {"operation_plan": functional_plan,
                 "structural_verification": rendered["structural_verification"],
                 "structural_explanation": rendered["structural_explanation"]}
    if query_type == "edge_case":
        extra = {key: getattr(plan, key) for key in (
            "edge_condition", "expected_outcome", "condition_evidence_ids", "outcome_evidence_ids",
            "evidence_route", "literal_replacement",
            "exception_handler",
        )}
        if version in (2, 3):
            extra.update(operation_plan=operation_plan, operation_resolution=state.get("operation_resolution"))
        if version == 3:
            extra["execution_scope"] = rendered["execution_scope"]
    if query_type == "hypothetical_troubleshooting":
        extra = {key: getattr(plan, key) for key in (
            "hypothetical_symptom", "investigation_rationale", "relevance_evidence_ids",
        )}
        extra.update(
            investigation_focus=structured_plan.investigation_focus,
            structural_claims=structured_plan.structural_claims,
            structural_verification=rendered["structural_verification"],
        )
        if version == 3:
            extra.update(symptom_selection=structured_plan.symptom_selection,
                         symptom_materialization=rendered["symptom_materialization"])
    return sample_model(
        sample_id=query_type + "_" + json_sha256(identity)[:24], query=query.query,
        repository=packet["model_input"]["repository"],
        snapshot_task_id=packet["model_input"]["snapshot_task_id"],
        base_commit=packet["model_input"]["task_base_commit"],
        function_id=identity["function_id"],
        embedding={"path": packet["provenance"]["embeddings_path"], "key": packet["provenance"]["embedding_key"]},
        evidence=[item for item in plan.evidence if item.evidence_id in query.evidence_ids],
        verification=decision, run_record=run_record, **extra,
    )


def save_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def render_report(record: dict[str, Any], dataset_path: str) -> str:
    state = record["pipeline"]
    decision = state["decision"]
    candidate = state.get("candidate", {})
    target = record["context"]["model_input"]["target"]
    category = record["query_type"].replace("_", " ")
    parts = [
        f"# {category.capitalize()} query prototype output",
        f"Run: `{record['run_id']}`\n\nTarget: `{target['function_id']}`",
        "## Query\n\n" + candidate.get("query", f"No {category} query was produced."),
        f"## Decision\n\n**{decision['status']}**\n\n" + "\n".join("- " + item for item in decision["reasons"]),
        "Acceptance uses checked source spans plus an LLM semantic judgment. It is not a correctness certificate, a human audit, or a verified-bug claim. No repository tests were run.",
        f"Accepted dataset: `{dataset_path}`\n\nAccepted rows: {record['accepted_count']}. An empty JSONL contains no accepted examples.",
        "## Source evidence checks\n\n```json\n" + json.dumps(state.get("source_checks", {}), indent=2, ensure_ascii=False) + "\n```",
        "## Semantic reviewer\n\n```json\n" + json.dumps(state.get("semantic_review"), indent=2, ensure_ascii=False) + "\n```",
        f"## Target source\n\nArchive member `{target['source_file']}`, lines {target['start_line']}–{target['end_line']}.\n\n```python\n{target['source'].rstrip()}\n```",
        "## Model calls\n\n| Stage | Input tokens | Output tokens | Request seconds |\n|---|---:|---:|---:|",
    ]
    if record["query_type"] == "functional" and record.get("generation_contract_version") == 2:
        parts.insert(3, "## Canonical structural explanation\n\n```json\n" + json.dumps(state.get("structural_explanation"), indent=2, ensure_ascii=False) + "\n```\n\nNecessary lexical guards are checked; execution and natural-language truth remain unverified.")
    if record["query_type"] == "edge_case" and record.get("generation_contract_version") == 3:
        parts.insert(3, "## Execution scope\n\n```json\n" + json.dumps(state.get("execution_scope"), indent=2, ensure_ascii=False) + "\n```\n\nThe source region is assumed to be reached; this is not a reachability proof.")
    if record["query_type"] == "hypothetical_troubleshooting" and record.get("generation_contract_version") == 3:
        parts.insert(3, "## Controlled hypothetical symptom\n\n```json\n" + json.dumps(state.get("symptom_materialization"), indent=2, ensure_ascii=False) + "\n```\n\nPython checks source references and the complete question template. Responsibility-label meanings and runtime behavior remain unverified; semantic review is still required.")
        parts.insert(4, "## Deterministic structural verification\n\n```json\n" + json.dumps(state.get("structural_verification", {}), indent=2, ensure_ascii=False) + "\n```")
    if record["query_type"] == "edge_case" and "edge_condition" in state.get("analysis", {}):
        plan = state["analysis"]
        parts.insert(3, "## Edge condition and handling\n\nCondition: " + plan["edge_condition"]
                     + "\n\nExpected handling: " + plan["expected_outcome"])
    if record["query_type"] == "hypothetical_troubleshooting" and "hypothetical_symptom" in state.get("analysis", {}):
        plan = state.get("grounded_analysis", state["analysis"])
        parts.insert(3, "## Hypothetical symptom and investigation\n\nSymptom: " + plan["hypothetical_symptom"]
                     + "\n\nInvestigation focus (semantic proposal): " + state["analysis"].get("investigation_focus", "Legacy analysis")
                     + "\n\nSource-derived rationale: " + plan.get("investigation_rationale", "Not materialized; structural verification did not pass.")
                     + "\n\n`is_hypothetical: true`; `claims_verified_bug: false`. The label means investigation relevance.")
        parts.insert(4, "## Deterministic structural verification\n\n```json\n" + json.dumps(state.get("structural_verification", {}), indent=2, ensure_ascii=False) + "\n```")
    for stage in record["stages"]:
        usage = stage.get("response", {}).get("usage") or {}
        parts[-1] += f"\n| {stage['stage']} | {usage.get('prompt_tokens', '—')} | {usage.get('completion_tokens', '—')} | {stage.get('elapsed_seconds', 0):.3f} |"
    for stage in record["stages"]:
        choices = stage.get("response", {}).get("choices")
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        message = choice.get("message")
        raw = message.get("content", "No model text received.") if isinstance(message, dict) else "No model text received."
        parts.append(f"## Original {stage['stage']} output\n\n````text\n{raw}\n````")
    parts.append("All request messages, raw responses, settings, source provenance, and errors are preserved in `run.json`. `decisions.jsonl` preserves the outcome whether accepted or excluded. The query writer received anonymous behavior facts only; source, paths, and labels were retained outside that call.")
    return "\n\n".join(parts) + "\n"


def main(*, default_config: Path | None = None, query_type: str = "functional") -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config or Path(__file__).resolve().parents[1] / "configs/functional_v2.yaml")
    parser.add_argument("--function", help="One exact ID from the existing pilot list")
    parser.add_argument("--execute", action="store_true", help="Enable at most three model calls and saved outputs")
    parser.add_argument("--context-reviewed", action="store_true", help="Acknowledge the source context has been reviewed")
    args = parser.parse_args()
    try:
        config_path = args.config.resolve()
        config = yaml.safe_load(config_path.read_text())
        if config.get("schema_version") != 1 or config.get("query_type", "functional") != query_type:
            raise ValueError(f"Expected {query_type} configuration version 1")
        contract_version = config.get("generation_contract_version", 2 if query_type == "hypothetical_troubleshooting" else 1)
        analysis_encoding = config.get("analysis_payload_encoding")
        if analysis_encoding is not None and (
            analysis_encoding != OPERATION_TABLE_ENCODING
            or query_type not in {"edge_case", "functional"} or contract_version not in (2, 3)
        ):
            raise ValueError("Operation-table transport requires an operation-based edge or functional contract")
        functional_review_scope = config.get("functional_review_scope")
        if functional_review_scope is not None and (
            functional_review_scope != FUNCTIONAL_REVIEW_SCOPE or query_type != "functional" or contract_version != 1
        ):
            raise ValueError("Full-analysis functional review requires functional mode and a supported scope")
        plan_adapter, query_adapter, review_model, _, _ = contracts(query_type, contract_version)
        schemas = {
            "analysis": plan_adapter.json_schema(), "query": query_adapter.json_schema(),
            "review": review_model.model_json_schema(),
        }
        root = (config_path.parent / config["project_root_from_config_directory"]).resolve()
        pilot_path = project_path(root, config["pilot_config"])
        pilot = yaml.safe_load(pilot_path.read_text())
        function_id = args.function or config["default_function"]
        packet = prepare(pilot_path, function_id, None, None)
        if sha256_file(pilot_path) != packet["provenance"]["config_sha256"]:
            raise ValueError("Pilot configuration changed during preparation")
        prompts = {stage: project_path(root, config["prompts"][stage]) for stage in STAGES}
        prompt_text = {stage: path.read_text() for stage, path in prompts.items()}
        if not args.execute:
            preview_input = analysis_input(packet, query_type=query_type, generation_contract_version=contract_version)
            if analysis_encoding:
                preview_input = compact_operation_table(preview_input)
            print(json.dumps({
                "status": "offline_preview", "query_type": query_type,
                "function_id": function_id, "generation_contract_version": contract_version,
                "analysis_input": preview_input,
                "stages": list(STAGES), "generation_requests_attempted": 0,
                "provenance": packet["provenance"],
            }, indent=2, ensure_ascii=False))
            return 0
        if not args.context_reviewed:
            raise ValueError("Review the context and pass --context-reviewed before live execution")
        settings = {}
        for stage in STAGES:
            stage_config = copy.deepcopy(pilot)
            stage_config["generation"].update(config["stages"][stage])
            settings[stage] = execution_settings(stage_config)
        approach = Path(__file__).resolve().parents[1]
        results_base = (root / config["results_root"]).resolve()
        data_base = (root / config["dataset_root"]).resolve()
        if not results_base.is_relative_to(approach / "results") or not data_base.is_relative_to(approach / "data"):
            raise ValueError("Grounded-query outputs must stay in this approach's results/ and data/ directories")
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
        run_dir, data_dir = results_base / run_id, data_base / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        data_dir.mkdir(parents=True, exist_ok=False)
        run_path = run_dir / "run.json"
        dataset_path = data_dir / "accepted.jsonl"
        run_reference = str(run_path.relative_to(root))
        implementation = [
            Path(__file__), approach / "generation/functional_schemas.py",
            approach / "verification/functional_evidence.py",
            approach / "verification/execution_conditions.py",
            approach / "generation/prepare_context.py", approach / "generation/model_client.py",
            approach / "verification/string_replacements.py",
        ]
        if query_type == "edge_case":
            implementation.extend(approach / item for item in (
                "generation/generate_edge_case.py", "generation/edge_case_schemas.py",
                "verification/edge_case_evidence.py",
                "verification/exception_handlers.py",
            ))
            if contract_version in (2, 3):
                implementation.extend(approach / item for item in (
                    "generation/edge_operation_schemas.py", "verification/edge_operations.py",
                    "verification/source_relationships.py",
                ))
            if contract_version == 3:
                implementation.extend(approach / item for item in (
                    "generation/edge_scope_schemas.py", "verification/edge_scope.py",
                ))
        if query_type != "hypothetical_troubleshooting":
            implementation.append(approach / "generation/analysis_payload.py")
        if query_type == "functional" and contract_version == 2:
            implementation.extend(approach / item for item in (
                "generation/functional_guard_schemas.py", "verification/functional_guards.py",
                "verification/edge_operations.py", "verification/source_relationships.py",
                "generation/edge_case_schemas.py",
            ))
        if query_type == "hypothetical_troubleshooting":
            implementation.extend(approach / item for item in (
                "generation/generate_troubleshooting.py", "generation/troubleshooting_schemas.py",
                "generation/relationship_schemas.py", "generation/review_payload.py",
                "verification/troubleshooting_evidence.py",
                "verification/source_relationships.py", "verification/structural_claims.py",
                "verification/structured_evidence.py",
            ))
            if contract_version == 3:
                implementation.extend(approach / item for item in (
                    "generation/controlled_symptom_schemas.py", "verification/controlled_symptoms.py",
                ))
        record: dict[str, Any] = {
            "schema_version": 1, "experiment_id": config["experiment_id"],
            "generation_contract_version": contract_version,
            "run_id": run_id, "query_type": query_type, "context": packet,
            query_type + "_config": config, query_type + "_config_sha256": sha256_file(config_path),
            "pilot_config": pilot,
            "runtime": {"python": sys.version, "packages": {name: version(name) for name in ("pydantic", "numpy", "PyYAML")}},
            "prompts": {stage: {"path": str(path.relative_to(root)), "sha256": sha256_file(path)} for stage, path in prompts.items()},
            "implementation_sha256": {
                str(path.relative_to(root)): sha256_file(path) for path in implementation
            },
            "pipeline": {}, "stages": [], "accepted_count": 0,
            "dataset_path": str(dataset_path.relative_to(root)),
        }
        save_json(run_path, record)

        def ask(stage: str, user_payload: dict[str, Any]) -> dict[str, Any]:
            chosen = settings[stage]
            if stage == "analysis" and analysis_encoding:
                user_payload = compact_operation_table(user_payload)
            if stage == "review" and functional_review_scope:
                user_payload = functional_review_input(user_payload, record["pipeline"]["analysis"])
            messages = build_request_messages(
                prompt_text[stage], schemas[stage], user_payload,
                query_type=query_type,
            )
            stage_record: dict[str, Any] = {
                "stage": stage, "request_messages": messages,
                "messages_sha256": json_sha256(messages), "settings": chosen,
                "generation_requests_attempted": 0,
            }
            if stage == "analysis" and query_type != "hypothetical_troubleshooting":
                stage_record["expanded_user_payload"] = expand_analysis_input(user_payload)
            record["stages"].append(stage_record)
            save_json(run_path, record)
            try:
                stage_record["budget_check"] = count_input_tokens(messages, chosen)
                payload = {
                    "model": chosen["model_id"], "messages": messages,
                    "temperature": chosen["temperature"], "max_tokens": chosen["max_output_tokens"],
                    "n": 1, "stream": False, "chat_template_kwargs": chosen["chat_template_kwargs"],
                }
                if chosen["random_seed"] is not None:
                    payload["seed"] = chosen["random_seed"]
                stage_record["generation_requests_attempted"] = 1
                started = time.monotonic()
                try:
                    response = request_json(chosen["api_base"] + "/chat/completions", payload, chosen)
                finally:
                    stage_record["elapsed_seconds"] = time.monotonic() - started
                stage_record["response"] = response
                save_json(run_path, record)  # Preserve output even if parsing or schema validation fails.
                choices = response.get("choices")
                if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict) or choices[0].get("finish_reason") != "stop":
                    raise ValueError("Expected exactly one normally completed response")
                message = choices[0].get("message")
                content = message.get("content") if isinstance(message, dict) else None
                if not isinstance(content, str):
                    raise ValueError("Model returned no text content")
                parsed, fenced = parse_generated_json(content)
                stage_record["single_json_fence_normalized"] = fenced
                stage_record["parsed_output"] = parsed
                usage = response.get("usage")
                observed = usage.get("prompt_tokens") if isinstance(usage, dict) else None
                stage_record["budget_check"]["observed_prompt_tokens"] = observed
                stage_record["budget_check"]["tokenizer_matches_usage"] = observed == stage_record["budget_check"]["input_tokens"]
                return parsed
            except (ValueError, OSError) as error:
                stage_record["error"] = str(error)
                raise
            finally:
                save_json(run_path, record)

        state = grounded_pipeline(packet, ask, record["pipeline"], query_type=query_type, generation_contract_version=contract_version)
        sample = make_sample(packet, state, run_reference, query_type=query_type, generation_contract_version=contract_version)
        if sample:
            dataset_path.write_text(sample.model_dump_json() + "\n")
            record["accepted_count"] = 1
        else:
            dataset_path.write_text("")
        decision_record = {
            "run_id": run_id, "query_type": query_type, "function_id": function_id, "run_record": run_reference,
            "candidate": state.get("candidate"), "decision": state["decision"],
            "source_checks": state.get("source_checks"), "semantic_review": state.get("semantic_review"),
        }
        (run_dir / "decisions.jsonl").write_text(json.dumps(decision_record, ensure_ascii=False) + "\n")
        save_json(run_path, record)
        (run_dir / "report.md").write_text(render_report(record, str(dataset_path.relative_to(root))))
        print(json.dumps({
            "status": state["decision"]["status"], "query": state.get("candidate", {}).get("query"),
            "reasons": state["decision"]["reasons"], "accepted_count": record["accepted_count"],
            "generation_requests_attempted": sum(s["generation_requests_attempted"] for s in record["stages"]),
            "report": str((run_dir / "report.md").relative_to(root)),
            "dataset": str(dataset_path.relative_to(root)),
        }, indent=2, ensure_ascii=False))
        return 1 if state["decision"]["status"] == "ERROR" else 0
    except (ValueError, KeyError, OSError, yaml.YAMLError) as error:
        print(f"{query_type} prototype stopped: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
