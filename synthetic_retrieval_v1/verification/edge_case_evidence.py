"""Additional edge-condition gates layered over the shared evidence checks."""

from .functional_evidence import decision_fields, verify_evidence
from .exception_handlers import exception_handler_inventory
from .string_replacements import literal_replacement_inventory
from ..generation.edge_case_schemas import EdgeCaseDecision


def verify_edge_evidence(plan, target, source_context=None):
    checks = verify_evidence(plan, target)
    by_id = {item["evidence_id"]: item for item in checks["checks"]}
    condition_found = any(
        set(by_id[item]["operations_found"]) & {"condition", "comparison"}
        for item in plan.condition_evidence_ids
    )
    outcome_found = any(
        set(by_id[item]["operations_found"]) & {"return", "raise", "call", "assignment"}
        for item in plan.outcome_evidence_ids
    )
    literal_valid = False
    literal_fact = None
    handler_valid = False
    handler_fact = None
    if plan.evidence_route == "literal_string_replace":
        selector = plan.literal_replacement
        evidence = next(item for item in plan.evidence if item.evidence_id == selector.evidence_id)
        matches = [
            item for item in literal_replacement_inventory(target, source_context)
            if all(item[key] == getattr(selector, key) for key in ("start_line", "end_line", "old", "new"))
        ]
        literal_valid = (
            len(matches) == 1 and by_id[selector.evidence_id]["valid"]
            and "call" in evidence.operations
            and evidence.start_line <= selector.start_line <= selector.end_line <= evidence.end_line
        )
        if literal_valid:
            literal_fact = matches[0]
        else:
            checks["issues"].append("Literal replacement must match one complete cited call with literal arguments and a statically identified string receiver")
    elif plan.evidence_route == "exception_handler":
        selector = plan.exception_handler
        evidence = next(item for item in plan.evidence if item.evidence_id == selector.evidence_id)
        matches = [
            item for item in exception_handler_inventory(target)
            if all(item[key] == getattr(selector, key) for key in ("start_line", "end_line", "exception_type"))
        ]
        handler_valid = (
            len(matches) == 1 and by_id[selector.evidence_id]["valid"]
            and evidence.start_line <= selector.start_line <= selector.end_line <= evidence.end_line
        )
        if handler_valid:
            handler_fact = matches[0]
            # All proposed outcome spans must cite declared handling operations
            # in this exact body, not a sibling handler or an unrelated return.
            outcomes_bound = all(any(
                fact in handler_fact["body_operations"] and fact["operation"] in item.operations
                for fact in by_id[item.evidence_id]["ast_facts"]
            ) for item in plan.evidence if item.evidence_id in plan.outcome_evidence_ids)
            if not outcomes_bound:
                handler_valid = False
                checks["issues"].append("Every outcome evidence item must declare a handling operation inside the selected exception handler body")
        else:
            checks["issues"].append("Exception handler must match one complete cited ordinary except clause with the exact named exception type and source range")
    elif not condition_found:
        checks["issues"].append("Condition evidence must contain an identifiable AST condition or comparison")
    if not outcome_found:
        checks["issues"].append("Outcome evidence must contain an identifiable return, raise, call, or assignment")
    checks["source_evidence_valid"] = not checks["issues"]
    checks["edge_case_checks"] = {
        "condition_operation_found": condition_found,
        "outcome_operation_found": outcome_found,
        "condition_to_outcome_semantics_proven_by_ast": False,
        "evidence_route": plan.evidence_route,
        "literal_replacement_verified": literal_valid,
        "literal_replacement_fact": literal_fact,
        "exception_handler_verified": handler_valid,
        "exception_handler_fact": handler_fact,
    }
    return checks


def decide_edge_case(query, target, checks, review):
    fields = decision_fields(query, target, checks, review)
    route = checks.get("edge_case_checks", {})
    fields.update(
        evidence_route=route.get("evidence_route"),
        literal_replacement_verified=route.get("literal_replacement_verified", False),
        exception_handler_verified=route.get("exception_handler_verified", False),
    )
    support = {
        "edge_condition_supported": review is not None and review.edge_condition_support == "supported",
        "expected_outcome_supported": review is not None and review.expected_outcome_support == "supported",
        "query_focus_supported": review is not None and review.query_focus_support == "supported",
    }
    if review is not None and fields["status"] != "REJECT_UNSUPPORTED":
        values = (review.edge_condition_support, review.expected_outcome_support, review.query_focus_support)
        if "unsupported" in values:
            fields.update(status="REJECT_UNSUPPORTED", semantic_review_passed=False)
            fields["reasons"].append("Reviewer finds an unsupported edge condition, outcome, or query focus")
        elif "uncertain" in values:
            fields.update(status="REVIEW_AMBIGUOUS", semantic_review_passed=False)
            fields["reasons"].append("Edge condition, expected outcome, or query focus remains uncertain")
    return EdgeCaseDecision(**fields, **support)
