"""Decide hypothetical investigative relevance without claiming observed failure."""

from .functional_evidence import decision_fields
from ..generation.troubleshooting_schemas import TroubleshootingDecision


CHECKS = (
    "symptom_relevance", "hypothetical_framing", "query_focus",
    "source_consistency", "causal_restraint",
)


def decide_troubleshooting(query, target, source_checks, review):
    # A conditional symptom need not describe a failure of the current code.
    # Actual responsibility, evidence support, and direct relevance still apply.
    fields = decision_fields(query, target, source_checks, review, require_existing_behavior=False)
    support = {
        name + "_supported": review is not None and getattr(review, name + "_support") == "supported"
        for name in CHECKS
    }
    if review is not None and fields["status"] != "REJECT_UNSUPPORTED":
        unsupported = [name for name in CHECKS if getattr(review, name + "_support") == "unsupported"]
        uncertain = [name for name in CHECKS if getattr(review, name + "_support") == "uncertain"]
        if unsupported:
            fields.update(status="REJECT_UNSUPPORTED", semantic_review_passed=False)
            fields["reasons"].append("Unsupported troubleshooting checks: " + ", ".join(unsupported))
        elif uncertain:
            fields.update(status="REVIEW_AMBIGUOUS", semantic_review_passed=False)
            fields["reasons"].append("Uncertain troubleshooting checks: " + ", ".join(uncertain))
    return TroubleshootingDecision(**fields, **support)
