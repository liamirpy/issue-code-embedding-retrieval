"""Hypothetical investigation contracts; schema validity never certifies a bug.

The original classes remain available for archival and offline replay. Version 2
uses source-bound structured assertions before generating a troubleshooting query.
"""

from typing import Annotated, Any, Literal

from pydantic import Field, TypeAdapter, model_validator

from .functional_schemas import (
    Abstention, BehaviorPlan, EvidenceReview, GroundedDecision, GroundedQuery,
    GroundedSample, StrictModel, Text,
)
from .relationship_schemas import RelationshipClaims


Support = Literal["supported", "unsupported", "uncertain"]
References = Annotated[list[Text], Field(min_length=1)]
InvestigationFocus = Annotated[Text, Field(max_length=160)]
StructuralStatus = Literal["SUPPORTED", "CONTRADICTED", "UNKNOWN"]


class TroubleshootingPlan(BehaviorPlan):
    hypothetical_symptom: Text
    investigation_rationale: Text
    relevance_evidence_ids: References
    is_hypothetical: Literal[True]
    claims_verified_bug: Literal[False]

    @model_validator(mode="after")
    def known_relevance_evidence(self):
        ids = self.relevance_evidence_ids
        if len(ids) != len(set(ids)) or not set(ids) <= {item.evidence_id for item in self.evidence}:
            raise ValueError("Relevance references must be unique known evidence IDs")
        return self


class StructuredTroubleshootingPlan(StrictModel):
    """A model proposal containing bounded focus text and explicit assertions.

    The symptom and focus remain semantic proposals. Python verifies only the
    structural assertions and then renders the factual evidence itself.
    """

    status: Literal["candidate"]
    hypothetical_symptom: Text
    investigation_focus: InvestigationFocus
    structural_claims: RelationshipClaims
    is_hypothetical: Literal[True]
    claims_verified_bug: Literal[False]

    @model_validator(mode="after")
    def bounded_structural_evidence(self):
        if len(self.structural_claims.claims) > 5:
            raise ValueError("Structured troubleshooting supports at most five claims")
        return self


class TroubleshootingQuery(GroundedQuery):
    query_type: Literal["hypothetical_troubleshooting"]
    is_hypothetical: Literal[True]


class TroubleshootingReview(EvidenceReview):
    symptom_relevance_support: Support
    hypothetical_framing_support: Support
    query_focus_support: Support
    source_consistency_support: Support
    causal_restraint_support: Support


class TroubleshootingDecision(GroundedDecision):
    query_type: Literal["hypothetical_troubleshooting"] = "hypothetical_troubleshooting"
    is_hypothetical: Literal[True] = True
    symptom_relevance_supported: bool = False
    hypothetical_framing_supported: bool = False
    query_focus_supported: bool = False
    source_consistency_supported: bool = False
    causal_restraint_supported: bool = False

    @model_validator(mode="after")
    def troubleshooting_acceptance_requires_all_checks(self):
        if self.status == "ACCEPT_GROUNDED" and not all((
            self.symptom_relevance_supported, self.hypothetical_framing_supported,
            self.query_focus_supported, self.source_consistency_supported,
            self.causal_restraint_supported,
        )):
            raise ValueError("Troubleshooting acceptance requires all five relevance and framing checks")
        return self


class StructuredTroubleshootingDecision(TroubleshootingDecision):
    """Version 2 adds a gate that semantic approval cannot override."""

    contract_version: Literal[2] = 2
    structural_status: StructuralStatus | None = None

    @model_validator(mode="after")
    def structured_acceptance_requires_supported(self):
        if self.status == "ACCEPT_GROUNDED" and self.structural_status != "SUPPORTED":
            raise ValueError("Structured troubleshooting acceptance requires supported structural claims")
        return self


class TroubleshootingSample(GroundedSample):
    query_type: Literal["hypothetical_troubleshooting"] = "hypothetical_troubleshooting"
    is_hypothetical: Literal[True] = True
    claims_verified_bug: Literal[False] = False
    verification: TroubleshootingDecision
    hypothetical_symptom: Text
    investigation_rationale: Text
    relevance_evidence_ids: References

    @model_validator(mode="after")
    def exported_evidence_covers_relevance(self):
        if not set(self.relevance_evidence_ids) <= {item.evidence_id for item in self.evidence}:
            raise ValueError("Exported evidence must cover the investigation relevance")
        return self


class StructuredTroubleshootingSample(TroubleshootingSample):
    """Accepted version 2 export, with bounded claim and verification metadata.

    This schema checks report consistency. Export code must independently rebuild
    the source registry and verifier result rather than trust supplied reports.
    """

    generation_contract_version: Literal[2] = 2
    verification: StructuredTroubleshootingDecision
    investigation_focus: InvestigationFocus
    structural_claims: RelationshipClaims
    structural_verification: dict[str, Any]

    @model_validator(mode="after")
    def consistent_supported_structural_report(self):
        report = self.structural_verification
        if (
            report.get("overall_status") != "SUPPORTED"
            or report.get("registry_id") != self.structural_claims.registry_id
            or report.get("schema_valid") is not True
            or report.get("references_valid") is not True
            or report.get("natural_language_verified") is not False
            or report.get("runtime_behavior_verified") is not False
        ):
            raise ValueError("Export requires a matching, supported structural report without semantic or runtime proof claims")
        claims = self.structural_claims.claims
        if len(claims) > 5:
            raise ValueError("Structured troubleshooting supports at most five claims")
        checks = report.get("checks")
        if not isinstance(checks, list) or len(checks) != len(claims):
            raise ValueError("Structural report must check every claim exactly once")
        by_id = {claim.claim_id: claim for claim in claims}
        checked_ids = []
        for check in checks:
            if not isinstance(check, dict):
                raise ValueError("Structural checks must be report objects")
            claim_id = check.get("claim_id")
            claim = by_id.get(claim_id) if isinstance(claim_id, str) else None
            if (
                claim is None
                or check.get("relation") != claim.relation
                or check.get("status") != "SUPPORTED"
                or check.get("references_valid") is not True
            ):
                raise ValueError("Each exported claim must have one matching supported reference-valid check")
            checked_ids.append(claim_id)
        if len(set(checked_ids)) != len(checked_ids):
            raise ValueError("Structural report must not duplicate claim checks")
        return self


TROUBLESHOOTING_PLAN_ADAPTER = TypeAdapter(Annotated[TroubleshootingPlan | Abstention, Field(discriminator="status")])
STRUCTURED_TROUBLESHOOTING_PLAN_ADAPTER = TypeAdapter(Annotated[StructuredTroubleshootingPlan | Abstention, Field(discriminator="status")])
TROUBLESHOOTING_QUERY_ADAPTER = TypeAdapter(Annotated[TroubleshootingQuery | Abstention, Field(discriminator="status")])
