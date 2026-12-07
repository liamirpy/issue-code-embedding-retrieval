"""Controlled hypothetical observations; syntax and templates are not semantics."""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, Field, TypeAdapter, model_validator

from .functional_schemas import Abstention, StrictModel, Text
from .relationship_schemas import RelationshipClaims
from .troubleshooting_schemas import (
    StructuredTroubleshootingDecision, StructuredTroubleshootingSample,
    TroubleshootingQuery, TroubleshootingReview,
)


def bounded_responsibility(value: str) -> str:
    """Restrict slots to short labels, rejecting known assertion vocabulary.

    This deliberately conservative pilot check is not a noun-phrase parser or
    a natural-language truth verifier. Review still assesses both slot meanings.
    """
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9 /-]*", value) or len(value.split()) > 12:
        raise ValueError("Responsibility labels require at most twelve plain words, without sentences or code")
    words = set(re.findall(r"[a-z0-9]+", value.lower()))
    forbidden = {
        "unhandled", "uncaught", "un", "handled", "caught", "crash", "crashes",
        "crashing", "always", "never", "must", "should", "expected", "expect",
        "instead", "default", "defaults", "because", "therefore", "after",
        "before", "then", "propagate", "propagates", "propagation", "escape",
        "escapes", "escaping", "missing", "absence", "without", "fails", "failed",
        "failure", "bug", "defect", "broken", "guaranteed", "guarantees",
        "required", "mandatory", "provided", "supplied", "omitted", "all", "every",
        "none", "not", "no", "only", "return", "returns", "returning", "raises",
    }
    if words & forbidden:
        raise ValueError("Responsibility labels must not contain diagnostic, propagation, fallback, or input-expectation claims")
    return value


Responsibility = Annotated[Text, Field(max_length=120), AfterValidator(bounded_responsibility)]
ClaimIds = Annotated[list[Text], Field(min_length=1, max_length=5)]


class SymptomSelection(StrictModel):
    event: Literal["exception_reported"]
    operation_id: Text
    operation_description: Responsibility
    evidence_claim_ids: ClaimIds

    @model_validator(mode="after")
    def unique_claim_ids(self):
        if len(self.evidence_claim_ids) != len(set(self.evidence_claim_ids)):
            raise ValueError("Symptom evidence claim IDs must be unique")
        return self


class ControlledTroubleshootingPlan(StrictModel):
    status: Literal["candidate"]
    symptom_selection: SymptomSelection
    investigation_focus: Responsibility
    structural_claims: RelationshipClaims
    is_hypothetical: Literal[True]
    claims_verified_bug: Literal[False]

    @model_validator(mode="after")
    def known_bounded_claims(self):
        ids = {claim.claim_id for claim in self.structural_claims.claims}
        if len(self.structural_claims.claims) > 5 or not set(self.symptom_selection.evidence_claim_ids) <= ids:
            raise ValueError("Symptom references must select known claims from a bundle of at most five")
        return self


class ControlledTroubleshootingQuery(TroubleshootingQuery):
    symptom_scope: Literal["hypothetical_report_only"]


class ControlledTroubleshootingReview(TroubleshootingReview):
    controlled_symptom_support: Literal["supported", "unsupported", "uncertain"]


class SignatureQualification(StrictModel):
    scope: Literal["target_signature_syntax_only"] = "target_signature_syntax_only"
    required_parameters: list[Text]
    defaulted_parameters: list[Text]
    variadic_parameters: list[Text]
    input_conditions: Literal["unspecified"] = "unspecified"


class SymptomMaterialization(StrictModel):
    event: Literal["exception_reported"]
    registry_id: Text
    operation_reference: dict[str, Any]
    evidence_claim_ids: ClaimIds
    evidence_ids: Annotated[list[Text], Field(min_length=1)]
    operation_description: Responsibility
    investigation_focus: Responsibility
    signature_qualification: SignatureQualification
    hypothetical_symptom: Text
    allowed_queries: Annotated[list[Text], Field(min_length=2, max_length=2)]
    event_reference_bound: Literal[True]
    runtime_behavior_verified: Literal[False]
    natural_language_verified: Literal[False]
    scope: Literal["hypothetical_report_only"]


class ControlledTroubleshootingDecision(StructuredTroubleshootingDecision):
    contract_version: Literal[3] = 3
    symptom_source_bound: bool = False
    query_template_preserved: bool = False
    controlled_symptom_supported: bool = False
    runtime_behavior_verified: Literal[False] = False
    natural_language_verified: Literal[False] = False

    @model_validator(mode="after")
    def controlled_acceptance_requires_all_checks(self):
        if self.status == "ACCEPT_GROUNDED" and not all((
            self.symptom_source_bound, self.query_template_preserved,
            self.controlled_symptom_supported,
        )):
            raise ValueError("Controlled troubleshooting acceptance requires source binding, complete template preservation, and semantic support")
        return self


class ControlledTroubleshootingSample(StructuredTroubleshootingSample):
    generation_contract_version: Literal[3] = 3
    verification: ControlledTroubleshootingDecision
    symptom_selection: SymptomSelection
    symptom_materialization: SymptomMaterialization

    @model_validator(mode="after")
    def consistent_controlled_symptom(self):
        facts = self.symptom_materialization
        if (
            self.query not in facts.allowed_queries
            or self.hypothetical_symptom != facts.hypothetical_symptom
            or self.investigation_focus != facts.investigation_focus
            or self.symptom_selection.operation_description != facts.operation_description
            or self.symptom_selection.operation_id != facts.operation_reference.get("fact_id")
            or self.symptom_selection.evidence_claim_ids != facts.evidence_claim_ids
            or self.structural_claims.registry_id != facts.registry_id
            or not set(facts.evidence_ids) <= set(self.relevance_evidence_ids)
        ):
            raise ValueError("Exported query and symptom must match the controlled source-bound materialization")
        return self


CONTROLLED_TROUBLESHOOTING_PLAN_ADAPTER = TypeAdapter(Annotated[ControlledTroubleshootingPlan | Abstention, Field(discriminator="status")])
CONTROLLED_TROUBLESHOOTING_QUERY_ADAPTER = TypeAdapter(Annotated[ControlledTroubleshootingQuery | Abstention, Field(discriminator="status")])
