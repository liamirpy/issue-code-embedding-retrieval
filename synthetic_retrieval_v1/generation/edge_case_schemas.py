"""Contracts for source-backed edge conditions and expected handling."""

from typing import Annotated, Literal

from pydantic import Field, TypeAdapter, model_validator

from .functional_schemas import (
    Abstention, BehaviorPlan, GroundedDecision, GroundedQuery, GroundedSample,
    SemanticReview, StrictModel, Text,
)


References = Annotated[list[Text], Field(min_length=1)]
Support = Literal["supported", "unsupported", "uncertain"]
EvidenceRoute = Literal["source_conditions", "literal_string_replace", "exception_handler"]


class LiteralReplacement(StrictModel):
    evidence_id: Annotated[str, Field(pattern=r"^E[1-9][0-9]*$")]
    start_line: Annotated[int, Field(ge=1)]
    end_line: Annotated[int, Field(ge=1)]
    old: Annotated[str, Field(min_length=1)]
    new: str

    @model_validator(mode="after")
    def meaningful_literal_replacement(self):
        if self.end_line < self.start_line or self.old == self.new:
            raise ValueError("Replacement requires an ordered range and different literal values")
        return self


class ExceptionHandler(StrictModel):
    evidence_id: Annotated[str, Field(pattern=r"^E[1-9][0-9]*$")]
    start_line: Annotated[int, Field(ge=1)]
    end_line: Annotated[int, Field(ge=1)]
    exception_type: Text

    @model_validator(mode="after")
    def ordered_handler_range(self):
        if self.end_line < self.start_line:
            raise ValueError("Exception handler end precedes start")
        return self


class EdgeCasePlan(BehaviorPlan):
    evidence_route: EvidenceRoute = "source_conditions"
    literal_replacement: LiteralReplacement | None = None
    exception_handler: ExceptionHandler | None = None
    edge_condition: Text
    expected_outcome: Text
    condition_evidence_ids: References
    outcome_evidence_ids: References

    @model_validator(mode="after")
    def valid_role_references(self):
        known = {item.evidence_id for item in self.evidence}
        for ids in (self.condition_evidence_ids, self.outcome_evidence_ids):
            if len(ids) != len(set(ids)) or not set(ids) <= known:
                raise ValueError("Condition/outcome references must be unique known evidence IDs")
        if self.evidence_route == "literal_string_replace":
            item = self.literal_replacement
            if item is None or item.evidence_id not in set(self.condition_evidence_ids) & set(self.outcome_evidence_ids):
                raise ValueError("Literal replacement must identify evidence shared by condition and outcome")
        elif self.literal_replacement is not None:
            raise ValueError("Only the literal route can include a literal replacement selector")
        if self.evidence_route == "exception_handler":
            item = self.exception_handler
            if item is None or item.evidence_id not in self.condition_evidence_ids:
                raise ValueError("Exception handler must identify condition-role evidence")
        elif self.exception_handler is not None:
            raise ValueError("Only the exception route can include a handler selector")
        return self


class EdgeCaseQuery(GroundedQuery):
    query_type: Literal["edge_case"]


class EdgeCaseReview(SemanticReview):
    edge_condition_support: Support
    expected_outcome_support: Support
    query_focus_support: Support


class EdgeCaseDecision(GroundedDecision):
    query_type: Literal["edge_case"] = "edge_case"
    edge_condition_supported: bool = False
    expected_outcome_supported: bool = False
    query_focus_supported: bool = False
    evidence_route: EvidenceRoute | None = None
    literal_replacement_verified: bool = False
    exception_handler_verified: bool = False

    @model_validator(mode="after")
    def edge_acceptance_requires_all_checks(self):
        if self.literal_replacement_verified and self.evidence_route != "literal_string_replace":
            raise ValueError("Verified replacement metadata requires the literal replacement route")
        if self.exception_handler_verified and self.evidence_route != "exception_handler":
            raise ValueError("Verified handler metadata requires the exception-handler route")
        if self.status == "ACCEPT_GROUNDED" and not (
            self.edge_condition_supported and self.expected_outcome_supported and self.query_focus_supported
        ):
            raise ValueError("Edge-case acceptance requires supported condition, outcome, and query focus")
        if self.status == "ACCEPT_GROUNDED" and self.evidence_route == "literal_string_replace" and not self.literal_replacement_verified:
            raise ValueError("Literal-replacement acceptance requires a verified string operation")
        if self.status == "ACCEPT_GROUNDED" and self.evidence_route == "exception_handler" and not self.exception_handler_verified:
            raise ValueError("Exception-handler acceptance requires a verified handler/body binding")
        return self


class EdgeCaseSample(GroundedSample):
    query_type: Literal["edge_case"] = "edge_case"
    verification: EdgeCaseDecision
    edge_condition: Text
    expected_outcome: Text
    condition_evidence_ids: References
    outcome_evidence_ids: References
    evidence_route: EvidenceRoute = "source_conditions"
    literal_replacement: LiteralReplacement | None = None
    exception_handler: ExceptionHandler | None = None

    @model_validator(mode="after")
    def exported_evidence_covers_both_roles(self):
        known = {item.evidence_id for item in self.evidence}
        if not set(self.condition_evidence_ids) <= known or not set(self.outcome_evidence_ids) <= known:
            raise ValueError("Exported evidence must cover both the edge condition and expected outcome")
        if self.evidence_route == "literal_string_replace":
            if (
                self.literal_replacement is None
                or self.literal_replacement.evidence_id not in set(self.condition_evidence_ids) & set(self.outcome_evidence_ids)
                or self.verification.evidence_route != self.evidence_route
                or not self.verification.literal_replacement_verified
            ):
                raise ValueError("Literal replacement export requires matching verified route and role evidence")
            item = next(item for item in self.evidence if item.evidence_id == self.literal_replacement.evidence_id)
            if not item.start_line <= self.literal_replacement.start_line <= self.literal_replacement.end_line <= item.end_line:
                raise ValueError("Exported replacement range must be contained in its evidence")
        elif self.literal_replacement is not None:
            raise ValueError("Only the literal route can export a replacement selector")
        if self.evidence_route == "exception_handler":
            if (
                self.exception_handler is None
                or self.exception_handler.evidence_id not in self.condition_evidence_ids
                or self.verification.evidence_route != self.evidence_route
                or not self.verification.exception_handler_verified
            ):
                raise ValueError("Exception export requires matching verified route and condition evidence")
            item = next(item for item in self.evidence if item.evidence_id == self.exception_handler.evidence_id)
            if not item.start_line <= self.exception_handler.start_line <= self.exception_handler.end_line <= item.end_line:
                raise ValueError("Exported handler range must be contained in its evidence")
        elif self.exception_handler is not None:
            raise ValueError("Only the exception route can export a handler selector")
        if self.verification.evidence_route not in (None, self.evidence_route):
            raise ValueError("Export and verification evidence routes must match")
        return self


EDGE_PLAN_ADAPTER = TypeAdapter(Annotated[EdgeCasePlan | Abstention, Field(discriminator="status")])
EDGE_QUERY_ADAPTER = TypeAdapter(Annotated[EdgeCaseQuery | Abstention, Field(discriminator="status")])
