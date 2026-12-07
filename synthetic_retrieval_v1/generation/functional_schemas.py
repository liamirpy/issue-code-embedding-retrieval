"""Shared grounded-query contracts and functional defaults; schemas are not proof."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter, model_validator


Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Operation = Literal[
    "condition", "comparison", "call", "return", "raise", "assignment",
    "arithmetic", "attribute", "subscript",
]
Relevance = Literal["direct", "contextual", "ambiguous", "unsupported", "unknown"]
Status = Literal[
    "ACCEPT_GROUNDED", "REVIEW_AMBIGUOUS", "REJECT_UNSUPPORTED",
    "INSUFFICIENT_EVIDENCE", "ERROR",
]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Abstention(StrictModel):
    status: Literal["insufficient_evidence"]
    reason: Text


class Evidence(StrictModel):
    evidence_id: Annotated[str, Field(pattern=r"^E[1-9][0-9]*$")]
    start_line: Annotated[int, Field(ge=1)]
    end_line: Annotated[int, Field(ge=1)]
    quote: Annotated[str, Field(min_length=1)]
    claim: Text
    operations: Annotated[list[Operation], Field(min_length=1)]

    @model_validator(mode="after")
    def ordered_lines(self):
        if self.end_line < self.start_line:
            raise ValueError("Evidence end precedes start")
        return self


class BehaviorPlan(StrictModel):
    status: Literal["candidate"]
    behavior: Text
    evidence: Annotated[list[Evidence], Field(min_length=1, max_length=5)]

    @model_validator(mode="after")
    def unique_evidence(self):
        ids = [item.evidence_id for item in self.evidence]
        if len(ids) != len(set(ids)):
            raise ValueError("Evidence IDs must be unique")
        return self


class GroundedQuery(StrictModel):
    status: Literal["candidate"]
    query_type: Literal["functional", "edge_case", "hypothetical_troubleshooting"]
    query: Text
    evidence_ids: Annotated[list[Text], Field(min_length=1)]
    is_hypothetical: Literal[False]
    claims_verified_bug: Literal[False]

    @model_validator(mode="after")
    def unique_references(self):
        if len(self.evidence_ids) != len(set(self.evidence_ids)):
            raise ValueError("Query evidence references must be unique")
        if self.is_hypothetical != (self.query_type == "hypothetical_troubleshooting"):
            raise ValueError("Hypothetical flag must match the query category")
        return self


class FunctionalQuery(GroundedQuery):
    query_type: Literal["functional"]


class EvidenceAssessment(StrictModel):
    evidence_id: Text
    support: Literal["supported", "unsupported", "uncertain"]
    explanation: Text


class EvidenceReview(StrictModel):
    behavior_supported: bool
    target_relevance: Relevance
    ambiguity: Literal["clear", "ambiguous", "unknown"]
    unsupported_assumptions: list[Text]
    exposes_target_identifier: bool
    evidence_assessments: Annotated[list[EvidenceAssessment], Field(min_length=1)]
    explanation: Text


class SemanticReview(EvidenceReview):
    describes_existing_behavior: bool


class GroundedDecision(StrictModel):
    status: Status
    query_type: Literal["functional", "edge_case", "hypothetical_troubleshooting"]
    source_evidence_valid: bool = False
    target_relevance: Relevance = "unknown"
    semantic_review_passed: bool = False
    ambiguity: Literal["clear", "ambiguous", "unknown"] = "unknown"
    identifier_leakage: list[Text] = Field(default_factory=list)
    is_hypothetical: Literal[False] = False
    claims_verified_bug: Literal[False] = False
    bug_reproduced: Literal[False] = False
    human_reviewed: Literal[False] = False
    reasons: Annotated[list[Text], Field(min_length=1)]

    @model_validator(mode="after")
    def acceptance_requires_all_gates(self):
        if self.is_hypothetical != (self.query_type == "hypothetical_troubleshooting"):
            raise ValueError("Hypothetical flag must match the decision category")
        if self.status == "ACCEPT_GROUNDED" and not (
            self.source_evidence_valid and self.semantic_review_passed
            and self.target_relevance == "direct" and self.ambiguity == "clear"
            and not self.identifier_leakage
        ):
            raise ValueError("Acceptance requires valid source, direct relevance, clear review, and no leakage")
        return self


class FunctionalDecision(GroundedDecision):
    query_type: Literal["functional"] = "functional"


class EmbeddingReference(StrictModel):
    path: Text
    key: Text
    dimension: Literal[256] = 256
    dtype: Literal["float32"] = "float32"


class GroundedSample(StrictModel):
    sample_id: Text
    query_type: Literal["functional", "edge_case", "hypothetical_troubleshooting"]
    query: Text
    repository: Text
    snapshot_task_id: Text
    base_commit: Text
    function_id: Text
    embedding: EmbeddingReference
    evidence: Annotated[list[Evidence], Field(min_length=1)]
    verification: GroundedDecision
    run_record: Text

    @model_validator(mode="after")
    def accepted_only(self):
        if self.verification.status != "ACCEPT_GROUNDED":
            raise ValueError("Only accepted decisions may be exported")
        if self.embedding.key != self.function_id:
            raise ValueError("Embedding key must match the selected function ID")
        if self.verification.query_type != self.query_type:
            raise ValueError("Sample and verification query categories must match")
        return self


class FunctionalSample(GroundedSample):
    query_type: Literal["functional"] = "functional"
    verification: FunctionalDecision


PLAN_ADAPTER = TypeAdapter(Annotated[BehaviorPlan | Abstention, Field(discriminator="status")])
QUERY_ADAPTER = TypeAdapter(Annotated[FunctionalQuery | Abstention, Field(discriminator="status")])

