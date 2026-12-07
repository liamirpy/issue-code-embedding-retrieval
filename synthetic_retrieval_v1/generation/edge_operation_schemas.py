"""Version 2 analyst selection contract; legacy evidence stays internal."""

from typing import Annotated, Literal

from pydantic import Field, TypeAdapter, model_validator

from .functional_schemas import Abstention, StrictModel, Text
from .edge_case_schemas import EdgeCaseDecision, EdgeCasePlan, EdgeCaseSample


class OperationSelection(StrictModel):
    registry_id: Text
    condition_operation_ids: Annotated[list[Text], Field(min_length=1, max_length=5)]
    outcome_operation_ids: Annotated[list[Text], Field(min_length=1, max_length=5)]
    supporting_operation_ids: Annotated[list[Text], Field(max_length=5)] = Field(default_factory=list)

    @model_validator(mode="after")
    def unique_roles(self):
        roles = (self.condition_operation_ids, self.outcome_operation_ids, self.supporting_operation_ids)
        flat = [identifier for role in roles for identifier in role]
        if len(flat) != len(set(flat)):
            raise ValueError("Operation selections must be unique within and across roles")
        if len(flat) > 5:
            raise ValueError("Select at most five operations in total")
        return self


class OperationEdgePlan(StrictModel):
    status: Literal["candidate"]
    evidence_route: Literal["source_conditions"]
    behavior: Text
    edge_condition: Text
    expected_outcome: Text
    operation_selection: OperationSelection


class LiteralEdgeAnalystPlan(EdgeCasePlan):
    evidence_route: Literal["literal_string_replace"]


class ExceptionEdgeAnalystPlan(EdgeCasePlan):
    evidence_route: Literal["exception_handler"]


EdgeCandidate = Annotated[
    OperationEdgePlan | LiteralEdgeAnalystPlan | ExceptionEdgeAnalystPlan,
    Field(discriminator="evidence_route"),
]
EDGE_V2_PLAN_ADAPTER = TypeAdapter(EdgeCandidate | Abstention)


class EdgeV2Decision(EdgeCaseDecision):
    contract_version: Literal[2] = 2
    operation_selection_verified: bool = False

    @model_validator(mode="after")
    def verified_source_selection(self):
        if self.operation_selection_verified and self.evidence_route != "source_conditions":
            raise ValueError("Verified operation selection requires source_conditions")
        if self.status == "ACCEPT_GROUNDED" and self.evidence_route == "source_conditions" and not self.operation_selection_verified:
            raise ValueError("Version 2 source acceptance requires verified operation selection")
        return self


class EdgeV2Sample(EdgeCaseSample):
    generation_contract_version: Literal[2] = 2
    verification: EdgeV2Decision
    operation_plan: OperationEdgePlan | None = None
    operation_resolution: dict | None = None

    @model_validator(mode="after")
    def selected_source_metadata(self):
        if self.verification.evidence_route != self.evidence_route:
            raise ValueError("Version 2 export requires exact verification route")
        if self.evidence_route == "source_conditions":
            if self.operation_plan is None or self.operation_resolution is None or not self.verification.operation_selection_verified:
                raise ValueError("Version 2 source export requires operation plan and resolution")
        elif self.operation_plan is not None or self.operation_resolution is not None:
            raise ValueError("Other routes cannot export source-operation selections")
        return self
