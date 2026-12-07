"""Source-bound functional selections; semantic proposals remain unverified."""

from typing import Annotated, Literal

from pydantic import Field, TypeAdapter, model_validator

from .functional_schemas import Abstention, FunctionalDecision, FunctionalSample, StrictModel, Text


GuardStatus = Literal['SUPPORTED', 'UNSUPPORTED_AS_STATED', 'CONTRADICTED', 'UNKNOWN']


class GuardRequirement(StrictModel):
    guard_id: Text
    required_truth: bool


class GuardedFunctionalClaim(StrictModel):
    operation_id: Text
    claim_kind: Literal['CONDITIONAL_OPERATION', 'ALWAYS_WHEN', 'HELPER_RESULT']
    required_guards: list[GuardRequirement]

    @model_validator(mode='after')
    def unique_guards(self):
        ids = [guard.guard_id for guard in self.required_guards]
        if len(ids) != len(set(ids)):
            raise ValueError('A guard may occur only once in a functional claim')
        return self


class GuardedFunctionalPlan(StrictModel):
    status: Literal['candidate']
    behavior: Text
    registry_id: Text
    claims: Annotated[list[GuardedFunctionalClaim], Field(min_length=1, max_length=5)]

    @model_validator(mode='after')
    def unique_operations(self):
        ids = [claim.operation_id for claim in self.claims]
        if len(ids) != len(set(ids)):
            raise ValueError('Functional operation selections must be unique')
        return self


FUNCTIONAL_V2_PLAN_ADAPTER = TypeAdapter(GuardedFunctionalPlan | Abstention)


class GuardedFunctionalDecision(FunctionalDecision):
    contract_version: Literal[2] = 2
    structural_status: GuardStatus | None = None
    runtime_reachability_verified: Literal[False] = False
    natural_language_claims_verified: Literal[False] = False

    @model_validator(mode='after')
    def require_structural_support(self):
        if self.status == 'ACCEPT_GROUNDED' and self.structural_status != 'SUPPORTED':
            raise ValueError('Functional contract 2 acceptance requires structural support')
        return self


class GuardedFunctionalSample(FunctionalSample):
    generation_contract_version: Literal[2] = 2
    verification: GuardedFunctionalDecision
    operation_plan: GuardedFunctionalPlan
    structural_verification: dict
    structural_explanation: list[dict]

    @model_validator(mode='after')
    def require_verified_metadata(self):
        if self.structural_verification.get('overall_status') != 'SUPPORTED':
            raise ValueError('Functional contract 2 export requires supported structural metadata')
        if not self.structural_explanation:
            raise ValueError('Functional contract 2 export requires canonical explanation metadata')
        return self
