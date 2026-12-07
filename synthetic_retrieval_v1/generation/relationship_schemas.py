"""Strict, source-bound relationship assertions shared by generation and checking.

These schemas express claims, not verdicts. The verifier rebuilds the referenced
registry from source; model-supplied identifiers or schema validity are no proof.
"""

from typing import Annotated, Literal

from pydantic import Field, model_validator

from .functional_schemas import StrictModel, Text


ClaimId = Annotated[str, Field(pattern=r"^C[1-9][0-9]*$")]
OperationId = Annotated[str, Field(pattern=r"^O[1-9][0-9]*$")]
GuardId = Annotated[str, Field(pattern=r"^B[1-9][0-9]*$")]
TryId = Annotated[str, Field(pattern=r"^T[1-9][0-9]*$")]
HandlerId = Annotated[str, Field(pattern=r"^H[1-9][0-9]*$")]


class OperationPresent(StrictModel):
    claim_id: ClaimId
    relation: Literal["OPERATION_PRESENT"]
    operation_id: OperationId


class UnderGuard(StrictModel):
    claim_id: ClaimId
    relation: Literal["OPERATION_UNDER_GUARD"]
    operation_id: OperationId
    guard_id: GuardId
    required_truth: bool


class CallInsideTry(StrictModel):
    claim_id: ClaimId
    relation: Literal["CALL_INSIDE_TRY"]
    call_id: OperationId
    try_id: TryId


class HandlerContainsRaise(StrictModel):
    claim_id: ClaimId
    relation: Literal["HANDLER_CONTAINS_RAISE"]
    handler_id: HandlerId
    raise_id: OperationId


class BranchContainsRaise(StrictModel):
    claim_id: ClaimId
    relation: Literal["BRANCH_CONTAINS_RAISE"]
    guard_id: GuardId
    required_truth: bool
    raise_id: OperationId


class SelectionPair(StrictModel):
    claim_id: ClaimId
    first_operation_id: OperationId
    second_operation_id: OperationId
    selection_id: GuardId


class MutuallyExclusive(SelectionPair):
    relation: Literal["MUTUALLY_EXCLUSIVE_SAME_SELECTION"]


class CoOccurs(SelectionPair):
    # A diagnostic probe of the necessary co-occurrence asserted by the old
    # false sequence. Compatible guards never prove that it executes.
    relation: Literal["CO_OCCURS_IN_SAME_SELECTION"]


class CallAlwaysRaises(StrictModel):
    # Explicitly out of scope, retained to demonstrate UNKNOWN rather than
    # letting a reviewer turn an unproved runtime assertion into a proof.
    claim_id: ClaimId
    relation: Literal["CALL_ALWAYS_RAISES"]
    call_id: OperationId
    exception_expression: Text


RelationshipClaim = Annotated[
    OperationPresent | UnderGuard | CallInsideTry | HandlerContainsRaise | BranchContainsRaise
    | MutuallyExclusive | CoOccurs | CallAlwaysRaises,
    Field(discriminator="relation"),
]


class RelationshipClaims(StrictModel):
    registry_id: Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]
    claims: Annotated[list[RelationshipClaim], Field(min_length=1, max_length=32)]

    @model_validator(mode="after")
    def unique_claim_ids(self):
        ids = [claim.claim_id for claim in self.claims]
        if len(ids) != len(set(ids)):
            raise ValueError("Claim IDs must be unique")
        return self

