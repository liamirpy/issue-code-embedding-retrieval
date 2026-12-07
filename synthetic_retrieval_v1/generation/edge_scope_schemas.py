"""Edge contract 3 requires an explicit reachability assumption in the query."""

import re
from typing import Annotated, Literal

from pydantic import Field, StringConstraints, TypeAdapter, model_validator

from .functional_schemas import Abstention, StrictModel
from .edge_case_schemas import EdgeCaseQuery, EdgeCaseReview
from .edge_operation_schemas import (
    OperationEdgePlan, LiteralEdgeAnalystPlan, ExceptionEdgeAnalystPlan,
    EdgeV2Decision, EdgeV2Sample,
)


SCOPE_KIND = 'selected_source_region_reached'
SCOPE_PREFIX = 'Assuming execution reaches the relevant source region, '
SCOPE_ASSUMPTION = (
    'The selected source region is assumed to be reached. Earlier returns, '
    'exceptions, and other paths may bypass it. Reachability is not verified.'
)
ScopedQueryText = Annotated[str, StringConstraints(
    strip_whitespace=True, min_length=1, pattern='^' + re.escape(SCOPE_PREFIX) + r'\S',
)]


class ExecutionScope(StrictModel):
    kind: Literal['selected_source_region_reached'] = SCOPE_KIND
    assumption: Literal[SCOPE_ASSUMPTION] = SCOPE_ASSUMPTION
    runtime_reachability_verified: Literal[False] = False


class ScopedOperationEdgePlan(OperationEdgePlan):
    execution_scope: Literal['selected_source_region_reached']


class ScopedLiteralEdgePlan(LiteralEdgeAnalystPlan):
    execution_scope: Literal['selected_source_region_reached']


class ScopedExceptionEdgePlan(ExceptionEdgeAnalystPlan):
    execution_scope: Literal['selected_source_region_reached']


SCOPED_EDGE_PLAN_ADAPTER = TypeAdapter(
    ScopedOperationEdgePlan | ScopedLiteralEdgePlan | ScopedExceptionEdgePlan | Abstention
)


class ScopedEdgeQuery(EdgeCaseQuery):
    query: ScopedQueryText
    execution_scope: Literal['selected_source_region_reached']


SCOPED_EDGE_QUERY_ADAPTER = TypeAdapter(ScopedEdgeQuery | Abstention)


class ScopedEdgeReview(EdgeCaseReview):
    execution_scope_support: Literal['supported', 'unsupported', 'uncertain']


class ScopedEdgeDecision(EdgeV2Decision):
    contract_version: Literal[3] = 3
    execution_scope: Literal['selected_source_region_reached'] | None = None
    scope_preserved: bool = False
    execution_scope_supported: bool = False
    runtime_reachability_verified: Literal[False] = False

    @model_validator(mode='after')
    def scoped_acceptance(self):
        if self.status == 'ACCEPT_GROUNDED' and not (
            self.execution_scope == SCOPE_KIND and self.scope_preserved and self.execution_scope_supported
        ):
            raise ValueError('Edge contract 3 acceptance requires preserved and reviewed execution scope')
        return self


class ScopedEdgeSample(EdgeV2Sample):
    generation_contract_version: Literal[3] = 3
    query: ScopedQueryText
    verification: ScopedEdgeDecision
    operation_plan: ScopedOperationEdgePlan | None = None
    execution_scope: ExecutionScope
