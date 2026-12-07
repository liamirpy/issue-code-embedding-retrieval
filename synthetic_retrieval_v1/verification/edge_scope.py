"""Carry a reachability assumption without asserting a reachability proof."""

from copy import deepcopy

from ..generation.edge_case_schemas import EdgeCasePlan
from ..generation.edge_operation_schemas import OperationEdgePlan
from ..generation.edge_scope_schemas import (
    ExecutionScope, SCOPE_KIND, SCOPE_PREFIX, ScopedOperationEdgePlan,
    ScopedEdgeDecision, SCOPED_EDGE_PLAN_ADAPTER,
)
from .edge_operations import materialize_edge_operation_plan
from .edge_case_evidence import decide_edge_case


def materialize_scoped_edge(target, plan, snapshot_identity=None):
    plan = SCOPED_EDGE_PLAN_ADAPTER.validate_python(plan.model_dump(mode='json'))
    raw = plan.model_dump(mode='json')
    raw.pop('execution_scope')
    if isinstance(plan, ScopedOperationEdgePlan):
        base = OperationEdgePlan.model_validate(raw)
        rendered = materialize_edge_operation_plan(target, base, snapshot_identity)
    else:
        base = EdgeCasePlan.model_validate(raw)
        rendered = {'plan': base.model_dump(mode='json'), 'canonical_facts': [
            {'evidence_id': e.evidence_id, 'claim': e.claim, 'natural_language_claims_verified': False}
            for e in base.evidence
        ]}
    rendered = deepcopy(rendered)
    for item in rendered['plan']['evidence']:
        item['claim'] = SCOPE_PREFIX + item['claim']
    for item in rendered['canonical_facts']:
        item['claim'] = SCOPE_PREFIX + item['claim']
    rendered['execution_scope'] = ExecutionScope().model_dump(mode='json')
    return rendered


def scope_payload(payload, execution_scope):
    scope = ExecutionScope.model_validate(execution_scope)
    result = deepcopy(payload)
    if 'execution_scope' in result or 'required_query_prefix' in result:
        raise ValueError('Scope payload already contains reserved scope fields')
    result['execution_scope'] = scope.model_dump(mode='json')
    result['required_query_prefix'] = SCOPE_PREFIX
    return result


def decide_scoped_edge(query, target, checks, review, operation_selection_verified):
    base = decide_edge_case(query, target, checks, review).model_dump(mode='json')
    preserved = query.execution_scope == SCOPE_KIND and query.query.startswith(SCOPE_PREFIX)
    supported = review.execution_scope_support == 'supported'
    if not preserved or review.execution_scope_support == 'unsupported':
        base.update(status='REJECT_UNSUPPORTED', semantic_review_passed=False)
        base['reasons'].append('The execution-scope assumption is missing or unsupported')
    elif not supported and base['status'] != 'REJECT_UNSUPPORTED':
        base.update(status='REVIEW_AMBIGUOUS', semantic_review_passed=False)
        base['reasons'].append('Execution scope remains semantically uncertain')
    return ScopedEdgeDecision.model_validate({
        **base, 'contract_version': 3,
        'operation_selection_verified': operation_selection_verified,
        'execution_scope': SCOPE_KIND, 'scope_preserved': preserved,
        'execution_scope_supported': supported,
    })
