"""Verify exact lexical guard selections and render bounded functional facts.

No guard set is a guarantee of execution. In particular, syntactically earlier
returns/raises, exceptions, loops, and helper behavior remain reachability or
semantic questions, even when every enclosing if/elif guard is preserved.
"""

from copy import deepcopy

from ..generation.functional_guard_schemas import GuardedFunctionalPlan
from ..generation.functional_schemas import BehaviorPlan
from .edge_operations import build_edge_operation_registry
from .functional_evidence import verify_evidence
from .source_relationships import build_relationship_registry


FUNCTIONAL_GUARD_SCOPE = (
    'SUPPORTED establishes exact operation identity and the complete ordered '
    'set of modeled enclosing if/elif/else/conditional-expression branch selections '
    'on one visit. It does not prove execution, sufficiency, current variable '
    'values, dataflow, helper results, exception semantics, or natural-language '
    'truth. Empty requirements do not imply unconditional execution. Earlier '
    'returns/raises are recorded as syntactically prior possibilities only. '
    'Broad functional responsibility and all paraphrases require semantic review.'
)
_SUPPORTED_OPERATIONS = {'call', 'assignment', 'return', 'raise'}


def verify_functional_guards(target, plan, snapshot_identity=None):
    plan = plan if isinstance(plan, GuardedFunctionalPlan) else GuardedFunctionalPlan.model_validate(plan)
    registry = build_edge_operation_registry(target, snapshot_identity)
    operations = {item['operation_id']: item for item in registry['operations']}
    guards = {item['fact_id']: item for item in registry['guards']}
    results = []
    for claim in plan.claims:
        status, issues = 'SUPPORTED', []
        operation = operations.get(claim.operation_id)
        asserted = [guard.model_dump(mode='json') for guard in claim.required_guards]
        required = deepcopy(operation['guard_requirements']) if operation is not None else None
        if plan.registry_id != registry['registry_id']:
            status, issues = 'UNKNOWN', ['Stale or foreign source/snapshot registry identity']
        elif operation is None or any(guard.guard_id not in guards for guard in claim.required_guards):
            status, issues = 'UNKNOWN', ['Unknown operation or guard ID']
        elif operation['operation'] not in _SUPPORTED_OPERATIONS:
            status, issues = 'UNKNOWN', ['This first verifier supports calls, assignments, returns, and raises']
        elif claim.claim_kind == 'HELPER_RESULT':
            status, issues = 'UNKNOWN', ['Helper result values and dataflow are outside this verifier']
        else:
            expected = {item['guard_id']: item['required_truth'] for item in required}
            actual = {item['guard_id']: item['required_truth'] for item in asserted}
            if any(key in expected and truth != expected[key] for key, truth in actual.items()):
                status, issues = 'CONTRADICTED', ['Asserted branch outcome conflicts with the operation\'s lexical branch selection']
            elif set(expected) - set(actual):
                status, issues = 'UNSUPPORTED_AS_STATED', ['Claim omits necessary enclosing branch selections']
            elif set(actual) - set(expected):
                status, issues = 'UNSUPPORTED_AS_STATED', ['Claim adds conditions not established as this operation\'s lexical guards']
            elif claim.claim_kind == 'ALWAYS_WHEN':
                status, issues = 'UNKNOWN', ['Even complete lexical guards cannot establish a universal execution guarantee']
            elif asserted != required:
                status, issues = 'UNSUPPORTED_AS_STATED', ['Guard order must preserve outer-to-inner lexical selections']
        results.append({
            'operation_id': claim.operation_id, 'claim_kind': claim.claim_kind,
            'status': status, 'asserted_guards': asserted, 'required_guards': required,
            'issues': issues,
        })
    statuses = {item['status'] for item in results}
    overall = next(status for status in ('CONTRADICTED', 'UNSUPPORTED_AS_STATED', 'UNKNOWN', 'SUPPORTED') if status in statuses)
    return {
        'overall_status': overall, 'registry_id': registry['registry_id'],
        'scope': FUNCTIONAL_GUARD_SCOPE, 'checks': results,
        'issues': [issue for item in results for issue in item['issues']],
        'runtime_reachability_verified': False, 'dataflow_verified': False,
        'natural_language_claims_verified': False,
    }


def materialize_functional_guards(target, plan, snapshot_identity=None):
    plan = plan if isinstance(plan, GuardedFunctionalPlan) else GuardedFunctionalPlan.model_validate(plan)
    verified = verify_functional_guards(target, plan, snapshot_identity)
    if verified['overall_status'] != 'SUPPORTED':
        raise ValueError('Functional claims lack structural support: ' + '; '.join(verified['issues']))
    registry = build_edge_operation_registry(target, snapshot_identity)
    relationships = build_relationship_registry(target)
    operations = {item['operation_id']: item for item in registry['operations']}
    guards = {item['fact_id']: item for item in registry['guards']}
    aliases = {identifier: f'test {index}' for index, identifier in enumerate(guards, 1)}
    lines, evidence, facts, explanations = target['source'].splitlines(), [], [], []
    for index, selected in enumerate(plan.claims, 1):
        operation = operations[selected.operation_id]
        requirements = operation['guard_requirements']
        selections = '; '.join(f"{aliases[g['guard_id']]} selected as {str(g['required_truth']).lower()}" for g in requirements)
        claim = f"The source contains a {operation['operation']} operation."
        claim += (' Its necessary enclosing branch selections on one visit are: ' + selections + '.') if selections else ' No enclosing modeled if/conditional-expression requirements were identified.'
        claim += ' This structural fact does not establish execution, sufficient conditions, current variable values, helper behavior, or natural-language claim truth.'
        evidence_id = f'E{index}'
        evidence.append({
            'evidence_id': evidence_id, 'start_line': operation['start_line'], 'end_line': operation['end_line'],
            'quote': '\n'.join(lines[operation['start_line'] - target['start_line']:operation['end_line'] - target['start_line'] + 1]),
            'claim': claim, 'operations': [operation['operation']],
        })
        facts.append({'evidence_id': evidence_id, 'claim': claim})
        exact = [dict(deepcopy(guards[g['guard_id']]), required_truth=g['required_truth']) for g in requirements]
        prior = [item['operation_id'] for item in registry['operations'] if item['operation'] in {'return', 'raise'} and (item['end_line'], item['end_column']) <= (operation['start_line'], operation['start_column'])]
        matching = [item for item in relationships['operations'] if item['operation'] == operation['operation'] and all(item[key] == operation[key] for key in ('start_line', 'end_line', 'start_column', 'end_column', 'expression'))]
        membership = {'try_ids': matching[0]['try_ids'], 'handler_ids': matching[0]['handler_ids']} if len(matching) == 1 else None
        conditions = '; '.join(f"({g['expression']}) selected as {str(g['required_truth']).lower()}" for g in exact) or 'no modeled enclosing branch selection'
        explanations.append({
            'evidence_id': evidence_id, 'operation': deepcopy(operation), 'required_conditions': exact,
            'statement': f"The source {operation['operation']} {operation['expression']!r} has {conditions}. These necessary lexical selections do not guarantee execution.",
            'potential_prior_exit_ids': prior, 'exception_membership': membership,
            'exception_membership_scope': 'Lexical call/raise membership where extracted; null means unavailable. No exception matching or causation is proved.',
        })
    grounded = BehaviorPlan.model_validate({'status': 'candidate', 'behavior': plan.behavior, 'evidence': evidence})
    checks = verify_evidence(grounded, target)
    if not checks['source_evidence_valid']:
        raise ValueError('Canonical functional evidence failed exact source checks')
    return {'plan': grounded.model_dump(mode='json'), 'canonical_facts': facts,
            'structural_verification': verified, 'structural_explanation': explanations}
