"""Resolve edge-condition operation selections against a source-bound registry.

The registry reuses the existing target-body operation inventory. Additional
columns distinguish identical expressions on one line; they do not broaden
that inventory's scope. Relationships establish necessary lexical branch
selections only. They do not establish reachability, dataflow, natural-language
truth, helper behavior, or an observed defect.
"""

from __future__ import annotations

import ast
from copy import deepcopy
import hashlib
import json
from typing import Any

from pydantic import BaseModel

from ..generation.edge_case_schemas import EdgeCasePlan
from .functional_evidence import operation_inventory, verify_evidence
from .source_relationships import build_relationship_registry


REGISTRY_VERSION = "edge_operation_ids_v1"
EDGE_OPERATION_SCOPE = (
    "Exact target-function operations, excluding nested functions, classes, "
    "and lambdas. If/elif/else and conditional-expression requirements describe "
    "necessary lexical branch selections on one visit, not complete runtime "
    "reachability, exception flow, execution order, dataflow, or the truth of "
    "natural-language proposals. A while test is inventoried but cannot be "
    "selected as a controlling condition by this resolver. All inherited "
    "conditions are preserved. Empty requirements do not imply unconditional "
    "execution. IDs are local to the exact registry identity, including the "
    "supplied snapshot identity. Columns are zero-based, end-exclusive UTF-8 "
    "byte offsets in the supplied target source."
)
_OUTCOME_OPERATIONS = {"return", "raise", "call", "assignment"}
_ROLE_FIELDS = (
    ("condition", "condition_operation_ids"),
    ("outcome", "outcome_operation_ids"),
    ("supporting", "supporting_operation_ids"),
)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _located_operations(source: str) -> list[tuple[str, ast.AST]]:
    """Mirror inventory order solely to attach exact AST byte-column spans.

    The caller checks every row against the existing inventory, so a future
    extractor change fails closed instead of silently assigning mismatched IDs.
    """
    root = ast.parse(source).body[0]
    result: list[tuple[str, ast.AST]] = []

    class Collector(ast.NodeVisitor):
        def visit_FunctionDef(self, node):
            return

        visit_AsyncFunctionDef = visit_FunctionDef
        visit_ClassDef = visit_FunctionDef
        visit_Lambda = visit_FunctionDef

        def generic_visit(self, node):
            selected, kind = node, None
            if isinstance(node, (ast.If, ast.While, ast.IfExp)):
                selected, kind = node.test, "condition"
            elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub, ast.Invert)):
                kind = "arithmetic"
            else:
                for cls, name in (
                    (ast.Compare, "comparison"), (ast.Call, "call"),
                    (ast.Return, "return"), (ast.Raise, "raise"),
                    ((ast.Assign, ast.AnnAssign, ast.AugAssign), "assignment"),
                    (ast.BinOp, "arithmetic"), (ast.Attribute, "attribute"),
                    (ast.Subscript, "subscript"),
                ):
                    if isinstance(node, cls):
                        kind = name
                        break
            if kind is not None:
                result.append((kind, selected))
            super().generic_visit(node)

    collector = Collector()
    for statement in root.body:
        collector.visit(statement)
    return result


def _span_key(fact: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(fact[key] for key in (
        "expression", "start_line", "end_line", "start_column", "end_column",
    ))


def build_edge_operation_registry(
    target: dict[str, Any], snapshot_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build deterministic IDs bound to exact source and optional snapshot.

    Local IDs such as ``O1`` are valid only alongside this ``registry_id``.
    Registry content participates in the hash, making changes to extraction
    semantics invalidate old references even if the source itself is unchanged.
    """
    inventory = operation_inventory(target)
    relationship = build_relationship_registry(target)
    located = _located_operations(target["source"])
    if len(inventory) != len(located):
        raise ValueError("Operation location walk disagrees with the existing inventory")
    guards = deepcopy(relationship["guards"])
    guard_by_span = {_span_key(guard): guard for guard in guards}
    if len(guard_by_span) != len(guards):
        raise ValueError("Distinct controlling guards have indistinguishable source spans")
    offset = target["start_line"] - 1
    operations = []
    for index, (fact, (kind, node)) in enumerate(zip(inventory, located), 1):
        if not (
            fact["operation"] == kind
            and fact["start_line"] == offset + node.lineno
            and fact["end_line"] == offset + node.end_lineno
            and fact["expression"] == ast.get_source_segment(target["source"], node)
        ):
            raise ValueError("Operation location walk disagrees with the existing inventory")
        item = {
            "operation_id": f"O{index}", **deepcopy(fact),
            "start_column": node.col_offset, "end_column": node.end_col_offset,
        }
        requirements = []
        for requirement in fact["execution_conditions"]:
            guard = guard_by_span.get(_span_key(requirement))
            if guard is None:
                raise ValueError("Execution condition has no exact controlling guard")
            requirements.append({
                "guard_id": guard["fact_id"],
                "required_truth": requirement["required_truth"],
            })
        item["guard_requirements"] = requirements
        if kind == "condition":
            guard = guard_by_span.get(_span_key(item))
            if guard is not None:
                item["guard_id"] = guard["fact_id"]
        operations.append(item)
    identity = deepcopy(relationship["target_identity"])
    snapshot = deepcopy(snapshot_identity) if snapshot_identity is not None else None
    if snapshot is not None and not isinstance(snapshot, dict):
        raise ValueError("Snapshot identity must be a dictionary or None")
    payload = {
        "registry_version": REGISTRY_VERSION,
        "target_identity": identity, "snapshot_identity": snapshot,
        "scope": EDGE_OPERATION_SCOPE, "operations": operations, "guards": guards,
    }
    return {"registry_id": "sha256:" + hashlib.sha256(_canonical(payload).encode()).hexdigest(), **payload}


def _selection(raw: dict[str, Any], registry: dict[str, Any]) -> dict[str, list[str]]:
    if not isinstance(raw, dict) or set(raw) != {
        "registry_id", *[field for _, field in _ROLE_FIELDS],
    }:
        raise ValueError("Operation selection must contain exactly the registry identity and three role lists")
    if raw["registry_id"] != registry["registry_id"]:
        raise ValueError("Operation selection has a stale or foreign registry identity")
    known = {item["operation_id"] for item in registry["operations"]}
    roles = {}
    all_ids: list[str] = []
    for role, field in _ROLE_FIELDS:
        values = raw[field]
        if (
            not isinstance(values, list)
            or any(not isinstance(value, str) or value not in known for value in values)
            or len(values) != len(set(values))
            or (role != "supporting" and not values)
        ):
            raise ValueError(f"{field} must contain unique known operation IDs and required roles cannot be empty")
        roles[role] = list(values)
        all_ids.extend(values)
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("An operation cannot occupy more than one evidence role")
    if not 2 <= len(all_ids) <= 5:
        raise ValueError("Operation selection requires between two and five evidence operations")
    return roles


def _aliases(registry: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    guard_aliases = {
        guard["fact_id"]: f"test {index}"
        for index, guard in enumerate(registry["guards"], 1)
    }
    operation_aliases = {}
    counts: dict[str, int] = {}
    for operation in registry["operations"]:
        kind = operation["operation"]
        counts[kind] = counts.get(kind, 0) + 1
        operation_aliases[operation["operation_id"]] = (
            guard_aliases[operation["guard_id"]] if "guard_id" in operation
            else f"{kind} operation {counts[kind]}"
        )
    return operation_aliases, guard_aliases


def materialize_edge_operation_plan(
    target: dict[str, Any], structured_plan: BaseModel | dict[str, Any],
    snapshot_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve IDs into checked legacy evidence without trusting model spans.

    Free-form behavior, condition, and outcome remain proposals for semantic
    review. All evidence quotations, ranges, tags, canonical factual claims,
    and branch truth requirements are derived in Python. No model-generated
    evidence is accepted by this boundary.
    """
    raw = structured_plan.model_dump(mode="json") if isinstance(structured_plan, BaseModel) else deepcopy(structured_plan)
    if not isinstance(raw, dict) or set(raw) != {
        "status", "evidence_route", "behavior", "edge_condition", "expected_outcome", "operation_selection",
    }:
        raise ValueError("Structured source-condition plan has missing or unrecognized fields")
    if raw["status"] != "candidate" or raw["evidence_route"] != "source_conditions":
        raise ValueError("Operation resolution only supports candidate source_conditions plans")
    registry = build_edge_operation_registry(target, snapshot_identity)
    roles = _selection(raw["operation_selection"], registry)
    operations = {item["operation_id"]: item for item in registry["operations"]}
    conditions = [operations[item] for item in roles["condition"]]
    outcomes = [operations[item] for item in roles["outcome"]]
    if any(item["operation"] != "condition" or "guard_id" not in item for item in conditions):
        raise ValueError("Condition role requires an exact controlling if/conditional-expression operation ID")
    if any(item["operation"] not in _OUTCOME_OPERATIONS for item in outcomes):
        raise ValueError("Outcome role requires a return, raise, call, or assignment operation")
    relations = []
    selected_truths = {}
    for condition in conditions:
        guard_id = condition["guard_id"]
        truths = []
        for outcome in outcomes:
            matches = [requirement for requirement in outcome["guard_requirements"] if requirement["guard_id"] == guard_id]
            if len(matches) != 1:
                raise ValueError("Every selected condition must lexically guard every selected outcome")
            truth = matches[0]["required_truth"]
            truths.append(truth)
            relations.append({
                "condition_operation_id": condition["operation_id"],
                "outcome_operation_id": outcome["operation_id"],
                "guard_id": guard_id, "required_truth": truth,
            })
        if len(set(truths)) != 1:
            raise ValueError("Selected outcomes require conflicting outcomes of a selected condition")
        selected_truths[condition["operation_id"]] = truths[0]

    operation_aliases, guard_aliases = _aliases(registry)
    lines = target["source"].splitlines()
    evidence = []
    canonical_facts = []
    role_map = {role: [] for role, _ in _ROLE_FIELDS}
    operation_evidence_map = {}
    for role, _ in _ROLE_FIELDS:
        for operation_id in roles[role]:
            operation = operations[operation_id]
            alias = operation_aliases[operation_id]
            claim = f"The source contains {alias}."
            if operation["guard_requirements"]:
                qualifications = "; ".join(
                    f"{guard_aliases[requirement['guard_id']]} selected as {str(requirement['required_truth']).lower()}"
                    for requirement in operation["guard_requirements"]
                )
                claim += f" Its necessary enclosing branch selections are: {qualifications}."
            if role == "condition":
                truth = str(selected_truths[operation_id]).lower()
                claim += f" Every selected outcome operation is lexically enclosed by the {truth} outcome of this test on one selection."
            claim += " These source relationships do not establish execution, dataflow, or natural-language claim truth."
            evidence_id = f"E{len(evidence) + 1}"
            evidence.append({
                "evidence_id": evidence_id,
                "start_line": operation["start_line"], "end_line": operation["end_line"],
                "quote": "\n".join(lines[operation["start_line"] - target["start_line"]:operation["end_line"] - target["start_line"] + 1]),
                "claim": claim, "operations": [operation["operation"]],
            })
            role_map[role].append(evidence_id)
            operation_evidence_map[operation_id] = evidence_id
            canonical_facts.append({
                "evidence_id": evidence_id, "operation_id": operation_id,
                "role": role, "claim": claim,
            })
    plan = EdgeCasePlan.model_validate({
        "status": "candidate", "evidence_route": "source_conditions",
        "behavior": raw["behavior"], "edge_condition": raw["edge_condition"],
        "expected_outcome": raw["expected_outcome"], "evidence": evidence,
        "condition_evidence_ids": role_map["condition"],
        "outcome_evidence_ids": role_map["outcome"],
    })
    source_checks = verify_evidence(plan, target)
    if not source_checks["source_evidence_valid"]:
        raise ValueError("Resolved evidence failed source checks: " + "; ".join(source_checks["issues"]))
    return {
        "plan": plan.model_dump(mode="json"), "canonical_facts": canonical_facts,
        "operation_resolution": {
            "overall_status": "SUPPORTED", "registry_id": registry["registry_id"],
            "registry_version": REGISTRY_VERSION, "scope": EDGE_OPERATION_SCOPE,
            "selection": deepcopy(raw["operation_selection"]),
            "role_evidence_map": role_map,
            "operation_evidence_map": operation_evidence_map,
            "condition_outcome_relationships": relations,
            "selected_operation_facts": [deepcopy(operations[item]) for role, _ in _ROLE_FIELDS for item in roles[role]],
            "natural_language_claims_verified": False,
            "runtime_reachability_verified": False, "dataflow_verified": False,
        },
    }
