"""Build source-bound lexical facts for a deliberately small claim verifier.

The registry describes syntax and enclosing branch selections, not runtime
control flow. In particular, an operation being inside a try body does not
establish that it raises an exception handled by that try statement.
"""

from __future__ import annotations

import ast
import hashlib
import json
from typing import Any

from .functional_evidence import operation_inventory


RELATIONSHIP_SCOPE = (
    "Target function body only, excluding nested functions, classes, and lambdas. "
    "Calls, raises, if-statement tests, and conditional-expression tests are "
    "identified by exact source spans. Guard requirements describe necessary "
    "enclosing outcomes on one selection of that guard, not runtime values or "
    "whole-invocation mutual exclusion; loops can select differently on later "
    "visits. Try membership means lexical containment in the try body only, "
    "excluding that try's handlers, else, and finally. Handler membership means "
    "lexical containment in a handler body. No complete reachability, general "
    "execution order, exception matching, exception causation, dataflow, helper "
    "behavior, or natural-language truth is established. Empty requirement or "
    "membership lists do not imply unconditional execution. Lines are original "
    "file lines; columns are zero-based, end-exclusive UTF-8 byte offsets in "
    "the supplied target source. Fact IDs are local to this source-bound registry."
)


def build_relationship_registry(target: dict[str, Any]) -> dict[str, Any]:
    """Extract deterministic, JSON-compatible facts from a checked target.

    ``registry_id`` binds references to function identity, source file, source
    hash, and line bounds. IDs such as ``O1`` identify source nodes, never text
    matches: two identical test expressions in separate ``if`` statements have
    separate guard IDs. A condition operation includes its corresponding
    ``guard_id``; evaluating that test inherits only ancestor requirements.

    Calling the existing inventory first intentionally keeps its exact source
    hash, single-function, and line-bound validation contract.
    """
    operation_inventory(target)
    source = target["source"]
    root = ast.parse(source).body[0]
    offset = target["start_line"] - 1
    identity = {
        key: target[key]
        for key in (
            "function_id", "source_file", "source_sha256", "start_line",
            "definition_line", "end_line",
        )
    }
    registry_id = "sha256:" + hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    operations: list[dict[str, Any]] = []
    guards: list[dict[str, Any]] = []
    tries: list[dict[str, Any]] = []
    handlers: list[dict[str, Any]] = []
    nested_scopes = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
    try_types = (ast.Try,)
    if hasattr(ast, "TryStar"):
        try_types += (ast.TryStar,)

    def span(node: ast.AST) -> dict[str, int]:
        if (
            not hasattr(node, "lineno") or node.end_lineno is None
            or node.end_col_offset is None
        ):
            raise ValueError("Relationship fact does not have a complete source span")
        return {
            "start_line": offset + node.lineno,
            "end_line": offset + node.end_lineno,
            "start_column": node.col_offset,
            "end_column": node.end_col_offset,
        }

    def expression(node: ast.AST) -> str:
        result = ast.get_source_segment(source, node)
        if result is None:
            raise ValueError("Relationship fact does not have a source expression")
        return result

    def operation(
        node: ast.AST, kind: str, requirements: list[dict[str, Any]],
        try_ids: list[str], handler_ids: list[str], *, guard_id: str | None = None,
    ) -> None:
        fact = {
            "fact_id": f"O{len(operations) + 1}",
            "operation": kind,
            "expression": expression(node),
            **span(node),
            "guard_requirements": [dict(item) for item in requirements],
            "try_ids": list(try_ids),
            "handler_ids": list(handler_ids),
        }
        if guard_id is not None:
            fact["guard_id"] = guard_id
        operations.append(fact)

    def visit(
        node: ast.AST, requirements: list[dict[str, Any]],
        try_ids: list[str], handler_ids: list[str],
    ) -> None:
        if isinstance(node, nested_scopes):
            # Definitions' decorators/defaults are also outside this narrow
            # target-body inventory, matching operation_inventory's scope.
            return
        if isinstance(node, (ast.If, ast.IfExp)):
            guard_id = f"B{len(guards) + 1}"
            guards.append({
                "fact_id": guard_id,
                "kind": "if" if isinstance(node, ast.If) else "conditional_expression",
                "expression": expression(node.test),
                **span(node.test),
                "guard_requirements": [dict(item) for item in requirements],
            })
            operation(node.test, "condition", requirements, try_ids, handler_ids, guard_id=guard_id)
            # A test has to be evaluated before its own result is selected.
            # A lambda can itself be the test: the condition fact remains,
            # but its body is not visited.
            visit(node.test, requirements, try_ids, handler_ids)
            true_requirements = requirements + [{"guard_id": guard_id, "required_truth": True}]
            false_requirements = requirements + [{"guard_id": guard_id, "required_truth": False}]
            if isinstance(node, ast.If):
                for statement in node.body:
                    visit(statement, true_requirements, try_ids, handler_ids)
                # Python represents elif as an If nested in the preceding
                # orelse, preserving the preceding false requirement.
                for statement in node.orelse:
                    visit(statement, false_requirements, try_ids, handler_ids)
            else:
                visit(node.body, true_requirements, try_ids, handler_ids)
                visit(node.orelse, false_requirements, try_ids, handler_ids)
            return
        if isinstance(node, try_types):
            try_id = f"T{len(tries) + 1}"
            tries.append({
                "fact_id": try_id,
                "kind": "try_star" if type(node).__name__ == "TryStar" else "try",
                **span(node),
            })
            for statement in node.body:
                visit(statement, requirements, try_ids + [try_id], handler_ids)
            for handler in node.handlers:
                handler_id = f"H{len(handlers) + 1}"
                handlers.append({
                    "fact_id": handler_id,
                    "try_id": try_id,
                    "exception_expression": expression(handler.type) if handler.type is not None else None,
                    **span(handler),
                })
                # An except type expression is not part of its handler body.
                if handler.type is not None:
                    visit(handler.type, requirements, try_ids, handler_ids)
                for statement in handler.body:
                    visit(statement, requirements, try_ids, handler_ids + [handler_id])
            for statement in node.orelse:
                visit(statement, requirements, try_ids, handler_ids)
            for statement in node.finalbody:
                visit(statement, requirements, try_ids, handler_ids)
            return
        if isinstance(node, ast.Call):
            operation(node, "call", requirements, try_ids, handler_ids)
        elif isinstance(node, ast.Raise):
            operation(node, "raise", requirements, try_ids, handler_ids)
        for child in ast.iter_child_nodes(node):
            visit(child, requirements, try_ids, handler_ids)

    for statement in root.body:
        visit(statement, [], [], [])
    return {
        "registry_id": registry_id,
        "target_identity": identity,
        "scope": RELATIONSHIP_SCOPE,
        "operations": operations,
        "guards": guards,
        "tries": tries,
        "handlers": handlers,
    }
