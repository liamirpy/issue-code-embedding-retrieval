"""Describe enclosing Python branches without claiming complete reachability.

Conditions record the result of a test when its branch was selected. They do
not assert that evaluating the test again at an enclosed operation would give
the same result. Loops may select different branches on different visits.
"""

from __future__ import annotations

import ast
from typing import Any


def execution_conditions_by_node(
    root: ast.FunctionDef | ast.AsyncFunctionDef,
    source: str,
    offset: int,
) -> dict[int, list[dict[str, Any]]]:
    """Map target-body nodes to necessary enclosing branch selections.

    ``root`` must be parsed from ``source``; ``offset`` converts its local line
    numbers to repository lines. Keys use object identity for in-memory lookup
    only. Exported facts contain source text, line bounds, UTF-8 byte column
    offsets in the supplied source (zero-based, end exclusive), and required
    truth at the enclosing branch selection, not after subsequent assignments.

    Only ``if`` statements and conditional expressions add requirements. An
    ``elif`` is represented by Python's AST as an ``if`` in the preceding
    ``else``, so it inherits that preceding test's false requirement. Test
    evaluation itself inherits only its ancestors' requirements.

    This is not a control-flow graph: preceding returns/raises, exception paths,
    loop execution, boolean short-circuiting, comprehensions, and match guards
    do not add requirements. Nested functions, lambdas, and classes are not
    traversed, matching the target operation inventory's scope. Their own node
    can still identify an enclosing test expression. An empty list means no
    tracked enclosing branch requirement, not unconditional execution.
    """
    result: dict[int, list[dict[str, Any]]] = {id(root): []}
    nested_scopes = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)

    def requirement(test: ast.expr, truth: bool) -> dict[str, Any]:
        expression = ast.get_source_segment(source, test)
        if expression is None or test.end_lineno is None or test.end_col_offset is None:
            raise ValueError("Branch test does not have a source span")
        return {
            "expression": expression,
            "start_line": offset + test.lineno,
            "end_line": offset + test.end_lineno,
            "start_column": test.col_offset,
            "end_column": test.end_col_offset,
            "required_truth": truth,
        }

    def visit(node: ast.AST, conditions: list[dict[str, Any]]) -> None:
        # Operator/context marker objects can be shared between AST nodes and
        # have no source location. They are not target operations.
        if hasattr(node, "lineno"):
            result[id(node)] = list(conditions)
        if isinstance(node, nested_scopes):
            # A lambda can itself be an if/conditional-expression test. Keep
            # its node available for that condition fact without entering its
            # body (or a nested definition's decorators/defaults).
            return
        if isinstance(node, (ast.If, ast.IfExp)):
            visit(node.test, conditions)
            true_conditions = conditions + [requirement(node.test, True)]
            false_conditions = conditions + [requirement(node.test, False)]
            if isinstance(node, ast.If):
                for statement in node.body:
                    visit(statement, true_conditions)
                for statement in node.orelse:
                    visit(statement, false_conditions)
            else:
                visit(node.body, true_conditions)
                visit(node.orelse, false_conditions)
            return
        for child in ast.iter_child_nodes(node):
            visit(child, conditions)

    for statement in root.body:
        visit(statement, [])
    return result
