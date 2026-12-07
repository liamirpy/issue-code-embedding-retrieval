"""Bind ordinary except clauses to their own target-body operations.

These are syntax facts, not exception-flow or class-inheritance analysis. The
inventory never imports or executes repository source.
"""

from __future__ import annotations

import ast

from .functional_evidence import operation_inventory


EXCEPTION_HANDLER_SCOPE = (
    "Exact ordinary except syntax and operations inside its handler body only. "
    "Exception type text is not resolved to a runtime class; inheritance, helper "
    "error causes, preceding-handler matching, reachability, and final results "
    "after finally blocks are not proven. Nested scopes and nested except "
    "handlers do not supply this handler's outcome operations."
)


def _named_type(node):
    if isinstance(node, ast.Name):
        return True
    return isinstance(node, ast.Attribute) and _named_type(node.value)


def exception_handler_inventory(target):
    """Expose selectable Name/Attribute handlers in the exact target source.

    Bare except, tuple types, except*, and handlers in nested functions/classes/
    lambdas are deliberately unavailable in this first route. A nested ordinary
    handler can be selected separately, but its body is never credited to an
    enclosing handler's outcome evidence.
    """
    operations = operation_inventory(target)  # Also checks hash and AST bounds.
    source = target["source"]
    root = ast.parse(source).body[0]
    offset = target["start_line"] - 1
    nested_scopes = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
    facts = []

    def handling_operations(handler):
        signatures = set()

        def visit(node):
            if isinstance(node, nested_scopes + (ast.ExceptHandler,)):
                return
            kind = None
            for cls, label in (
                (ast.Return, "return"), (ast.Raise, "raise"),
                (ast.Call, "call"), ((ast.Assign, ast.AnnAssign, ast.AugAssign), "assignment"),
            ):
                if isinstance(node, cls):
                    kind = label
                    break
            if kind:
                signatures.add((kind, offset + node.lineno, offset + node.end_lineno,
                                ast.get_source_segment(source, node)))
            for child in ast.iter_child_nodes(node):
                visit(child)

        for statement in handler.body:
            visit(statement)
        return [item for item in operations if (
            item["operation"], item["start_line"], item["end_line"], item["expression"]
        ) in signatures]

    def visit(node):
        if isinstance(node, nested_scopes) or isinstance(node, ast.TryStar):
            return
        if isinstance(node, ast.Try):
            for index, handler in enumerate(node.handlers):
                if _named_type(handler.type):
                    facts.append({
                        "start_line": offset + handler.lineno,
                        "end_line": offset + handler.end_lineno,
                        "exception_type": ast.get_source_segment(source, handler.type),
                        "bound_name": handler.name,
                        "try_start_line": offset + node.lineno,
                        "try_end_line": offset + node.end_lineno,
                        "protected_body_start_line": offset + node.body[0].lineno,
                        "protected_body_end_line": offset + node.body[-1].end_lineno,
                        "handler_index": index,
                        "preceding_exception_types": [
                            ast.get_source_segment(source, item.type) if item.type is not None else None
                            for item in node.handlers[:index]
                        ],
                        "has_else": bool(node.orelse),
                        "has_finally": bool(node.finalbody),
                        "body_operations": handling_operations(handler),
                        "scope": EXCEPTION_HANDLER_SCOPE,
                    })
        for child in ast.iter_child_nodes(node):
            visit(child)

    for statement in root.body:
        visit(statement)
    return facts
