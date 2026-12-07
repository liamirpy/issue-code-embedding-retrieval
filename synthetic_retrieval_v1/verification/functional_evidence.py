"""Check source membership and AST operations; never infer NL truth from syntax."""

from __future__ import annotations

import ast
import hashlib
from pathlib import PurePosixPath
import re
import textwrap
import unicodedata
from typing import Any

from ..generation.functional_schemas import BehaviorPlan, EvidenceReview, FunctionalDecision, GroundedQuery
from .execution_conditions import execution_conditions_by_node


EXECUTION_CONDITION_SCOPE = (
    "Necessary enclosing if/elif/else and conditional-expression test outcomes, "
    "on one visit only; expressions are recorded, not evaluated or re-evaluated "
    "after assignments. "
    "Not a complete reachability, early-exit, loop, exception, short-circuit, "
    "helper-behavior, or runtime-value analysis. An empty list does not mean "
    "unconditional execution. Columns are zero-based UTF-8 byte offsets in "
    "the supplied target source."
)


def normalized_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return "".join(c for c in text if unicodedata.category(c) != "Cf").casefold().replace("\\", "/")


def identifier_leaks(text: str, target: dict[str, Any]) -> list[str]:
    """Check target references, retaining ordinary uses of common method verbs."""
    value = normalized_text(text)
    symbol = target["function_id"]
    leaf = normalized_text(symbol.rsplit(".", 1)[-1])
    generic = {"get", "set", "read", "write", "run", "copy", "update", "parse", "encode", "decode", "send", "close", "open", "call"}
    forbidden = {symbol, target["source_file"], PurePosixPath(target["source_file"]).name}
    if leaf not in generic:
        forbidden.add(leaf)
    else:
        forbidden.add(".".join(symbol.split(".")[-2:]))
    found = []
    for identifier in sorted(forbidden):
        pattern = r"(?<![\w])" + re.escape(normalized_text(identifier)) + r"(?![\w])"
        if re.search(pattern, value):
            found.append(identifier)
    if leaf in generic:
        name = re.escape(leaf)
        labels = r"(?:method|function|routine|helper)"
        # A clause-ending bare name can be a method reference ("in get?").
        # Requiring its end avoids treating "in GET requests" as a label.
        # Quotes also delimit individual fields in the anonymous writer JSON.
        terminator = r"(?=\s*(?:$|[.,;:!?\"'`\)\]\}]))"
        references = (
            rf"`{name}`|\b{name}\s*\(|\.\s*{name}\b",
            rf"\b(?:the|this|that)\s+{name}\s+{labels}\b",
            rf"\b{labels}\s+(?:named|called)\s+{name}\b",
            rf"\b{labels}\s+{name}\b{terminator}",
            rf"\b(?:in|inside|within)\s+(?:the\s+)?{name}\b{terminator}",
        )
        if any(re.search(pattern, value) for pattern in references):
            found.append(leaf + " (code reference)")
    return found


def operation_inventory(target: dict[str, Any]) -> list[dict[str, Any]]:
    source = target["source"]
    if hashlib.sha256(source.encode()).hexdigest() != target["source_sha256"]:
        raise ValueError("Source packet hash does not match its source")
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        raise ValueError("Expected exactly one target function")
    root = tree.body[0]
    offset = target["start_line"] - 1
    if offset + root.lineno != target["definition_line"] or offset + root.end_lineno != target["end_line"]:
        raise ValueError("Source packet line bounds disagree with its AST")
    conditions = execution_conditions_by_node(root, source, offset)
    facts: list[dict[str, Any]] = []

    class Collector(ast.NodeVisitor):
        def visit_FunctionDef(self, node):
            return  # A nested function body is not direct behavior of the target.

        visit_AsyncFunctionDef = visit_FunctionDef
        visit_ClassDef = visit_FunctionDef
        visit_Lambda = visit_FunctionDef

        def generic_visit(self, node):
            selected = node
            kind = None
            if isinstance(node, (ast.If, ast.While, ast.IfExp)):
                kind, selected = "condition", node.test
            elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub, ast.Invert)):
                kind = "arithmetic"
            else:
                for cls, name in (
                    (ast.Compare, "comparison"), (ast.Call, "call"),
                    (ast.Return, "return"), (ast.Raise, "raise"),
                    ((ast.Assign, ast.AnnAssign, ast.AugAssign), "assignment"),
                    (ast.BinOp, "arithmetic"),
                    (ast.Attribute, "attribute"), (ast.Subscript, "subscript"),
                ):
                    if isinstance(node, cls):
                        kind = name
                        break
            if kind:
                facts.append({
                    "operation": kind,
                    "start_line": offset + selected.lineno,
                    "end_line": offset + selected.end_lineno,
                    "expression": ast.get_source_segment(source, selected),
                    "execution_conditions": conditions[id(selected)],
                })
            super().generic_visit(node)

    collector = Collector()
    for statement in root.body:
        collector.visit(statement)
    return facts


def verify_evidence(plan: BehaviorPlan, target: dict[str, Any]) -> dict[str, Any]:
    inventory = operation_inventory(target)
    lines = target["source"].splitlines()
    checks = []
    issues = []
    for item in plan.evidence:
        errors = []
        within = target["definition_line"] <= item.start_line <= item.end_line <= target["end_line"]
        if not within:
            errors.append("Evidence lines fall outside the target function")
        expected = "\n".join(lines[item.start_line - target["start_line"]:item.end_line - target["start_line"] + 1]) if within else ""
        # Normalize common outer indentation only; preserve relative whitespace.
        quote_matches = within and textwrap.dedent(expected).rstrip("\n") == textwrap.dedent(item.quote).rstrip("\n")
        if not quote_matches:
            errors.append("Quote does not match the stated source lines")
        present = [fact for fact in inventory if item.start_line <= fact["start_line"] and fact["end_line"] <= item.end_line]
        kinds = {fact["operation"] for fact in present}
        missing = sorted(set(item.operations) - kinds)
        if missing:
            errors.append("Claimed AST operation types absent from span: " + ", ".join(missing))
        checks.append({
            "evidence_id": item.evidence_id, "span_matches": quote_matches,
            "operations_found": sorted(kinds), "ast_facts": present,
            "valid": not errors, "issues": errors,
        })
        issues.extend(item.evidence_id + ": " + error for error in errors)
    return {
        "source_evidence_valid": not issues, "checks": checks,
        "issues": issues, "claim_semantics_verified_by_ast": False,
        "quote_normalization": "common_outer_indentation_and_trailing_newlines_only",
        "execution_condition_scope": EXECUTION_CONDITION_SCOPE,
    }


def decision_fields(
    query: GroundedQuery, target: dict[str, Any], source_checks: dict[str, Any],
    review: EvidenceReview | None, *, require_existing_behavior: bool = True,
) -> dict[str, Any]:
    """Shared policy fields; each query category validates its own final model."""
    leaks = identifier_leaks(query.query, target)
    evidence_valid = source_checks["source_evidence_valid"]
    base = dict(
        query_type=query.query_type, source_evidence_valid=evidence_valid,
        identifier_leakage=leaks, is_hypothetical=query.is_hypothetical,
    )
    if leaks or not evidence_valid:
        return dict(status="REJECT_UNSUPPORTED", **base, reasons=leaks or source_checks["issues"])
    if review is None:
        return dict(status="REVIEW_AMBIGUOUS", **base, reasons=["Semantic review is missing"])
    base.update(target_relevance=review.target_relevance, ambiguity=review.ambiguity)
    ids = [item.evidence_id for item in review.evidence_assessments]
    if len(ids) != len(set(ids)) or set(ids) != set(query.evidence_ids):
        return dict(status="REVIEW_AMBIGUOUS", **base, reasons=["Reviewer must assess every cited evidence ID exactly once"])
    unsupported = [item.explanation for item in review.evidence_assessments if item.support == "unsupported"]
    if (
        not review.behavior_supported
        or (require_existing_behavior and not getattr(review, "describes_existing_behavior", False))
        or review.unsupported_assumptions or review.exposes_target_identifier
        or review.target_relevance == "unsupported" or unsupported
    ):
        return dict(status="REJECT_UNSUPPORTED", **base, reasons=unsupported + review.unsupported_assumptions + [review.explanation])
    if review.target_relevance != "direct" or review.ambiguity != "clear" or any(item.support != "supported" for item in review.evidence_assessments):
        return dict(status="REVIEW_AMBIGUOUS", **base, reasons=[review.explanation])
    return dict(
        status="ACCEPT_GROUNDED", **base, semantic_review_passed=True,
        reasons=["Source spans and operation types match; model review supports direct, unambiguous relevance", review.explanation],
    )


def decide(query, target, source_checks, review) -> FunctionalDecision:
    return FunctionalDecision(**decision_fields(query, target, source_checks, review))
