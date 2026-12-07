"""Lossless sharing of branch requirements and operation field names."""

from __future__ import annotations

import copy
import json
from typing import Any


CONDITION_ENCODING = "shared_execution_conditions_v1"
OPERATION_TABLE_ENCODING = "operation_table_v1"
OPERATION_COLUMNS = (
    "operation_id", "operation", "expression", "start_line", "end_line",
    "start_column", "end_column", "guard_requirements", "execution_condition_ids",
)


def compact_analysis_input(payload: dict[str, Any]) -> dict[str, Any]:
    """Preserve all fields while sharing exact enclosing-condition objects."""
    if not isinstance(payload, dict) or not isinstance(payload.get("target_ast_operations"), list):
        raise ValueError("Analysis input must contain a target AST operations list")
    if {"execution_condition_encoding", "execution_condition_pool", "operation_table_encoding"} & payload.keys():
        raise ValueError("Analysis input already contains reserved condition fields")
    packed = copy.deepcopy(payload)
    pool: dict[str, dict[str, Any]] = {}
    identifiers: dict[str, str] = {}
    for operation in packed["target_ast_operations"]:
        if not isinstance(operation, dict) or not isinstance(operation.get("execution_conditions"), list):
            raise ValueError("Each operation must contain an execution conditions list")
        if "execution_condition_ids" in operation:
            raise ValueError("Operation already contains reserved condition references")
        references = []
        for condition in operation.pop("execution_conditions"):
            if not isinstance(condition, dict):
                raise ValueError("Each execution condition must be an object")
            key = json.dumps(condition, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            if key not in identifiers:
                identifier = "C" + str(len(pool) + 1)
                identifiers[key] = identifier
                pool[identifier] = condition
            references.append(identifiers[key])
        operation["execution_condition_ids"] = references
    packed["execution_condition_encoding"] = CONDITION_ENCODING
    packed["execution_condition_pool"] = pool
    if expand_analysis_input(packed) != payload:
        raise ValueError("Shared conditions failed exact analysis-input reconstruction")
    return packed


def expand_analysis_input(payload: dict[str, Any]) -> dict[str, Any]:
    """Restore the original analyst payload, rejecting invalid or stale refs."""
    if isinstance(payload, dict) and "operation_table_encoding" in payload:
        payload = _expand_operation_table(payload)
    if not isinstance(payload, dict) or payload.get("execution_condition_encoding") != CONDITION_ENCODING:
        raise ValueError("Unsupported shared execution-condition encoding")
    restored = copy.deepcopy(payload)
    restored.pop("execution_condition_encoding")
    pool = restored.pop("execution_condition_pool", None)
    if not isinstance(pool, dict) or any(
        not isinstance(identifier, str) or not isinstance(condition, dict)
        for identifier, condition in pool.items()
    ):
        raise ValueError("Shared condition pool must map IDs to condition objects")
    if not isinstance(restored.get("target_ast_operations"), list):
        raise ValueError("Shared analysis input must contain an operations list")
    used = set()
    for operation in restored["target_ast_operations"]:
        if not isinstance(operation, dict) or not isinstance(operation.get("execution_condition_ids"), list):
            raise ValueError("Each shared operation must contain condition references")
        if "execution_conditions" in operation:
            raise ValueError("Shared operation also contains unencoded execution conditions")
        conditions = []
        for identifier in operation.pop("execution_condition_ids"):
            if not isinstance(identifier, str) or identifier not in pool:
                raise ValueError("Operation references an unknown execution condition")
            used.add(identifier)
            conditions.append(copy.deepcopy(pool[identifier]))
        operation["execution_conditions"] = conditions
    if used != set(pool):
        raise ValueError("Shared condition pool contains unused entries")
    return restored


def compact_operation_table(payload: dict[str, Any]) -> dict[str, Any]:
    """Share operation field names; preserve every value and optional field.

    This opt-in transport wraps the existing condition-pool encoding. The
    registry, source text, branch requirements, and evidence rules do not change.
    """
    expand_analysis_input(payload)  # Validate the existing condition references.
    if "operation_table_encoding" in payload:
        raise ValueError("Analysis input already contains an operation table")
    packed = copy.deepcopy(payload)
    rows, extras, seen = [], {}, set()
    for operation in packed["target_ast_operations"]:
        if not isinstance(operation, dict) or any(key not in operation for key in OPERATION_COLUMNS):
            raise ValueError("Operation table requires complete ID-based operation records")
        identifier = operation["operation_id"]
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            raise ValueError("Operation table requires unique nonempty operation IDs")
        seen.add(identifier)
        rows.append([operation[key] for key in OPERATION_COLUMNS])
        extra = {key: value for key, value in operation.items() if key not in OPERATION_COLUMNS}
        if extra:
            extras[identifier] = extra
    packed["target_ast_operations"] = {
        "columns": list(OPERATION_COLUMNS), "rows": rows, "extra_fields": extras,
    }
    packed["operation_table_encoding"] = OPERATION_TABLE_ENCODING
    if _expand_operation_table(packed) != payload:
        raise ValueError("Operation table failed exact input reconstruction")
    return packed


def _expand_operation_table(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("operation_table_encoding") != OPERATION_TABLE_ENCODING:
        raise ValueError("Unsupported operation table encoding")
    restored = copy.deepcopy(payload)
    restored.pop("operation_table_encoding")
    table = restored.get("target_ast_operations")
    if (
        not isinstance(table, dict) or set(table) != {"columns", "rows", "extra_fields"}
        or table["columns"] != list(OPERATION_COLUMNS)
        or not isinstance(table["rows"], list) or not isinstance(table["extra_fields"], dict)
    ):
        raise ValueError("Malformed operation table or column layout")
    operations, seen = [], set()
    for row in table["rows"]:
        if not isinstance(row, list) or len(row) != len(OPERATION_COLUMNS):
            raise ValueError("Operation row does not match the column layout")
        operation = dict(zip(OPERATION_COLUMNS, row))
        identifier = operation["operation_id"]
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            raise ValueError("Operation table requires unique nonempty operation IDs")
        seen.add(identifier)
        extra = table["extra_fields"].get(identifier, {})
        if not isinstance(extra, dict) or set(extra) & set(OPERATION_COLUMNS):
            raise ValueError("Operation extra fields must not override table columns")
        operation.update(extra)
        operations.append(operation)
    if set(table["extra_fields"]) - seen:
        raise ValueError("Operation table contains extras for an unknown operation")
    restored["target_ast_operations"] = operations
    return restored
