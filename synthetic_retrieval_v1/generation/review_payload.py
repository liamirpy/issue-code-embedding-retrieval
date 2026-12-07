"""Lossless sharing of repeated AST facts in troubleshooting reviewer input."""

from __future__ import annotations

import copy
import json
from typing import Any


FACT_ENCODING = "shared_ast_facts_v1"


def compact_source_checks(source_checks: dict[str, Any]) -> dict[str, Any]:
    """Keep each exact fact once and preserve every evidence-to-fact reference."""
    if not isinstance(source_checks, dict) or not isinstance(source_checks.get("checks"), list):
        raise ValueError("Source evidence checks must contain a checks list")
    if {"ast_fact_encoding", "ast_fact_pool"} & source_checks.keys():
        raise ValueError("Source evidence checks already contain reserved shared-fact fields")
    packed = copy.deepcopy(source_checks)
    pool: dict[str, dict[str, Any]] = {}
    fact_ids: dict[str, str] = {}
    for check in packed["checks"]:
        if not isinstance(check, dict) or not isinstance(check.get("ast_facts"), list):
            raise ValueError("Each source check must contain an AST facts list")
        if "ast_fact_ids" in check:
            raise ValueError("Source check already contains reserved fact references")
        references = []
        for fact in check.pop("ast_facts"):
            if not isinstance(fact, dict):
                raise ValueError("Each AST fact must be an object")
            key = json.dumps(fact, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            if key not in fact_ids:
                fact_id = "A" + str(len(pool) + 1)
                fact_ids[key] = fact_id
                pool[fact_id] = fact
            references.append(fact_ids[key])
        check["ast_fact_ids"] = references
    packed["ast_fact_encoding"] = FACT_ENCODING
    packed["ast_fact_pool"] = pool
    if expand_source_checks(packed) != source_checks:
        raise ValueError("Shared facts failed exact evidence reconstruction")
    return packed


def expand_source_checks(packed_checks: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct the original checks; reject missing or unused fact entries."""
    if not isinstance(packed_checks, dict) or packed_checks.get("ast_fact_encoding") != FACT_ENCODING:
        raise ValueError("Unsupported shared AST fact encoding")
    restored = copy.deepcopy(packed_checks)
    restored.pop("ast_fact_encoding")
    pool = restored.pop("ast_fact_pool", None)
    if not isinstance(pool, dict) or any(
        not isinstance(key, str) or not isinstance(fact, dict)
        for key, fact in pool.items()
    ):
        raise ValueError("Shared AST fact pool must map IDs to fact objects")
    if not isinstance(restored.get("checks"), list):
        raise ValueError("Shared source checks must contain a checks list")
    used = set()
    for check in restored["checks"]:
        if not isinstance(check, dict) or not isinstance(check.get("ast_fact_ids"), list):
            raise ValueError("Each shared source check must contain fact references")
        if "ast_facts" in check:
            raise ValueError("Shared source check also contains unencoded facts")
        facts = []
        for fact_id in check.pop("ast_fact_ids"):
            if not isinstance(fact_id, str) or fact_id not in pool:
                raise ValueError("Source check references an unknown AST fact")
            used.add(fact_id)
            facts.append(copy.deepcopy(pool[fact_id]))
        check["ast_facts"] = facts
    if used != set(pool):
        raise ValueError("Shared AST fact pool contains unused entries")
    return restored
