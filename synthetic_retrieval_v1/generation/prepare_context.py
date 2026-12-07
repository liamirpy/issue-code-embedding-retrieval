"""Prepare one review-only source packet; never call a model or run repo code.

Reads library Python files directly from the configured archive into memory.
Outputs JSON to stdout only. No extraction, dataset writes, task-report reads,
dependency installation, repository imports, or reproduction execution occurs.

The first implementation resolves a conservative subset of static references.
Its output needs manual review and a context/token-budget decision before use
in a separately implemented and authorized generation step.
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
import copy
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile
import textwrap
import tokenize
from typing import Any

import numpy as np
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from synthetic_retrieval_v1.verification.string_replacements import unshadowed_json_imports


FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


@dataclass
class SourceUnit:
    path: str
    module: str
    source: str
    tree: ast.Module
    imports: dict[str, str | None]
    import_source: list[str]


@dataclass
class Definition:
    symbol: str
    unit: SourceUnit
    node: FunctionNode
    owner_class: str | None
    enclosing_function: str | None

    def packet(self) -> dict[str, Any]:
        start = min([self.node.lineno] + [item.lineno for item in self.node.decorator_list])
        lines = self.unit.source.splitlines(keepends=True)
        source = textwrap.dedent("".join(lines[start - 1 : self.node.end_lineno]))
        return {
            "function_id": self.symbol,
            "source_file": self.unit.path,
            "start_line": start,
            "definition_line": self.node.lineno,
            "end_line": self.node.end_lineno,
            "definition_kind": type(self.node).__name__,
            "source": source,
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        }


class DirectReferences(ast.NodeVisitor):
    """Collect one function/module scope without visiting child definitions."""

    def __init__(self) -> None:
        self.calls: list[ast.Call] = []
        self.imports: list[ast.Import | ast.ImportFrom] = []
        self.assigned: set[str] = set()

    def visit_Call(self, node: ast.Call) -> None:
        self.calls.append(node)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.assigned.add(node.id)

    def visit_Import(self, node: ast.Import) -> None:
        self.imports.append(node)

    visit_ImportFrom = visit_Import

    def visit_FunctionDef(self, node: FunctionNode) -> None:
        return

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef
    visit_Lambda = visit_FunctionDef


def references(statements: list[ast.stmt]) -> DirectReferences:
    result = DirectReferences()
    for statement in statements:
        result.visit(statement)
    return result


def import_aliases(
    nodes: list[ast.Import | ast.ImportFrom], module: str, is_package: bool
) -> dict[str, str | None]:
    aliases: dict[str, set[str]] = defaultdict(set)
    package = module if is_package else module.rpartition(".")[0]
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                aliases[alias.asname or alias.name.split(".")[0]].add(
                    alias.name if alias.asname else alias.name.split(".")[0]
                )
        else:
            if node.level:
                parts = package.split(".") if package else []
                if node.level > len(parts):
                    continue
                prefix = ".".join(parts[: len(parts) - node.level + 1])
                origin = ".".join(part for part in (prefix, node.module) if part)
            else:
                origin = node.module or ""
            for alias in node.names:
                if alias.name != "*":
                    aliases[alias.asname or alias.name].add(
                        ".".join(part for part in (origin, alias.name) if part)
                    )
    return {key: next(iter(values)) if len(values) == 1 else None for key, values in aliases.items()}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def project_path(root: Path, value: str) -> Path:
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Configured path leaves the project: {value}")
    if not path.is_file():
        raise ValueError(f"Missing input file: {value}")
    return path


def canonical_function(node: FunctionNode) -> str:
    value = copy.deepcopy(node)
    # Graph text can omit outer decorators; the packet retains source decorators.
    value.decorator_list = []
    return ast.dump(value, include_attributes=False)


def is_type_only_overload(node: FunctionNode, unit: SourceUnit) -> bool:
    """Recognize imported typing overload decorators with pass/ellipsis bodies."""
    body = node.body[1:] if ast.get_docstring(node) is not None else node.body
    if not body or not all(
        isinstance(statement, ast.Pass)
        or (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Constant)
            and statement.value.value is Ellipsis
        )
        for statement in body
    ):
        return False
    for decorator in node.decorator_list:
        origin = None
        if isinstance(decorator, ast.Name):
            origin = unit.imports.get(decorator.id)
        elif isinstance(decorator, ast.Attribute) and isinstance(decorator.value, ast.Name):
            module = unit.imports.get(decorator.value.id)
            if module:
                origin = module + "." + decorator.attr
        if origin in {"typing.overload", "typing_extensions.overload"}:
            return True
    return False


def read_library(
    snapshot: Path, package: str
) -> tuple[list[SourceUnit], dict[str, list[Definition]], dict[str, tuple[SourceUnit, ast.ClassDef]], list[str]]:
    units: list[SourceUnit] = []
    definitions: dict[str, list[Definition]] = defaultdict(list)
    classes: dict[str, tuple[SourceUnit, ast.ClassDef]] = {}
    ambiguous_classes: set[str] = set()
    warnings: list[str] = []
    seen_paths: set[str] = set()
    with tarfile.open(snapshot, mode="r|gz") as archive:
        for member in archive:
            path = member.name.removeprefix("./")
            parts = PurePosixPath(path)
            if (
                not member.isfile()
                or not path.endswith(".py")
                or parts.is_absolute()
                or ".." in parts.parts
                or not (path.startswith(package + "/") or path.startswith("src/" + package + "/"))
            ):
                continue
            if path in seen_paths:
                raise ValueError(f"Duplicate source path in archive: {path}")
            seen_paths.add(path)
            handle = archive.extractfile(member)
            if handle is None:
                raise ValueError(f"Cannot read archive member: {path}")
            with handle:
                data = handle.read()
            encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
            source = data.decode(encoding)
            try:
                tree = ast.parse(source, filename=path)
            except SyntaxError as error:
                warnings.append(f"Source not indexed: {path}:{error.lineno}: {error.msg}")
                continue
            module = path.removeprefix("src/")[:-3].replace("/", ".").removesuffix(".__init__")
            module_refs = references(tree.body)
            unit = SourceUnit(
                path, module, source, tree,
                import_aliases(module_refs.imports, module, path.endswith("/__init__.py")),
                [ast.get_source_segment(source, node) or ast.unparse(node) for node in module_refs.imports],
            )
            units.append(unit)

            class Index(ast.NodeVisitor):
                def __init__(self) -> None:
                    self.scope: list[str] = []
                    self.owners: list[str] = []
                    self.parents: list[str] = []

                def visit_ClassDef(self, node: ast.ClassDef) -> None:
                    self.scope.append(node.name)
                    symbol = ".".join([unit.module] + self.scope)
                    if symbol in classes or symbol in ambiguous_classes:
                        warnings.append(f"Repeated class identity; class context omitted: {symbol}")
                        classes.pop(symbol, None)
                        ambiguous_classes.add(symbol)
                    else:
                        classes[symbol] = (unit, node)
                    self.owners.append(symbol)
                    self.generic_visit(node)
                    self.owners.pop()
                    self.scope.pop()

                def visit_FunctionDef(self, node: FunctionNode) -> None:
                    if is_type_only_overload(node, unit):
                        return
                    self.scope.append(node.name)
                    symbol = ".".join([unit.module] + self.scope)
                    definitions[symbol].append(Definition(
                        symbol, unit, node,
                        self.owners[-1] if self.owners else None,
                        self.parents[-1] if self.parents else None,
                    ))
                    self.parents.append(symbol)
                    self.generic_visit(node)
                    self.parents.pop()
                    self.scope.pop()

                visit_AsyncFunctionDef = visit_FunctionDef

            Index().visit(tree)
    return units, definitions, classes, warnings


def resolve_call(
    call: ast.expr,
    owner: Definition,
    definitions: dict[str, list[Definition]],
    scope: DirectReferences,
) -> str | None:
    """Return a static candidate, not proof of the callable's runtime identity."""
    args = owner.node.args
    arguments = {arg.arg for arg in args.posonlyargs + args.args + args.kwonlyargs}
    arguments.update(arg.arg for arg in (args.vararg, args.kwarg) if arg is not None)
    local_imports = import_aliases(
        scope.imports, owner.unit.module, owner.unit.path.endswith("/__init__.py")
    )
    aliases = {**owner.unit.imports, **local_imports}
    candidates: list[str] = []
    if isinstance(call, ast.Name):
        if call.id in arguments or call.id in scope.assigned:
            return None
        candidates.append(owner.symbol + "." + call.id)
        parent = owner.enclosing_function
        while parent and len(definitions.get(parent, [])) == 1:
            candidates.append(parent + "." + call.id)
            parent = definitions[parent][0].enclosing_function
        if call.id in aliases:
            if aliases[call.id] is not None:
                candidates.append(aliases[call.id])
        else:
            candidates.append(owner.unit.module + "." + call.id)
    elif isinstance(call, ast.Attribute) and isinstance(call.value, ast.Name):
        base = call.value.id
        if base in ("self", "cls") and owner.owner_class:
            candidates.append(owner.owner_class + "." + call.attr)
        elif base not in arguments and base not in scope.assigned:
            origin = aliases.get(base) if base in aliases else owner.unit.module + "." + base
            if origin:
                candidates.append(origin + "." + call.attr)
    return next((name for name in candidates if len(definitions.get(name, [])) == 1), None)


def prepare(config_path: Path, function_id: str, caller: str | None, callee: str | None) -> dict[str, Any]:
    config_path = config_path.resolve()
    config = yaml.safe_load(config_path.read_text())
    if not isinstance(config, dict) or config.get("schema_version") != 1:
        raise ValueError("Expected a version-1 pilot configuration")
    root = (config_path.parent / config["project_root_from_config_directory"]).resolve()
    matches = [
        (repo, function)
        for repo in config["repositories"]
        for function in repo["functions"]
        if function["id"] == function_id
    ]
    if len(matches) != 1:
        raise ValueError("Function must occur exactly once in the configured pilot")
    repo, selected = matches[0]
    if repo["repo"] not in config["training_source_repositories"] or repo["repo"] in config["excluded_from_generation_and_training"]:
        raise ValueError("Repository is excluded from context preparation for training")
    policy = config["context"]
    if policy.get("allow_real_issue_text_or_hints") or policy.get("allow_reference_patch_or_test_patch"):
        raise ValueError("This preparer does not permit real reports, hints, or reference/test patches")
    if config["real_issue_split"]["status"] != "fixed_assignment":
        raise ValueError("Record the fixed real-issue assignment before preparing generation inputs")
    split_path = project_path(root, config["real_issue_split"]["manifest_path"])
    snapshot = project_path(root, repo["snapshot_path"])
    graph_path = project_path(root, repo["graph_path"])
    embeddings_path = project_path(root, repo["embeddings_path"])
    package = repo["repo"].rsplit("/", 1)[-1]
    stem = package + "_" + repo["base_commit"]
    if snapshot.name != repo["snapshot_task_id"] + ".tgz" or graph_path.stem != stem or embeddings_path.stem != stem:
        raise ValueError("Snapshot, graph, or embedding path disagrees with the selected task/version")
    graph = json.loads(graph_path.read_text())
    if graph.get("graph", {}).get("repo_name") != stem:
        raise ValueError("Graph metadata disagrees with the configured task commit")
    graph_nodes = {node["id"]: node for node in graph["nodes"]}
    if function_id not in graph_nodes:
        raise ValueError("Target has no graph node")
    graph_body = ast.parse(graph_nodes[function_id]["text"]).body
    if len(graph_body) != 1 or not isinstance(graph_body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        raise ValueError("Target graph node does not contain one function definition")
    with np.load(embeddings_path, allow_pickle=False) as vectors:
        embedding_keys = set(vectors.files)
        if function_id not in embedding_keys:
            raise ValueError("Target has no fixed embedding")
        vector = vectors[function_id]
        if vector.shape != (256,) or vector.dtype != np.dtype("float32") or not np.isfinite(vector).all() or float(np.linalg.norm(vector)) == 0:
            raise ValueError("Expected a finite, nonzero float32 target vector with shape (256,)")
    units, definitions, classes, warnings = read_library(snapshot, package)
    source_matches = [
        definition for definition in definitions.get(function_id, [])
        if definition.unit.path == selected["source_file"]
        and definition.node.lineno == selected["start_line"]
        and definition.node.end_lineno == selected["end_line"]
        and canonical_function(definition.node) == canonical_function(graph_body[0])
    ]
    if len(source_matches) != 1:
        raise ValueError("Target source, configured location, and graph code do not identify one matching function")
    target = source_matches[0]
    neighbors = {
        edge["target"] if edge["source"] == function_id else edge["source"]
        for edge in graph.get("edges", [])
        if function_id in (edge["source"], edge["target"])
        and edge["source"] != edge["target"]
    }
    incoming: set[str] = set()
    outgoing: set[str] = set()
    unresolved: set[str] = set()
    for values in definitions.values():
        for definition in values:
            scope = references(definition.node.body)
            for call in scope.calls:
                resolved = resolve_call(call.func, definition, definitions, scope)
                if resolved == function_id and definition.symbol != function_id and len(definitions[definition.symbol]) == 1:
                    incoming.add(definition.symbol)
                if definition is target:
                    if resolved and resolved != function_id:
                        outgoing.add(resolved)
                    elif not resolved:
                        unresolved.add(ast.unparse(call.func))

    def choose(candidates: set[str], explicit: str | None, limit: int) -> list[Definition]:
        if limit < 0:
            raise ValueError("Context limits cannot be negative")
        if not policy["allow_unembedded_functions_as_context"]:
            candidates = candidates & embedding_keys
        if explicit is not None:
            if limit < 1 or explicit not in candidates:
                raise ValueError(f"Explicit context must be an unambiguous source-resolved candidate: {explicit}")
            names = [explicit]
        else:
            names = sorted(candidates, key=lambda name: (
                name not in neighbors,
                definitions[name][0].unit.path != target.unit.path,
                name,
            ))[:limit]
        return [definitions[name][0] for name in names]

    callers = choose(incoming, caller, int(policy["initial_max_callers"]))
    callees = choose(outgoing, callee, int(policy["initial_max_callees"]))
    class_context = None
    initializer = None
    if target.owner_class in classes:
        unit, node = classes[target.owner_class]
        initializers = definitions.get(target.owner_class + ".__init__", [])
        if len(initializers) == 1 and initializers[0] is not target:
            initializer = initializers[0]
        class_context = {
            "class_id": target.owner_class,
            "source_file": unit.path,
            "start_line": node.lineno,
            "bases": [ast.unparse(base) for base in node.bases],
            "docstring": ast.get_docstring(node),
            "initializer": initializer.packet() if initializer else None,
        }
    included = [target] + callers + callees + ([initializer] if initializer else [])
    included_units = {definition.unit.path: definition.unit for definition in included}

    def context_packet(definition: Definition) -> dict[str, Any]:
        return {
            **definition.packet(),
            "has_supplied_embedding": definition.symbol in embedding_keys,
            "selection_basis": "static_source_reference; graph membership used only for ordering",
        }

    return {
        "schema_version": 1,
        "status": "prepared_for_manual_review_only",
        "ready_for_generation": False,
        "pilot_id": config["pilot_id"],
        "model_input": {
            "repository": repo["repo"],
            "snapshot_task_id": repo["snapshot_task_id"],
            "task_base_commit": repo["base_commit"],
            "target": target.packet(),
            "callers": [context_packet(item) for item in callers],
            "callees": [context_packet(item) for item in callees],
            "class_context": class_context,
            "module_imports": [
                {
                    "source_file": unit.path, "statements": unit.import_source,
                    "module_source_sha256": hashlib.sha256(unit.source.encode()).hexdigest(),
                    "unshadowed_json_imports": unshadowed_json_imports(unit.tree),
                }
                for unit in sorted(included_units.values(), key=lambda unit: unit.path)
            ],
            "existing_tests": [],
        },
        "provenance": {
            "config_path": str(config_path.relative_to(root)),
            "config_sha256": sha256_file(config_path),
            "split_manifest_path": str(split_path.relative_to(root)),
            "split_manifest_sha256": sha256_file(split_path),
            "snapshot_path": repo["snapshot_path"],
            "snapshot_sha256": sha256_file(snapshot),
            "graph_path": repo["graph_path"],
            "graph_sha256": sha256_file(graph_path),
            "embeddings_path": repo["embeddings_path"],
            "embeddings_sha256": sha256_file(embeddings_path),
            "embedding_key": function_id,
            "embedding_shape": [256],
            "embedding_dtype": "float32",
            "library_files_parsed": len(units),
            "source_matches_graph_function_AST": True,
            "outer_decorators_omitted_from_AST_comparison": True,
            "type_only_typing_overload_stubs_excluded_from_index": True,
            "context_source_policy": "all code read from the selected snapshot archive",
        },
        "context_review": {
            "caller_candidates": sorted(incoming),
            "callee_candidates": sorted(outgoing),
            "graph_neighbor_ids": sorted(neighbors),
            "unresolved_or_external_call_expressions": sorted(unresolved),
            "selection_order": "graph neighbor first, same file next, then lexicographic symbol ID",
            "input_token_budget": policy["input_token_budget"],
            "warnings": warnings,
            "limitations": [
                "Static references are candidates, not proof of runtime callable identity.",
                "Only recognized typing-overload pass/ellipsis stubs are excluded; other repeated definitions remain ambiguous.",
                "Inheritance, dynamic dispatch, callback registries, and object-attribute types are not resolved.",
                "Only initial context limits are applied; automatic expansion is not implemented.",
                "Existing tests and module-level data bindings are not automatically selected.",
                "The packet is not tokenized or truncated; review size and agree a budget before generation.",
                "No issue text, hints, reference patch, or official test patch is read by this script.",
            ],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "pilot.yaml",
    )
    parser.add_argument("--function", required=True, help="Exact function ID from pilot.yaml")
    parser.add_argument("--caller", help="Optional source-resolved caller override")
    parser.add_argument("--callee", help="Optional source-resolved helper override")
    args = parser.parse_args()
    try:
        packet = prepare(args.config, args.function, args.caller, args.callee)
    except (ValueError, KeyError, OSError, SyntaxError, tarfile.TarError, yaml.YAMLError) as error:
        print(f"Cannot prepare context: {error}", file=sys.stderr)
        return 1
    print(json.dumps(packet, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
