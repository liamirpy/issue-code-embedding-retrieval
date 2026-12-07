"""Conservative source facts for literal str.replace calls; never execute source."""

from __future__ import annotations

import ast
from collections import Counter


class Bindings(ast.NodeVisitor):
    """Collect bindings in one scope, including conditional writes and imports."""

    def __init__(self):
        self.names = Counter()
        self.wildcard = False

    def visit_Name(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.names[node.id] += 1

    def visit_Import(self, node):
        for alias in node.names:
            self.names[alias.asname or alias.name.split(".")[0]] += 1

    def visit_ImportFrom(self, node):
        for alias in node.names:
            if alias.name == "*":
                self.wildcard = True
            else:
                self.names[alias.asname or alias.name] += 1

    def visit_FunctionDef(self, node):
        self.names[node.name] += 1
        args = node.args
        annotations = [item.annotation for item in args.posonlyargs + args.args + args.kwonlyargs]
        annotations += [item.annotation for item in (args.vararg, args.kwarg) if item]
        for expression in node.decorator_list + args.defaults + args.kw_defaults + annotations + [node.returns]:
            if expression is not None:
                self.visit(expression)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        self.names[node.name] += 1
        for expression in node.bases + node.decorator_list + [item.value for item in node.keywords]:
            self.visit(expression)

    def visit_ExceptHandler(self, node):
        if node.name:
            self.names[node.name] += 1
        self.generic_visit(node)

    def visit_MatchAs(self, node):
        if node.name:
            self.names[node.name] += 1
        self.generic_visit(node)

    visit_MatchStar = visit_MatchAs

    def visit_MatchMapping(self, node):
        if node.rest:
            self.names[node.rest] += 1
        self.generic_visit(node)


def root_name(node):
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def possible_mutations(tree, names):
    """Exclude direct mutation, global writes, and escaped import aliases."""
    blocked = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            blocked.update(set(node.names) & names)
        elif isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(node.ctx, (ast.Store, ast.Del)):
            blocked.add(root_name(node))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"setattr", "delattr"} and node.args:
            blocked.add(root_name(node.args[0]))
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and isinstance(node.value, (ast.Name, ast.Attribute)):
            blocked.add(root_name(node.value))
    return blocked & names


def unshadowed_json_imports(tree):
    """Recognize unconditional stdlib imports under normal import semantics.

    This is a static binding check, not proof against runtime monkeypatching or
    import hooks. Unknown, conditional, rebound, or escaped bindings are omitted.
    """
    candidates = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "json":
                    candidates[alias.asname or "json"] = "json"
        elif isinstance(node, ast.ImportFrom) and node.module == "json" and not node.level:
            for alias in node.names:
                if alias.name == "dumps":
                    candidates[alias.asname or "dumps"] = "json.dumps"
    bindings = Bindings()
    for statement in tree.body:
        bindings.visit(statement)
    blocked = possible_mutations(tree, set(candidates))
    return {
        name: origin for name, origin in candidates.items()
        if not bindings.wildcard and bindings.names[name] == 1 and name not in blocked
    }


def literal_arguments(node):
    if (
        not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute)
        or node.func.attr != "replace" or len(node.args) != 2 or node.keywords
        or not all(isinstance(item, ast.Constant) and type(item.value) is str for item in node.args)
    ):
        return None
    old, new = (item.value for item in node.args)
    return (old, new) if old and old != new else None


def literal_replacement_inventory(target, source_context=None):
    # Reuse the existing source-hash, bounds, and single-function checks.
    from .functional_evidence import operation_inventory

    operation_inventory(target)
    root = ast.parse(target["source"]).body[0]
    context = source_context or {}
    aliases = {}
    for module in context.get("module_imports", []):
        if module["source_file"] == target["source_file"]:
            aliases.update(module.get("unshadowed_json_imports", {}))
    bindings = Bindings()
    for statement in root.body:
        bindings.visit(statement)
    args = root.args
    parameters = {item.arg for item in args.posonlyargs + args.args + args.kwonlyargs}
    parameters.update(item.arg for item in (args.vararg, args.kwarg) if item)
    blocked = parameters | set(bindings.names) | possible_mutations(root, set(aliases))
    aliases = {name: origin for name, origin in aliases.items() if name not in blocked and not bindings.wildcard}

    def receiver_basis(node, depth=0):
        if depth > 20:
            return None
        if isinstance(node, ast.Constant) and type(node.value) is str:
            return "string_literal"
        if not isinstance(node, ast.Call):
            return None
        if literal_arguments(node) is not None:
            base = receiver_basis(node.func.value, depth + 1)
            return "literal_replace_chain_from_" + base if base else None
        if len(node.args) != 1 or node.keywords or isinstance(node.args[0], ast.Starred):
            return None
        if isinstance(node.func, ast.Name) and aliases.get(node.func.id) == "json.dumps":
            return "stdlib_json_dumps"
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            if node.func.attr == "dumps" and aliases.get(node.func.value.id) == "json":
                return "stdlib_json_dumps"
        return None

    facts = []
    offset = target["start_line"] - 1

    class Calls(ast.NodeVisitor):
        def visit_FunctionDef(self, node):
            return

        visit_AsyncFunctionDef = visit_FunctionDef
        visit_ClassDef = visit_FunctionDef
        visit_Lambda = visit_FunctionDef

        def visit_Call(self, node):
            values = literal_arguments(node)
            basis = receiver_basis(node.func.value) if values is not None else None
            if basis:
                facts.append({
                    "start_line": offset + node.lineno, "end_line": offset + node.end_lineno,
                    "old": values[0], "new": values[1], "receiver_basis": basis,
                    "expression": ast.get_source_segment(target["source"], node),
                })
            self.generic_visit(node)

    collector = Calls()
    for statement in root.body:
        collector.visit(statement)
    return facts
