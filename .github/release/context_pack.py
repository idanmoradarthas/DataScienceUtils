"""Build the release-notes context pack: the facts about a release range, extracted by code instead of by a model.

Why these sources, in this order (decided while writing the 1.10.0 release notes by hand):

1. The net public API change between the two refs is the most reliable source. It is computed from the syntax tree of
   the package at both refs, so it sees through refactors: a function that moved to another module is one "moved"
   entry, not a removal plus an addition, and a parameter that was inserted or renamed shows up as such.
2. Whether an old import path still resolves is checked against the head tree. This is what turns a "refactor" into a
   breaking change for notebooks and scripts.
3. Existing public functions whose code changed are listed with a trimmed source diff, because bug fixes and behavior
   changes hide there and are rarely named correctly in commit messages.
4. Support matrix and dependency changes come from ``pyproject.toml`` (Python versions, minimum dependency versions,
   optional extras, build backend); CI changes from the workflow files; new top-level paths from ``git diff``.
5. Pull requests come last, oldest first, pre-classified (user facing / maintainer / noise) from the files they touch.
   Commit bodies carry intent and wording, but they describe intermediate states: they are cleaned, capped, and
   checked against the head tree, and a claim such as "added X to module A" is flagged when X lives in module B.

6. A short list of MUST-MENTION FACTS is computed from the same sources and put first: the facts a reader of the notes
   cannot do without (Python support, raised minimums, every new module of a moved import path, every new public
   symbol, install extras, new skills, keyword advice for an inserted parameter, every new parameter of an existing
   function, blocking and advisory CI jobs, the tools behind them, what the test matrix gained, bug-fix pull requests
   that name a public function). It tells a small model what to include and gives ``notes_checks.py`` something exact
   to check the notes against.

Everything here is standard library only and read-only. The pack is a prompt-ready text (``context_pack.md``) and a
machine-readable ``facts.json`` that later steps use to verify the model's answer (every name it mentions must exist).
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import copy
from dataclasses import asdict, dataclass, field
import difflib
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib

CHARS_PER_TOKEN = 3.5
DEFAULT_BUDGET_TOKENS = 16000
USER_CATEGORIES = {"library", "skills"}
LOCK_FILES = {"uv.lock", "poetry.lock", "Pipfile.lock", "package-lock.json", "pnpm-lock.yaml", "yarn.lock"}
PACKAGING_NAMES = {"pyproject.toml", "setup.py", "setup.cfg", "MANIFEST.in", "meta.yaml", ".dockerignore"}
PR_SUFFIX = re.compile(r"\s*\(#(\d+)\)")
TAG = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")
DEPENDENCY_BUMP = re.compile(r"^(?:\w+(?:\([^)]*\))?:\s*)?bump\s+\S+\s+from\s+\S+\s+to\s+\S+", re.IGNORECASE)
VERSION_TITLE = re.compile(r"\b(version|rc\d+|bump(?:ed)?)\b", re.IGNORECASE)
TRAILER = re.compile(r"^\s*(co-authored-by|signed-off-by|claude-session|reviewed-by)\b|generated with", re.IGNORECASE)
VERSION_LINE = re.compile(
    r"\b\d+\.\d+\.\d+(?:rc|a|b)\d+\b|\b(?:update[ds]?|bump(?:ed|s)?)\b[^.\n]*\bversion\b", re.IGNORECASE
)
RULE_LINE = re.compile(r"^\s*-{5,}\s*$")
ELLIPSIS = "..."
HOUSEKEEPING_BLOCK = re.compile(
    r"^\*\s*(update|upgrade|bump)\w*\b.*\b(dependenc\w*|versioning|version)\b", re.IGNORECASE
)
MODULE_WORD = re.compile(r"`?([A-Za-z_][A-Za-z0-9_]*)`?\s+(?:module|package)\b")
NOT_A_MODULE = {"the", "a", "an", "this", "that", "new", "python", "each", "every", "same", "main", "test", "tests"}
WORKFLOW_JOB = re.compile(r"^ {2}([A-Za-z0-9_-]+):\s*$")
WORKFLOW_JOB_NAME = re.compile(r"^ {4}name:\s*(.+?)\s*$")
WORKFLOW_NAME = re.compile(r"^name:\s*(.+?)\s*$")
MATRIX_LINE = re.compile(r"^\s*(os|python-version):\s*(\[.*\])\s*$")


def git(repo: Path, *args: str, check: bool = True) -> str:
    """Run a read-only git command and return its standard output."""
    result = subprocess.run(
        ["git", "-C", str(repo), "-c", "core.quotepath=off", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if check and result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def git_show(repo: Path, ref: str, path: str) -> str | None:
    """Return the content of ``path`` at ``ref``, or None when it does not exist there."""
    result = subprocess.run(
        ["git", "-C", str(repo), "show", f"{ref}:{path}"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return result.stdout if result.returncode == 0 else None


def latest_release_tag(repo: Path, exclude: str | None = None) -> str | None:
    """Return the newest ``X.Y.Z`` or ``vX.Y.Z`` tag (numeric order), skipping ``exclude`` when given."""
    best: tuple[tuple[int, int, int], str] | None = None
    for tag in git(repo, "tag", "--list").split():
        match = TAG.match(tag)
        if not match or (exclude and tag.lstrip("v") == exclude.lstrip("v")):
            continue
        key = tuple(int(part) for part in match.groups())
        if best is None or key > best[0]:
            best = (key, tag)
    return best[1] if best else None


# ----------------------------------------------------------------------------------------------------------------
# Public API extraction
# ----------------------------------------------------------------------------------------------------------------


KIND_NAMES = {
    "posonly": "positional-only",
    "pos": "positional-or-keyword",
    "var": "*args",
    "kwonly": "keyword-only",
    "varkw": "**kwargs",
}


@dataclass
class Param:
    """One parameter of a public callable."""

    name: str
    kind: str  # posonly | pos | var | kwonly | varkw
    annotation: str | None
    default: str | None  # source text of the default value, None when the parameter is required

    def text(self) -> str:
        """Render the parameter like a signature fragment."""
        prefix = {"var": "*", "varkw": "**"}.get(self.kind, "")
        rendered = prefix + self.name + (f": {self.annotation}" if self.annotation else "")
        return rendered + (f" = {self.default}" if self.default is not None else "")


@dataclass
class Symbol:
    """A public function or class of the package."""

    qualname: str
    module: str
    name: str
    kind: str  # function | class
    params: list[Param]
    doc: str
    deprecated: bool
    methods: list[str]
    body_hash: str
    code: str  # docstring-free, normalized source (used for code diffs)
    doc_full: str

    def signature(self) -> str:
        """Render ``(a, b=1, *, c)``."""
        params = list(self.params)
        parts: list[str] = []
        for index, param in enumerate(params):
            if param.kind == "kwonly" and not any(p.kind == "var" for p in params[:index]):
                if not any(p.text() == "*" for p in parts_as_params(parts)):
                    parts.append("*")
            parts.append(param.text())
        return "(" + ", ".join(parts) + ")"


def parts_as_params(parts: list[str]) -> list[Param]:
    """Wrap rendered fragments so ``signature`` can look for an existing bare ``*``."""
    return [Param(part, "pos", None, None) for part in parts]


@dataclass
class ModuleInfo:
    """Names a module defines or imports at its top level (what ``from module import name`` can find)."""

    names: set[str] = field(default_factory=set)
    star_imports: list[str] = field(default_factory=list)
    has_getattr: bool = False
    is_package: bool = False


@dataclass
class Api:
    """The public API of a package at one ref."""

    symbols: dict[str, Symbol] = field(default_factory=dict)
    modules: dict[str, ModuleInfo] = field(default_factory=dict)
    private: dict[str, str] = field(default_factory=dict)  # private helper name -> body hash


def _unparse(node: ast.AST | None) -> str | None:
    return ast.unparse(node) if node is not None else None


def extract_params(args: ast.arguments, *, skip_first: bool = False) -> list[Param]:
    """Convert an ``ast.arguments`` node into a flat list of parameters."""
    positional = args.posonlyargs + args.args
    defaults: list[ast.expr | None] = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
    params: list[Param] = []
    for index, (arg, default) in enumerate(zip(positional, defaults, strict=True)):
        kind = "posonly" if index < len(args.posonlyargs) else "pos"
        params.append(Param(arg.arg, kind, _unparse(arg.annotation), _unparse(default)))
    if args.vararg:
        params.append(Param(args.vararg.arg, "var", _unparse(args.vararg.annotation), None))
    for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        params.append(Param(arg.arg, "kwonly", _unparse(arg.annotation), _unparse(default)))
    if args.kwarg:
        params.append(Param(args.kwarg.arg, "varkw", _unparse(args.kwarg.annotation), None))
    if skip_first and params and params[0].name in {"self", "cls"}:
        params = params[1:]
    return params


def _split_docstring(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> tuple[str, list[ast.stmt]]:
    body = list(node.body)
    doc = ast.get_docstring(node) or ""
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
        if isinstance(body[0].value.value, str):
            body = body[1:]
    return doc, body


def _is_deprecated(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            function = child.func
            called = function.attr if isinstance(function, ast.Attribute) else getattr(function, "id", "")
            if called == "warn" and any(
                "DeprecationWarning" in ast.unparse(argument) or "FutureWarning" in ast.unparse(argument)
                for argument in [*child.args, *[keyword.value for keyword in child.keywords]]
            ):
                return True
        if isinstance(child, (ast.FunctionDef, ast.ClassDef)):
            for decorator in child.decorator_list:
                if "deprecated" in ast.unparse(decorator).lower():
                    return True
    return False


def _code_text(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef, body: list[ast.stmt]) -> str:
    """Return the normalized source of ``node`` without its docstring."""
    clone = copy.copy(node)
    clone.body = body or [ast.Pass()]
    return ast.unparse(clone)


def _first_paragraph(doc: str) -> str:
    return " ".join(doc.strip().split("\n\n")[0].split())


def _module_names(tree: ast.Module, module: str, *, is_package: bool) -> ModuleInfo:
    info = ModuleInfo(is_package=is_package)
    stack: list[ast.stmt] = list(tree.body)
    base = module if is_package else module.rpartition(".")[0]
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            info.names.add(node.name)
            info.has_getattr = info.has_getattr or node.name == "__getattr__"
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            info.names.update(target.id for target in targets if isinstance(target, ast.Name))
        elif isinstance(node, ast.Import):
            info.names.update((alias.asname or alias.name.split(".")[0]) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    anchor = base.split(".")
                    if node.level:
                        anchor = anchor[: len(anchor) - (node.level - 1)] if node.level > 1 else anchor
                        source = ".".join([*anchor, *([node.module] if node.module else [])])
                    else:
                        source = node.module or ""
                    info.star_imports.append(source)
                else:
                    info.names.add(alias.asname or alias.name)
        elif isinstance(node, (ast.If, ast.Try, ast.With)):
            for field_name in ("body", "orelse", "finalbody"):
                stack.extend(getattr(node, field_name, []))
            for handler in getattr(node, "handlers", []):
                stack.extend(handler.body)
    return info


def collect_api(repo: Path, ref: str, package: str) -> Api:
    """Parse every module of ``package`` at ``ref`` and return its public API and module namespaces."""
    api = Api()
    for path in git(repo, "ls-tree", "-r", "--name-only", ref, "--", package).splitlines():
        if not path.endswith(".py"):
            continue
        text = git_show(repo, ref, path)
        if text is None:
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        parts = path[:-3].split("/")
        is_package = parts[-1] == "__init__"
        module = ".".join(parts[:-1] if is_package else parts)
        api.modules[module] = _module_names(tree, module, is_package=is_package)
        private_module = any(part.startswith("_") for part in module.split(".")[1:])
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            doc, body = _split_docstring(node)
            body_hash = "".join(ast.dump(item) for item in body)
            if node.name.startswith("_") or private_module:
                api.private.setdefault(node.name, body_hash)
                continue
            if isinstance(node, ast.ClassDef):
                init = next(
                    (item for item in body if isinstance(item, ast.FunctionDef) and item.name == "__init__"), None
                )
                params = extract_params(init.args, skip_first=True) if init else []
                methods = [
                    item.name for item in body if isinstance(item, ast.FunctionDef) and not item.name.startswith("_")
                ]
                kind = "class"
            else:
                params, methods, kind = extract_params(node.args), [], "function"
            qualname = f"{module}.{node.name}"
            api.symbols[qualname] = Symbol(
                qualname=qualname,
                module=module,
                name=node.name,
                kind=kind,
                params=params,
                doc=_first_paragraph(doc),
                deprecated=_is_deprecated(node),
                methods=methods,
                body_hash=body_hash,
                code=_code_text(node, body),
                doc_full=doc,
            )
    return api


# ----------------------------------------------------------------------------------------------------------------
# API diff
# ----------------------------------------------------------------------------------------------------------------


@dataclass
class ParamDiff:
    """Differences between two parameter lists of the same callable."""

    removed: list[str] = field(default_factory=list)
    added: list[str] = field(default_factory=list)  # rendered with default, e.g. "sparse: bool = False"
    default_changed: list[str] = field(default_factory=list)  # "name: old -> new"
    possible_renames: list[str] = field(default_factory=list)  # "old -> new"
    positional_shift: list[str] = field(default_factory=list)  # "sparse inserted before tokenizer"
    became_required: list[str] = field(default_factory=list)
    kind_changed: list[str] = field(default_factory=list)  # "sparse: positional-or-keyword -> keyword-only"

    def empty(self) -> bool:
        """Return True when nothing differs."""
        return not any(asdict(self).values())


def diff_params(old: list[Param], new: list[Param]) -> ParamDiff:
    """Compare two parameter lists: removals, additions, default and kind changes, renames and positional shifts."""
    diff = ParamDiff()
    old_by_name = {param.name: param for param in old}
    new_by_name = {param.name: param for param in new}
    removed = [param for param in old if param.name not in new_by_name]
    added = [param for param in new if param.name not in old_by_name]
    diff.removed = [param.name for param in removed]
    diff.added = [param.text() for param in added]
    for param in old:
        other = new_by_name.get(param.name)
        if other is None:
            continue
        if param.default != other.default:
            if param.default is not None and other.default is None:
                diff.became_required.append(param.name)
            else:
                diff.default_changed.append(f"{param.name}: {param.default} -> {other.default}")
        if param.kind != other.kind:  # for example a parameter that callers could pass by position became keyword-only
            diff.kind_changed.append(f"{param.name}: {KIND_NAMES[param.kind]} -> {KIND_NAMES[other.kind]}")
    old_index = {param.name: index for index, param in enumerate(old)}
    new_index = {param.name: index for index, param in enumerate(new)}
    for gone in removed:
        for fresh in added:
            if old_index[gone.name] == new_index[fresh.name] and gone.annotation == fresh.annotation:
                diff.possible_renames.append(f"{gone.name} -> {fresh.name}")
    positional = ("posonly", "pos")
    for fresh in added:
        if fresh.kind not in positional:
            continue
        later = [
            param
            for param in new[new_index[fresh.name] + 1 :]
            if param.kind in positional and param.name in old_by_name and old_by_name[param.name].kind in positional
        ]
        if later:
            only = " (positional-only)" if later[0].kind == "posonly" else ""
            diff.positional_shift.append(f"{fresh.name} inserted before {later[0].name}{only}")
    return diff


@dataclass
class Move:
    """A public symbol that kept its name but changed module."""

    old: str
    new: str


@dataclass
class SignatureChange:
    """A public symbol whose parameters changed (possibly while moving)."""

    old: str
    new: str
    diff: ParamDiff


@dataclass
class ImplementationChange:
    """An existing public symbol whose code or docstring changed."""

    old: str
    new: str
    code_changed: bool
    doc_changed: bool
    diff_lines: list[str]


@dataclass
class LegacyImport:
    """``from module import name`` as it worked at the base ref, and what happens at head."""

    statement: str
    outcome: str  # ok | ImportError | ModuleNotFoundError | unknown


@dataclass
class ApiDiff:
    """Net public API change between two refs."""

    moved: list[Move]
    added: list[str]
    removed: list[str]
    signature_changes: list[SignatureChange]
    implementation_changes: list[ImplementationChange]
    private_changed: list[str]
    legacy_imports: list[LegacyImport]
    deprecated_now: list[str]


def _same_params(first: Symbol, second: Symbol) -> bool:
    return [param.text() for param in first.params] == [param.text() for param in second.params]


def resolve_import(api: Api, module: str, name: str, *, depth: int = 0) -> str:
    """Say whether ``from module import name`` works against ``api`` (static check, nothing is executed)."""
    info = api.modules.get(module)
    if info is None:
        return "ModuleNotFoundError"
    if name in info.names:
        return "ok"
    if info.has_getattr:
        return "unknown"
    if depth < 2:
        for source in info.star_imports:
            if resolve_import(api, source, name, depth=depth + 1) == "ok":
                return "ok"
    return "ImportError"


DOC_PARAM_LINE = re.compile(r"^[+-]\s*:(param|raises|return|returns)\b")


def _implementation_diff(old: Symbol, new: Symbol, limit: int) -> list[str]:
    """Return the changed code lines (docstring excluded) followed by changed ``:param``/``:raises`` doc lines."""
    if not limit:
        return []
    code = difflib.unified_diff(old.code.splitlines(), new.code.splitlines(), lineterm="", n=0)
    lines = [line for line in code if line[:1] in "+-" and not line.startswith(("+++", "---"))]
    doc = difflib.unified_diff(old.doc_full.splitlines(), new.doc_full.splitlines(), lineterm="", n=0)
    doc_lines = [f"doc {line.strip()}" for line in doc if DOC_PARAM_LINE.match(line)]
    return [*lines[:limit], *doc_lines[: max(limit // 4, 2)]]


def diff_api(old: Api, new: Api, *, diff_limit: int = 60) -> ApiDiff:
    """Compute moved, added, removed and changed public symbols plus the legacy import check."""
    added = sorted(set(new.symbols) - set(old.symbols))
    removed = sorted(set(old.symbols) - set(new.symbols))
    by_name: dict[str, list[str]] = defaultdict(list)
    for qualname in added:
        by_name[new.symbols[qualname].name].append(qualname)
    moves: list[Move] = []
    taken: set[str] = set()
    for qualname in removed:
        symbol = old.symbols[qualname]
        candidates = [c for c in by_name.get(symbol.name, []) if new.symbols[c].kind == symbol.kind and c not in taken]
        exact = [c for c in candidates if _same_params(symbol, new.symbols[c])]
        pool = exact or candidates
        if len(pool) == 1:
            moves.append(Move(qualname, pool[0]))
            taken.add(pool[0])
    moved_old = {move.old for move in moves}
    pairs = [(q, q) for q in sorted(set(old.symbols) & set(new.symbols))] + [(m.old, m.new) for m in moves]

    signature_changes: list[SignatureChange] = []
    implementation: list[ImplementationChange] = []
    for old_name, new_name in pairs:
        before, after = old.symbols[old_name], new.symbols[new_name]
        params = diff_params(before.params, after.params)
        if not params.empty():
            signature_changes.append(SignatureChange(old_name, new_name, params))
        code_changed, doc_changed = before.body_hash != after.body_hash, before.doc_full != after.doc_full
        if code_changed or doc_changed:
            implementation.append(
                ImplementationChange(
                    old_name, new_name, code_changed, doc_changed, _implementation_diff(before, after, diff_limit)
                )
            )

    legacy: list[LegacyImport] = []
    for qualname in sorted({*moved_old, *(r for r in removed if r not in moved_old)}):
        symbol = old.symbols[qualname]
        outcome = resolve_import(new, symbol.module, symbol.name)
        legacy.append(LegacyImport(f"from {symbol.module} import {symbol.name}", outcome))

    private_changed = sorted(
        name for name, body in old.private.items() if name in new.private and new.private[name] != body
    )
    deprecated_now = sorted(q for q, s in new.symbols.items() if s.deprecated and not old.symbols.get(q, s).deprecated)
    return ApiDiff(
        moved=moves,
        added=[q for q in added if q not in taken],
        removed=[q for q in removed if q not in moved_old],
        signature_changes=signature_changes,
        implementation_changes=implementation,
        private_changed=private_changed,
        legacy_imports=legacy,
        deprecated_now=deprecated_now,
    )


# ----------------------------------------------------------------------------------------------------------------
# Packaging, CI and layout
# ----------------------------------------------------------------------------------------------------------------


def _requirement_name(requirement: str) -> str:
    match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
    return re.sub(r"[-_.]+", "-", match.group(1)).lower() if match else requirement.strip()


def _requirement_spec(requirement: str) -> str:
    return re.sub(r"^\s*[A-Za-z0-9][A-Za-z0-9._-]*\s*(\[[^\]]*\])?\s*", r"\1", requirement).strip() or "(any)"


def _read_pyproject(repo: Path, ref: str) -> dict:
    text = git_show(repo, ref, "pyproject.toml")
    if text is None:
        return {}
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return {}


def _python_versions(classifiers: list[str]) -> list[str]:
    prefix = "Programming Language :: Python :: "
    versions = [
        c[len(prefix) :] for c in classifiers if c.startswith(prefix) and re.fullmatch(r"3\.\d+", c[len(prefix) :])
    ]
    return sorted(versions, key=lambda value: int(value.split(".")[1]))


def _requirement_map(requirements: list[str]) -> dict[str, str]:
    return {_requirement_name(requirement): _requirement_spec(requirement) for requirement in requirements}


def _diff_requirements(label: str, old: dict[str, str], new: dict[str, str]) -> list[str]:
    lines = [f"{label} added: {name} {new[name]}" for name in sorted(set(new) - set(old))]
    lines += [f"{label} removed: {name} {old[name]}" for name in sorted(set(old) - set(new))]
    lines += [
        f"{label} changed: {name} {old[name]} -> {new[name]}"
        for name in sorted(old)
        if name in new and old[name] != new[name]
    ]
    return lines


def diff_packaging(repo: Path, base: str, head: str) -> list[str]:
    """Describe support-matrix and dependency changes between two refs from ``pyproject.toml``."""
    old, new = _read_pyproject(repo, base), _read_pyproject(repo, head)
    old_project, new_project = old.get("project", {}), new.get("project", {})
    lines: list[str] = []
    if old_project.get("requires-python") != new_project.get("requires-python"):
        lines.append(f"requires-python: {old_project.get('requires-python')} -> {new_project.get('requires-python')}")
    old_versions, new_versions = (
        _python_versions(old_project.get("classifiers", [])),
        _python_versions(new_project.get("classifiers", [])),
    )
    if old_versions != new_versions:
        lines.append(f"python classifiers: {', '.join(old_versions)} -> {', '.join(new_versions)}")
    old_backend = old.get("build-system", {}).get("build-backend")
    new_backend = new.get("build-system", {}).get("build-backend")
    if old_backend != new_backend:
        lines.append(f"build backend: {old_backend} -> {new_backend}")
    lines += _diff_requirements(
        "dependency",
        _requirement_map(old_project.get("dependencies", [])),
        _requirement_map(new_project.get("dependencies", [])),
    )
    old_extras, new_extras = old_project.get("optional-dependencies", {}), new_project.get("optional-dependencies", {})
    for extra in sorted(set(old_extras) | set(new_extras)):
        if extra not in old_extras:
            lines.append(f"optional extra added: {extra} = {', '.join(new_extras[extra])}")
        elif extra not in new_extras:
            lines.append(f"optional extra removed: {extra}")
        else:
            lines += _diff_requirements(
                f"extra [{extra}]", _requirement_map(old_extras[extra]), _requirement_map(new_extras[extra])
            )
    return lines


@dataclass
class Workflow:
    """A GitHub Actions workflow reduced to the names a reader sees."""

    path: str
    name: str
    jobs: dict[str, str]
    matrix: list[str]


def _parse_workflow(path: str, text: str) -> Workflow:
    name, jobs, matrix, current_job, in_jobs = Path(path).stem, {}, [], None, False
    for line in text.splitlines():
        if line.startswith("jobs:"):
            in_jobs = True
            continue
        if not in_jobs and (match := WORKFLOW_NAME.match(line)):
            name = match.group(1).strip("'\"")
        elif in_jobs and (match := WORKFLOW_JOB.match(line)):
            current_job = match.group(1)
            jobs[current_job] = current_job
        elif in_jobs and current_job and (match := WORKFLOW_JOB_NAME.match(line)):
            if jobs[current_job] == current_job:
                jobs[current_job] = match.group(1).strip("'\"")
        if match := MATRIX_LINE.match(line):
            entry = f"{match.group(1)}: {match.group(2)}"
            if entry not in matrix:
                matrix.append(entry)
    return Workflow(path, name, jobs, matrix)


def _workflows(repo: Path, ref: str) -> dict[str, Workflow]:
    found: dict[str, Workflow] = {}
    for path in git(repo, "ls-tree", "-r", "--name-only", ref, "--", ".github/workflows").splitlines():
        if path.endswith((".yml", ".yaml")):
            text = git_show(repo, ref, path)
            if text is not None:
                found[path] = _parse_workflow(path, text)
    return found


def diff_workflows(repo: Path, base: str, head: str) -> list[str]:
    """Describe added, removed and changed GitHub Actions workflows, jobs and test matrices."""
    old, new = _workflows(repo, base), _workflows(repo, head)
    lines: list[str] = []
    for path in sorted(set(new) - set(old)):
        jobs = "; ".join(f"{job_id}: {title}" for job_id, title in new[path].jobs.items())
        lines.append(f"workflow added: {new[path].name} ({path}); jobs: {jobs}")
    for path in sorted(set(old) - set(new)):
        lines.append(f"workflow removed: {old[path].name} ({path})")
    for path in sorted(set(old) & set(new)):
        before, after = old[path], new[path]
        for job_id in sorted(set(after.jobs) - set(before.jobs)):
            lines.append(f"job added in {after.name}: {job_id}: {after.jobs[job_id]}")
        for job_id in sorted(set(before.jobs) - set(after.jobs)):
            lines.append(f"job removed from {before.name}: {job_id}")
        if before.matrix != after.matrix:
            lines.append(f"matrix in {after.name}: {' / '.join(before.matrix)} -> {' / '.join(after.matrix)}")
    return lines


def new_top_level_paths(repo: Path, base: str, head: str) -> list[str]:
    """List top-level files and directories that did not exist at ``base``, with file counts."""
    # NUL-separated output: without it git puts a name with a quote sign, a tab or a newline in quotes
    existing = set(git(repo, "ls-tree", "-z", "--name-only", base).split("\0"))
    counts: Counter[str] = Counter()
    folders: set[str] = set()  # a path with a slash in it lives in a folder, as the new tree says (not the checkout)
    changes = git(repo, "diff", "-z", "--name-status", "--no-renames", base, head).split("\0")
    for status, path in zip(changes[0::2], changes[1::2]):
        top = path.split("/")[0]
        if status == "A" and top not in existing:
            counts[top] += 1
            if "/" in path:
                folders.add(top)
    return [f"{top}/ ({count} files)" if top in folders else top for top, count in sorted(counts.items())]


def previous_changelog_section(repo: Path, head: str, limit: int = 3500) -> str:
    """Return the newest section of CHANGELOG.md at ``head`` as a style example."""
    text = git_show(repo, head, "CHANGELOG.md") or ""
    sections = re.split(r"(?m)^(?=## )", text)
    section = next((s for s in sections if s.startswith("## ")), "")
    return section.strip()[:limit]


# ----------------------------------------------------------------------------------------------------------------
# Must-mention facts
# ----------------------------------------------------------------------------------------------------------------

FAILING_IMPORTS = {"ImportError", "ModuleNotFoundError"}
SECTION_LABELS = {"breaking_changes": "Breaking Changes", "added": "Added", "changed": "Changed", "fixed": "Fixed"}
DEV_EXTRAS = {"test", "tests", "dev", "docs", "doc", "lint", "build", "typing"}  # extras for maintainers, not users
DEPENDENCY_CHANGE = re.compile(r"^dependency changed: (?P<name>\S+) (?P<old>.+?) -> (?P<new>.+)$")
LOWER_BOUND = re.compile(r">=\s*(\d+(?:\.\d+)*)")
JOB_STATUS = re.compile(r"\s*\((?:blocking|advisory|non-blocking)\)\s*$")
CI_STATUS_JOB = re.compile(r"(?:^|[:;])\s*([^:;]*\((?:blocking|advisory|non-blocking)\))")
POSITIONAL_SHIFT = re.compile(r"^(?P<new>\S+) inserted before (?P<later>\S+)(?P<only> \(positional-only\))?$")
INSTALLER = re.compile(r"^install\.\w+$")
DEPENDENCY_ADDED = re.compile(r"^dependency added: (?P<name>\S+) (?P<spec>.+)$")
UPPER_BOUND = re.compile(r"<=?\s*\d+(?:\.\d+)*")
FIX_TITLE = re.compile(r"^\W*(?:fix(?:es|ed)?|bugfix|hotfix)\b", re.IGNORECASE)
TITLE_NUMBER = re.compile(r"\s*\(?#\d+\)?")
IDENTIFIER_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
SKILL_EVALUATOR = re.compile(r"^\s*skillevaluator\b", re.IGNORECASE | re.MULTILINE)
TOOL_VENDOR = re.compile(r"\b(\w+)\s+SkillEvaluator\b")
JUDGE_MODEL = re.compile(r'^(OLLAMA_LLM(?:_ALT)?_MODEL)="([^"]+)"', re.MULTILINE)
# Who trains a model family served by Ollama (the family is the part of the tag before the first digit or colon).
MODEL_VENDORS = {
    "granite": "IBM",
    "phi": "Microsoft",
    "gemma": "Google",
    "qwen": "Alibaba",
    "llama": "Meta",
    "mistral": "Mistral AI",
    "ministral": "Mistral AI",
}
MATRIX_CHANGE = re.compile(r"^matrix in (?P<workflow>.+?): (?P<before>.*) -> (?P<after>.*)$")
JOB_ADDED = re.compile(r"^job added in (?P<workflow>.+?): (?P<job>[^:]+): (?P<title>.*)$")
MATRIX_VALUE = re.compile(r"[\w.-]+")
RUNNER_OS = {"windows": "Windows", "macos": "macOS", "linux": "Linux"}  # a job named after an operating system


@dataclass
class Requirement:
    """One fact the notes must state.

    ``text`` is the line shown to the model. ``terms`` are what a check looks for in the notes (case does not matter;
    no terms means the line is information only). ``section`` is the key of the notes section that has to hold the
    fact (``None``: any section). With ``same_item`` all the terms must be in one item, otherwise in the section.
    """

    section: str | None
    text: str
    terms: list[str] = field(default_factory=list)
    same_item: bool = False


def _count(number: int, noun: str) -> str:
    """Return ``1 name`` or ``2 names``."""
    return f"{number} {noun}" + ("" if number == 1 else "s")


def _lower_bound(spec: str) -> tuple[int, ...] | None:
    """Return the ``>=`` bound of a requirement such as ``>=3.0.0`` as a tuple of numbers.

    Trailing zeros are left out (``2.0`` and ``2.0.0`` are one version), so that only a real increase compares higher.
    """
    match = LOWER_BOUND.search(spec)
    if not match:
        return None
    numbers = [int(part) for part in match.group(1).split(".")]
    while len(numbers) > 1 and numbers[-1] == 0:
        numbers.pop()
    return tuple(numbers)


def _minimum(spec: str) -> str | None:
    """Return the text of the ``>=`` bound of a requirement such as ``>=3.0.0`` (here ``3.0.0``)."""
    match = LOWER_BOUND.search(spec)
    return match.group(1) if match else None


def _python_requirement(packaging: list[str]) -> list[Requirement]:
    """Return the Python support change (new minimum, dropped versions) from the packaging lines."""
    found: dict[str, str] = {}
    for line in packaging:
        for key in ("requires-python", "python classifiers"):
            if line.startswith(f"{key}: "):
                found[key] = line[len(key) + 2 :]
    if not found:
        return []
    terms: list[str] = []
    parts: list[str] = []
    if "requires-python" in found:
        old, _, new = found["requires-python"].partition(" -> ")
        parts.append(f"requires-python {old} -> {new}")
        minimum = _minimum(new)
        if minimum:
            terms.append(minimum)
    if "python classifiers" in found:
        old, _, new = found["python classifiers"].partition(" -> ")
        before, after = (
            [v.strip() for v in old.split(",") if v.strip()],
            [v.strip() for v in new.split(",") if v.strip()],
        )
        dropped = [version for version in before if version not in after]
        if dropped:
            parts.append(f"dropped Python {', '.join(dropped)}")
            terms += dropped
        parts.append(f"supported Python versions now {', '.join(after)}")
    return [Requirement("breaking_changes", "Python support: " + "; ".join(parts), terms, same_item=False)]


def _cap(spec: str) -> tuple[tuple[int, ...], int] | None:
    """Return the upper bound of a requirement such as ``<3.3.0`` as (the numbers, 1 for ``<=`` and 0 for ``<``).

    ``<2`` is stricter than ``<=2`` (it excludes 2 itself) and so it sorts before it; ``<2.0`` is ``<2``.
    """
    match = UPPER_BOUND.search(spec)
    if not match:
        return None
    numbers = [int(part) for part in re.findall(r"\d+", match.group(0))]
    while len(numbers) > 1 and numbers[-1] == 0:
        numbers.pop()
    return tuple(numbers), int(match.group(0).startswith("<="))


def _cap_is_news(old: str, new: str) -> bool:
    """Return True when ``new`` has an upper bound that ``old`` had not, or a lower (stricter) one."""
    after = _cap(new)
    before = _cap(old)
    return after is not None and (before is None or after < before)


def _upper_bound_requirement(name: str, spec: str) -> list[Requirement]:
    """Return the requirement for a dependency whose spec ``spec`` has an upper bound (``<3.3.0``), or nothing."""
    bound = UPPER_BOUND.search(spec)
    if not bound:
        return []
    text = (
        f"New upper bound on a dependency: {name} {spec} (an environment with a newer {name} has to "
        f"downgrade it); report it next to the raised minimums"
    )
    return [Requirement("breaking_changes", text, [name, bound.group(0).lstrip("<= ")], same_item=True)]


def _dependency_requirements(packaging: list[str]) -> list[Requirement]:
    """Return one requirement per dependency whose minimum version was raised or that got an upper bound."""
    found = []
    for line in packaging:
        match = DEPENDENCY_CHANGE.match(line)
        if match:
            old, new = _lower_bound(match.group("old")), _lower_bound(match.group("new"))
            if old and new and new > old:
                minimum = _minimum(match.group("new")) or ""
                text = f"Raised minimum: {match.group('name')} {match.group('old')} -> {match.group('new')}"
                found.append(Requirement("breaking_changes", text, [match.group("name"), minimum], same_item=True))
            if _cap_is_news(match.group("old"), match.group("new")):
                found += _upper_bound_requirement(match.group("name"), match.group("new"))
            continue
        match = DEPENDENCY_ADDED.match(line)
        if match:
            found += _upper_bound_requirement(match.group("name"), match.group("spec"))
    return found


def _import_requirements(diff: ApiDiff, api_old: Api, api_new: Api) -> list[Requirement]:
    """Return, per old module whose names no longer import from it, the new modules of those names."""
    failing = {item.statement for item in diff.legacy_imports if item.outcome in FAILING_IMPORTS}
    targets: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for move in diff.moved:
        before, after = api_old.symbols[move.old], api_new.symbols[move.new]
        if f"from {before.module} import {before.name}" in failing:
            targets[before.module][after.module].append(before.name)
    gone: dict[str, list[str]] = defaultdict(list)
    for qualname in diff.removed:
        symbol = api_old.symbols[qualname]
        if f"from {symbol.module} import {symbol.name}" in failing:
            gone[symbol.module].append(symbol.name)
    found = []
    for module in sorted(targets):
        new_modules = sorted(targets[module])
        count = sum(len(names) for names in targets[module].values())
        where = "; ".join(f"{new} ({', '.join(sorted(set(targets[module][new])))})" for new in new_modules)
        moved_names = sorted({name for names in targets[module].values() for name in names})
        text = (
            f"Moved imports: {_count(count, 'name')} no longer import from {module} (ImportError at head); "
            f"they moved to the submodules {where}. Give the old module, name every new submodule and list every "
            f"moved name"
        )
        found.append(Requirement("breaking_changes", text, [module, *new_modules, *moved_names]))
    for module in sorted(gone):
        text = f"Removed without replacement from {module}: {', '.join(sorted(gone[module]))}"
        found.append(Requirement("breaking_changes", text, sorted(gone[module])))
    return found


def _new_symbols_requirement(diff: ApiDiff, api_new: Api) -> list[Requirement]:
    """Return the list of new public symbols (information only: ``notes_checks`` checks every name)."""
    if not diff.added:
        return []
    by_module: dict[str, list[str]] = defaultdict(list)
    for qualname in diff.added:
        symbol = api_new.symbols[qualname]
        by_module[symbol.module].append(symbol.name)
    listing = "; ".join(f"{module}: {', '.join(sorted(names))}" for module, names in sorted(by_module.items()))
    return [Requirement("added", f"New public symbols ({len(diff.added)}), name every one: {listing}")]


def _extra_requirements(packaging: list[str], distribution: str) -> list[Requirement]:
    """Return one requirement per new optional extra a user installs (not the extras for tests and docs)."""
    found = []
    for line in packaging:
        match = re.match(r"^optional extra added: (?P<name>[\w.-]+) = (?P<deps>.*)$", line)
        if match and match.group("name") not in DEV_EXTRAS:
            install = f"{distribution}[{match.group('name')}]"
            found.append(
                Requirement("added", f"New install extra {install} (installs {match.group('deps')})", [install])
            )
    return found


def _signature_requirements(diff: ApiDiff) -> list[Requirement]:
    """Return keyword advice for inserted positional parameters and the possible parameter renames."""
    found = []
    for change in diff.signature_changes:
        function = change.new.rsplit(".", 1)[-1]
        for shift in change.diff.positional_shift:
            match = POSITIONAL_SHIFT.match(shift)
            if match and match.group("only"):  # it cannot be passed by keyword: the advice is to check the calls
                text = (
                    f"{function}: the new parameter {match.group('new')} was inserted before {match.group('later')}, "
                    f"which can only be passed by position, so a call that passed {match.group('later')} by "
                    f"position now breaks: tell users to pass the arguments by position in the new order (it cannot be "
                    f"passed by keyword)"
                )
                found.append(Requirement("changed", text, [match.group("later"), "position"], same_item=True))
            elif match:
                text = (
                    f"{function}: the new parameter {match.group('new')} was inserted before {match.group('later')}, "
                    f"so a call that passed {match.group('later')} by position now breaks: tell users to pass "
                    f"{match.group('later')} by keyword"
                )
                found.append(Requirement("changed", text, [match.group("later"), "keyword"], same_item=True))
        for rename in change.diff.possible_renames:
            old, _, new = rename.partition(" -> ")
            text = (
                f"{function}: parameter {old} was possibly renamed to {new} (same position and type); report it "
                f"under fixed with both names only when the pull requests say so"
            )
            found.append(Requirement("fixed", text))
    return found


def _parameter_requirements(diff: ApiDiff) -> list[Requirement]:
    """Return one requirement per existing public function that gained parameters: every new name must be stated."""
    found = []
    for change in diff.signature_changes:
        names = [match.group(0) for param in change.diff.added if (match := IDENTIFIER_WORD.match(param.lstrip("*")))]
        if not names:
            continue
        function = change.new.rsplit(".", 1)[-1]
        text = f"{function}: new parameters {', '.join(names)}. Name each one in backticks and say what it is for"
        found.append(Requirement(None, text, [function, *(f"`{name}`" for name in names)], same_item=True))
    return found


def _model_family(tag: str) -> str:
    """Return the family of an Ollama tag: ``granite`` for ``granite4.1:3b``."""
    match = re.match(r"[A-Za-z]+", tag.rsplit("/", 1)[-1])
    return match.group(0).lower() if match else tag.lower()


def _skills_tools_fact(repo: Path, head: str) -> tuple[str, list[str]] | None:
    """Return the tools behind the skills checks: SkillEvaluator and the Ollama models that judge duplicates."""
    requirements = git_show(repo, head, "requirements-skills.txt") or ""
    pins = git_show(repo, head, ".github/tier2/pins.env") or ""
    parts: list[str] = []
    terms: list[str] = []
    if SKILL_EVALUATOR.search(requirements):
        vendor = TOOL_VENDOR.search(requirements)
        parts.append(f"the checks run with {vendor.group(1) + ' ' if vendor else ''}SkillEvaluator")
        terms.append("SkillEvaluator")
    judges = dict(JUDGE_MODEL.findall(pins))
    served = []
    for key, role in (("OLLAMA_LLM_MODEL", "first judge"), ("OLLAMA_LLM_ALT_MODEL", "second judge")):
        tag = judges.get(key)
        if tag:
            family = _model_family(tag)
            vendor = MODEL_VENDORS.get(family)
            served.append(f"{vendor + ' ' if vendor else ''}{tag} ({role})")
            terms.append(family)
    if served:
        parts.append(f"the advisory duplicate check is judged by the Ollama-served models {' and '.join(served)}")
    return (f"Skills validation tools: {'; '.join(parts)}", terms) if parts else None


def _matrix_versions(matrix: str) -> list[str]:
    """Return the Python versions of one side of a ``matrix in ...`` line (``python-version: [ "3.11", "3.12" ]``)."""
    versions: list[str] = []
    for entry in matrix.split(" / "):
        key, _, values = entry.partition(":")
        if "python" in key:
            versions += MATRIX_VALUE.findall(values)
    return versions


def _build_fact(workflows: list[str]) -> tuple[str, list[str]] | None:
    """Return the test matrix and the operating-system jobs that a workflow gained (for example the Build workflow)."""
    parts: list[str] = []
    terms: list[str] = []
    for line in workflows:
        if match := MATRIX_CHANGE.match(line):
            before = _matrix_versions(match["before"])
            added = [version for version in dict.fromkeys(_matrix_versions(match["after"])) if version not in before]
            if added:
                parts.append(f"the test matrix of {match['workflow']} now covers Python {', '.join(added)}")
                terms += added
        elif match := JOB_ADDED.match(line):
            text = f"{match['job']} {match['title']}".lower()
            for word, name in RUNNER_OS.items():
                if word in text:
                    parts.append(f"{match['workflow']} has a new {name} job ({match['job'].strip()})")
                    terms.append(name)
    return (f"CI test matrix and jobs: {'; '.join(parts)}", terms) if parts else None


def _jobs_fact(workflows: list[str]) -> tuple[str, list[str]] | None:
    """Return the blocking and advisory jobs; the terms are the name of every job and the status words in use."""
    jobs: list[str] = []
    for line in workflows:
        jobs += [match.strip() for match in CI_STATUS_JOB.findall(line)]
    jobs = list(dict.fromkeys(jobs))
    if not jobs:
        return None
    names = [JOB_STATUS.sub("", job).strip() for job in jobs]
    words = [word for word in ("blocking", "advisory") if any(word in job for job in jobs)]
    return f"CI jobs and their status: {'; '.join(jobs)}", [*dict.fromkeys(names), *words]


def _ci_requirement(repo: Path, head: str, workflows: list[str]) -> list[Requirement]:
    """Return the one CI item: the jobs and their status, the tools behind the skills checks, what the Build gained.

    The facts are checked together, in one item of ``changed``: the jobs by name next to their status, and, when any
    job is reported, the tools behind the skills checks. A change of the test matrix is reported without any job.
    """
    jobs, build = _jobs_fact(workflows), _build_fact(workflows)
    if not jobs and not build:
        return []
    facts = [fact for fact in (jobs, _skills_tools_fact(repo, head) if jobs else None, build) if fact]
    text = "CI item, all in ONE item: " + ". ".join(fact for fact, _ in facts) + ". "
    text += "Name each job and say whether it is blocking or advisory" if jobs else "Say so in the CI item"
    terms = list(dict.fromkeys(term for _, fact_terms in facts for term in fact_terms))
    return [Requirement("changed", text, terms, same_item=True)]


def _fix_requirements(changes: list[Change], diff: ApiDiff, api_new: Api) -> list[Requirement]:
    """Return one requirement per bug-fix pull request whose title names a public function that is not new."""
    new_names = {api_new.symbols[qualname].name for qualname in diff.added}
    public = {symbol.name for symbol in api_new.symbols.values()} - new_names
    found = []
    for change in changes:
        if change.relevance != "user" or not FIX_TITLE.match(change.title):
            continue
        title = TITLE_NUMBER.sub("", change.title).strip()
        names = [word for word in dict.fromkeys(IDENTIFIER_WORD.findall(title)) if word in public]
        if names:
            text = (
                f'Bug-fix pull request "{title}": the notes have to say what was fixed in {", ".join(names)} '
                f"(under fixed; under changed when it is a new check that raises an error)"
            )
            found.append(Requirement(None, text, names))
    return found


def _skill_requirement(repo: Path, base: str, head: str, new_paths: list[str]) -> list[Requirement]:
    """Return the new Agent Skills (folders of ``skills/``) and the new installer scripts."""

    def skills(ref: str) -> set[str]:
        listing = git(repo, "ls-tree", "-d", "--name-only", ref, "skills/", check=False)
        return {line.rsplit("/", 1)[-1] for line in listing.splitlines() if line.strip()}

    names = sorted(skills(head) - skills(base))
    installers = [path for path in new_paths if INSTALLER.match(path)]
    if not names and not installers:
        return []
    parts = []
    if names:
        parts.append(f"{len(names)} new Agent Skills: {', '.join(names)}")
    if installers:
        parts.append(f"new installer scripts: {', '.join(installers)}")
    return [Requirement("added", "; ".join(parts) + ". Name them all", [*names, *installers])]


def must_mention(
    repo: Path,
    base: str,
    head: str,
    package: str,
    diff: ApiDiff,
    api_old: Api,
    api_new: Api,
    packaging: list[str],
    workflows: list[str],
    new_paths: list[str],
    changes: list[Change],
) -> list[Requirement]:
    """Return the facts the notes must state, computed from the same sources as the rest of the pack."""
    distribution = re.sub(r"[-_.]+", "-", _read_pyproject(repo, head).get("project", {}).get("name") or package).lower()
    found = [
        *_python_requirement(packaging),
        *_dependency_requirements(packaging),
        *_import_requirements(diff, api_old, api_new),
        *_new_symbols_requirement(diff, api_new),
        *_extra_requirements(packaging, distribution),
        *_skill_requirement(repo, base, head, new_paths),
        *_signature_requirements(diff),
        *_parameter_requirements(diff),
        *_ci_requirement(repo, head, workflows),
        *_fix_requirements(changes, diff, api_new),
    ]
    order = {key: index for index, key in enumerate(SECTION_LABELS)}
    return sorted(found, key=lambda item: order.get(item.section or "", len(order)))  # stable: ties keep their order


# ----------------------------------------------------------------------------------------------------------------
# Pull requests
# ----------------------------------------------------------------------------------------------------------------


def categorize(path: str, package: str) -> str:
    """Put a changed file into one coarse category used to judge who a change matters to."""
    name = path.rsplit("/", 1)[-1]
    if name in LOCK_FILES:
        return "lock"
    if path.startswith(f"{package}/"):
        return "library"
    if path.startswith("skills/") or name.startswith("install."):
        return "skills"
    if path.startswith(("tests/", "test/")):
        return "tests"
    if path.startswith(".github/"):
        return "ci"
    if path.startswith("docs/") or name in {"README.md", "README.rst"}:
        return "docs"
    if name == "CHANGELOG.md":
        return "changelog"
    if name in PACKAGING_NAMES or re.match(r"requirements.*\.txt$", name) or name.startswith(("deploy-", "Dockerfile")):
        return "packaging"
    return "other"


def _is_version_file(path: str, package: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return path == f"{package}/__init__.py" or name in {
        "test_version.py",
        "pyproject.toml",
        "meta.yaml",
        "CHANGELOG.md",
        *LOCK_FILES,
    }


def classify_change(title: str, files: list[str], package: str) -> tuple[str, str]:
    """Return ``(relevance, reason)``: relevance is ``user``, ``maintainer`` or ``noise``."""
    categories = {categorize(path, package) for path in files}
    if DEPENDENCY_BUMP.match(title):
        return "noise", "dependency bump"
    if files and categories <= {"lock"}:
        return "noise", "lockfile only"
    if files and categories <= {"tests"}:
        return "noise", "tests only"
    if files and all(_is_version_file(path, package) for path in files) and VERSION_TITLE.search(title):
        return "noise", "version bump"
    if categories & USER_CATEGORIES:
        return "user", ", ".join(sorted(categories & USER_CATEGORIES))
    return "maintainer", ", ".join(sorted(categories)) or "no files"


def clean_body(body: str, cap: int) -> str:
    """Drop trailers, version and dependency-bump blocks and repeated lines from a commit body, then cap its length."""
    seen: set[str] = set()
    kept: list[str] = []
    skipping = False
    for raw in body.splitlines():
        line = raw.rstrip()
        key = line.strip()
        if raw.startswith("* "):
            skipping = bool(HOUSEKEEPING_BLOCK.search(key))
        if skipping or not key or TRAILER.search(line) or VERSION_LINE.search(line) or RULE_LINE.match(line):
            continue
        if key in seen:
            continue
        seen.add(key)
        kept.append(line)
    text = "\n".join(kept)
    if len(text) <= cap:
        return text
    if cap <= len(ELLIPSIS):
        return text[: max(cap, 0)]
    return text[: cap - len(ELLIPSIS)].rstrip() + ELLIPSIS


def find_stale_claims(body: str, api: Api, package: str) -> list[str]:
    """Flag lines that say a public symbol lives in a module where it does not live at head (one claim per symbol)."""
    by_name: dict[str, set[str]] = defaultdict(set)
    for symbol in api.symbols.values():
        by_name[symbol.name].add(symbol.module)
    dotted = re.compile(rf"{re.escape(package)}(?:\.[A-Za-z_][A-Za-z0-9_]*)+")
    claims: dict[str, str] = {}
    for line in body.splitlines():
        names = [name for name in set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", line)) if len(by_name.get(name, ())) == 1]
        if not names:
            continue
        mentions = [m.lower() for m in dotted.findall(line)]
        mentions += [w.lower() for w in MODULE_WORD.findall(line) if w.lower() not in NOT_A_MODULE]
        for name in names:
            (home,) = by_name[name]
            for mention in mentions:
                if "." in mention:
                    consistent = home == mention or home.startswith(mention + ".")
                else:
                    consistent = any(s.startswith(mention) or mention.startswith(s) for s in home.lower().split("."))
                if not consistent and name not in claims:
                    claims[name] = f"{name}: the message says '{mention}', at head it lives in {home}"
    return [claims[name] for name in sorted(claims)]


@dataclass
class Change:
    """One merged pull request (first-parent commit) of the release range."""

    sha: str
    numbers: list[int]
    title: str
    body: str
    files: list[str]
    categories: dict[str, int]
    relevance: str
    reason: str
    stale_claims: list[str] = field(default_factory=list)


def collect_changes(repo: Path, base: str, head: str, package: str, api_head: Api) -> list[Change]:
    """List the first-parent commits of ``base..head`` oldest first, classified and checked against ``api_head``."""
    changes: list[Change] = []
    log = git(repo, "log", "--first-parent", "--reverse", "--format=%H%x1f%s%x1f%b%x1e", f"{base}..{head}")
    for record in log.split("\x1e"):
        if not record.strip():
            continue
        sha, title, body = (record.strip("\n").split("\x1f") + ["", ""])[:3]
        sha = sha.strip()
        parent = git(repo, "rev-parse", "--verify", "--quiet", f"{sha}^1", check=False).strip()
        numstat = (
            git(repo, "diff", "--numstat", "--no-renames", parent, sha)
            if parent
            else git(repo, "show", "--numstat", "--no-renames", "--format=", sha)
        )
        files = [line.split("\t")[2] for line in numstat.splitlines() if line.count("\t") >= 2]
        numbers = [int(number) for number in PR_SUFFIX.findall(title)]
        clean_title = PR_SUFFIX.sub("", title).strip()
        relevance, reason = classify_change(clean_title, files, package)
        change = Change(
            sha=sha[:7],
            numbers=numbers,
            title=clean_title,
            body=body.strip(),
            files=files,
            categories=dict(Counter(categorize(path, package) for path in files)),
            relevance=relevance,
            reason=reason,
        )
        if relevance != "noise":
            change.stale_claims = find_stale_claims(f"{clean_title}\n{body}", api_head, package)
        changes.append(change)
    return changes


# ----------------------------------------------------------------------------------------------------------------
# Analysis and rendering
# ----------------------------------------------------------------------------------------------------------------


@dataclass
class Analysis:
    """Everything extracted for one release range."""

    repo: Path
    base: str
    head: str
    base_sha: str
    head_sha: str
    package: str
    api_old: Api
    api_new: Api
    api_diff: ApiDiff
    packaging: list[str]
    workflows: list[str]
    new_paths: list[str]
    changes: list[Change]
    previous_changelog: str
    shortstat: str
    requirements: list[Requirement]


def analyze(repo: Path, base: str, head: str, package: str) -> Analysis:
    """Extract every fact of the release range ``base..head``."""
    api_old, api_new = collect_api(repo, base, package), collect_api(repo, head, package)
    api_diff = diff_api(api_old, api_new)
    packaging, workflows = diff_packaging(repo, base, head), diff_workflows(repo, base, head)
    new_paths = new_top_level_paths(repo, base, head)
    changes = collect_changes(repo, base, head, package, api_new)
    return Analysis(
        repo=repo,
        base=base,
        head=head,
        base_sha=git(repo, "rev-parse", "--short", base).strip(),
        head_sha=git(repo, "rev-parse", "--short", head).strip(),
        package=package,
        api_old=api_old,
        api_new=api_new,
        api_diff=api_diff,
        packaging=packaging,
        workflows=workflows,
        new_paths=new_paths,
        changes=changes,
        previous_changelog=previous_changelog_section(repo, head),
        shortstat=git(repo, "diff", "--shortstat", base, head).strip(),
        requirements=must_mention(
            repo, base, head, package, api_diff, api_old, api_new, packaging, workflows, new_paths, changes
        ),
    )


@dataclass
class Caps:
    """Size limits applied while rendering; they shrink step by step until the pack fits the token budget."""

    body: int
    diff_lines: int
    doc: int
    maintainer_bodies: bool


# The first RICH_CAP_STEPS steps keep (almost) everything the collectors found: long pull request bodies, long diffs
# and docstrings. A budget below RICH_CAPS_MIN_BUDGET_TOKENS never uses them, so the default sizes of the modes (16000
# and less) render exactly as before; a pack of about 31000 tokens (the 1.9.0 to 1.10.0 range) is asked for with the
# ``pack_tokens`` input when the model and the context window can take it.
RICH_CAP_STEPS = 2
RICH_CAPS_MIN_BUDGET_TOKENS = 25000

CAP_STEPS = (
    Caps(body=6000, diff_lines=400, doc=3000, maintainer_bodies=True),
    Caps(body=3000, diff_lines=120, doc=1500, maintainer_bodies=True),
    Caps(body=1200, diff_lines=40, doc=600, maintainer_bodies=True),
    Caps(body=700, diff_lines=24, doc=400, maintainer_bodies=True),
    Caps(body=400, diff_lines=12, doc=250, maintainer_bodies=False),
    Caps(body=200, diff_lines=6, doc=160, maintainer_bodies=False),
    Caps(body=0, diff_lines=0, doc=100, maintainer_bodies=False),
)


def estimate_tokens(text: str) -> int:
    """Rough token count (the real count depends on the model's tokenizer)."""
    return int(len(text) / CHARS_PER_TOKEN)


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: max(limit - 3, 0)].rstrip() + "..."


def _param_diff_text(diff: ParamDiff) -> str:
    parts = []
    if diff.possible_renames:
        parts.append("possible rename: " + ", ".join(diff.possible_renames))
    removed = [
        name for name in diff.removed if not any(pair.startswith(f"{name} ->") for pair in diff.possible_renames)
    ]
    if removed:
        parts.append("removed: " + ", ".join(removed))
    renamed_to = {pair.split(" -> ")[1] for pair in diff.possible_renames}
    added = [text for text in diff.added if text.split(":")[0].split(" =")[0] not in renamed_to]
    if added:
        parts.append("added: " + ", ".join(added))
    if diff.positional_shift:
        parts.append("positional order changed: " + ", ".join(diff.positional_shift))
    if diff.kind_changed:
        parts.append("parameter kind changed: " + ", ".join(diff.kind_changed))
    if diff.default_changed:
        parts.append("default changed: " + ", ".join(diff.default_changed))
    if diff.became_required:
        parts.append("now required: " + ", ".join(diff.became_required))
    return "; ".join(parts)


def _section_must_mention(analysis: Analysis) -> str:
    lines = [
        f"- [{SECTION_LABELS.get(item.section or '', 'any section')}] {item.text}" for item in analysis.requirements
    ]
    return "\n".join(lines) or "- none"


def _section_range(analysis: Analysis) -> str:
    counts: Counter[str] = Counter()
    for change in analysis.changes:
        counts[change.relevance] += 1
    mix = ", ".join(f"{counts[key]} {key}" for key in ("user", "maintainer", "noise") if counts[key])
    return (
        f"base: {analysis.base} ({analysis.base_sha})\nhead: {analysis.head} ({analysis.head_sha})\n"
        f"merged pull requests: {len(analysis.changes)} ({mix})\n{analysis.shortstat}"
    )


def _section_api(analysis: Analysis, caps: Caps) -> str:
    diff, new, old = analysis.api_diff, analysis.api_new, analysis.api_old
    lines: list[str] = []
    broken = [item for item in diff.legacy_imports if item.outcome in {"ImportError", "ModuleNotFoundError"}]
    lines.append("### Old import paths that no longer work at head")
    if broken:
        grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
        for item in broken:
            module, _, name = item.statement[len("from ") :].partition(" import ")
            grouped[(module, item.outcome)].append(name)
        for (module, outcome), names in sorted(grouped.items()):
            lines.append(f"- from {module} import <{len(names)} names>: {outcome} at head ({', '.join(sorted(names))})")
    else:
        lines.append("- none")
    lines.append("\n### Moved (same name, new module)")
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for move in diff.moved:
        groups[(old.symbols[move.old].module, new.symbols[move.new].module)].append(old.symbols[move.old].name)
    lines += [f"- {a} -> {b}: {', '.join(sorted(names))}" for (a, b), names in sorted(groups.items())] or ["- none"]
    lines.append("\n### Added public symbols")
    for qualname in diff.added:
        symbol = new.symbols[qualname]
        methods = f" methods: {', '.join(symbol.methods[:8])}" if symbol.methods else ""
        deprecated = " [deprecated]" if symbol.deprecated else ""
        lines.append(f"- [{symbol.kind}] {qualname}{symbol.signature()}{deprecated}{methods}")
        if symbol.doc and caps.doc:
            lines.append(f"    {_clip(symbol.doc, caps.doc)}")
    if not diff.added:
        lines.append("- none")
    lines.append("\n### Removed public symbols (not moved)")
    lines += [f"- {qualname}" for qualname in diff.removed] or ["- none"]
    lines.append("\n### Signature changes of existing public symbols")
    for change in diff.signature_changes:
        where = change.new if change.old == change.new else f"{change.old} -> {change.new}"
        lines.append(f"- {where}: {_param_diff_text(change.diff)}")
    if not diff.signature_changes:
        lines.append("- none")
    lines.append("\n### Existing public symbols whose code or docstring changed")
    for item in diff.implementation_changes:
        what = "code" if item.code_changed else "docstring only"
        where = item.new if item.old == item.new else f"{item.old} -> {item.new}"
        lines.append(f"- {where} ({what})")
        lines += [f"    {_clip(text, 160)}" for text in item.diff_lines[: caps.diff_lines]]
    if not diff.implementation_changes:
        lines.append("- none")
    if diff.private_changed:
        lines.append(f"\nPrivate helpers with changed code: {', '.join(diff.private_changed[:30])}")
    if diff.deprecated_now:
        lines.append(f"Deprecated at head (warn on use): {', '.join(diff.deprecated_now)}")
    still = sorted(q for q, s in new.symbols.items() if s.deprecated and q in old.symbols and old.symbols[q].deprecated)
    if still:
        lines.append(f"Deprecated before and still shipped: {', '.join(still)}")
    return "\n".join(lines)


def _section_changes(analysis: Analysis, caps: Caps) -> str:
    lines: list[str] = []
    for change in analysis.changes:
        refs = " ".join(f"#{number}" for number in change.numbers) or change.sha
        header = f"- {refs} [{change.relevance}: {change.reason}] {change.title}"
        lines.append(header)
        show_body = change.relevance == "user" or (change.relevance == "maintainer" and caps.maintainer_bodies)
        if show_body and caps.body:
            body = clean_body(change.body, caps.body)
            lines += [f"    {text}" for text in body.splitlines()]
        lines += [f"    (!) {claim}" for claim in change.stale_claims]
    return "\n".join(lines)


def render(analysis: Analysis, caps: Caps) -> dict[str, str]:
    """Render every section of the pack (name -> text) under the given caps."""
    api_title = "PUBLIC API CHANGES (net result between base and head, computed from the code; most reliable)"
    pr_title = (
        "PULL REQUESTS, oldest first (intent and wording; may describe intermediate states, (!) = contradicts head)"
    )
    must_title = "MUST-MENTION FACTS (computed from the code; each line has to appear in the notes, in its section)"
    packaging = "\n".join(f"- {line}" for line in analysis.packaging) or "- no change"
    workflows = "\n".join(f"- {line}" for line in analysis.workflows) or "- no change"
    new_paths = "\n".join(f"- {line}" for line in analysis.new_paths) or "- none"
    return {
        must_title: _section_must_mention(analysis),
        "RANGE": _section_range(analysis),
        api_title: _section_api(analysis, caps),
        "SUPPORT MATRIX AND DEPENDENCIES (pyproject.toml)": packaging,
        "CI AND TOOLING (workflow files)": workflows,
        "NEW TOP-LEVEL PATHS": new_paths,
        pr_title: _section_changes(analysis, caps),
        "PREVIOUS CHANGELOG SECTION (style example)": analysis.previous_changelog or "(none)",
    }


def build_pack(analysis: Analysis, budget_tokens: int = DEFAULT_BUDGET_TOKENS) -> tuple[str, dict]:
    """Render the pack with the largest caps that fit ``budget_tokens``; return ``(text, info)``."""
    steps = CAP_STEPS if budget_tokens >= RICH_CAPS_MIN_BUDGET_TOKENS else CAP_STEPS[RICH_CAP_STEPS:]
    sections: dict[str, str] = {}
    used = steps[-1]
    text = ""
    for caps in steps:
        sections = render(analysis, caps)
        text = _assemble(analysis, sections)
        used = caps
        if estimate_tokens(text) <= budget_tokens:
            break
    info = {
        "tokens": estimate_tokens(text),
        "budget": budget_tokens,
        "fits": estimate_tokens(text) <= budget_tokens,
        "caps": asdict(used),
        "reduced": used is not steps[0],
        "section_tokens": {name.split(" (")[0]: estimate_tokens(body) for name, body in sections.items()},
    }
    return text, info


def _assemble(analysis: Analysis, sections: dict[str, str]) -> str:
    parts = [f'<release_context base="{analysis.base}" head="{analysis.head_sha}">']
    for index, (name, body) in enumerate(sections.items(), start=1):
        parts.append(f"\n## {index}. {name}\n{body}")
    parts.append("\n</release_context>")
    return "\n".join(parts)


def facts_for_verification(analysis: Analysis) -> dict:
    """Machine-readable facts used to verify what a model wrote (every name must exist at head)."""
    diff = analysis.api_diff
    return {
        "base": analysis.base,
        "head": analysis.head,
        "package": analysis.package,
        "public_symbols": {
            qualname: {"kind": symbol.kind, "module": symbol.module, "params": [param.name for param in symbol.params]}
            for qualname, symbol in sorted(analysis.api_new.symbols.items())
        },
        "added": diff.added,
        "removed": diff.removed,
        "moved": [asdict(move) for move in diff.moved],
        "signature_changes": [asdict(change) for change in diff.signature_changes],
        "legacy_imports": [asdict(item) for item in diff.legacy_imports],
        "implementation_changes": [
            {"old": item.old, "new": item.new, "code_changed": item.code_changed}
            for item in diff.implementation_changes
        ],
        "packaging": analysis.packaging,
        "workflows": analysis.workflows,
        "new_paths": analysis.new_paths,
        "must_mention": [asdict(item) for item in analysis.requirements],
        "pull_requests": [
            {
                "sha": change.sha,
                "numbers": change.numbers,
                "title": change.title,
                "relevance": change.relevance,
                "reason": change.reason,
                "categories": change.categories,
                "stale_claims": change.stale_claims,
            }
            for change in analysis.changes
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser."""
    parser = argparse.ArgumentParser(description="Extract the release-notes context pack of a git range.")
    parser.add_argument("--repo", type=Path, default=Path("."), help="repository root")
    parser.add_argument("--base", help="previous release ref (default: newest X.Y.Z tag)")
    parser.add_argument("--head", default="HEAD", help="ref of the release")
    parser.add_argument("--package", default="ds_utils", help="importable package directory to analyze")
    parser.add_argument("--budget-tokens", type=int, default=DEFAULT_BUDGET_TOKENS, help="soft size limit of the pack")
    parser.add_argument("--out-dir", type=Path, default=Path("release-context"), help="where to write the files")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Write ``context_pack.md`` and ``facts.json``; return a process exit code."""
    args = build_parser().parse_args(argv)
    repo = args.repo.resolve()
    try:
        base = args.base or latest_release_tag(repo)
        if not base:
            print("error: no release tag found, pass --base", file=sys.stderr)
            return 2
        analysis = analyze(repo, base, args.head, args.package)
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    text, info = build_pack(analysis, args.budget_tokens)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "context_pack.md").write_text(text, encoding="utf-8")
    (args.out_dir / "facts.json").write_text(json.dumps(facts_for_verification(analysis), indent=2), encoding="utf-8")
    (args.out_dir / "pack_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"context pack: ~{info['tokens']} tokens (budget {info['budget']}, fits={info['fits']}) -> {args.out_dir}")
    for name, tokens in info["section_tokens"].items():
        print(f"  {tokens:6d}  {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
