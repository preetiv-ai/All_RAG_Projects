"""Turn a Python repository into searchable chunks, one per function, method or class.

Ordinary RAG splits text every N characters. That cuts functions in half and
loses the name of the class a method belongs to. Here Python's own parser (ast)
finds the boundaries, so each chunk is one complete unit of code with its name,
file, line numbers, docstring, and links to the code it calls.
"""

from __future__ import annotations

import ast
import builtins
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

FUNC = (ast.FunctionDef, ast.AsyncFunctionDef)

# Method names that dicts, lists, strings and files also have. A call such as
# `x.get()` says nothing about which class x is, so these are never linked.
AMBIGUOUS = {
    name
    for typ in (dict, list, str, bytes, set, tuple, object)
    for name in dir(typ)
} | {"read", "write", "close", "open", "run", "send", "set", "invoke", "main"}


@dataclass
class Chunk:
    id: str  # "src/flask/app.py::Flask.wsgi_app"
    kind: str  # function | method | class | module
    name: str
    qualname: str
    path: str
    start: int
    end: int
    signature: str
    doc: str
    code: str
    calls: list[str] = field(default_factory=list)  # ids of chunks this one calls
    callers: list[str] = field(default_factory=list)  # ids of chunks that call it
    raises: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _is_overload(node: ast.AST) -> bool:
    return any(ast.unparse(d).split(".")[-1] == "overload" for d in node.decorator_list)


def _first_line(node: ast.AST) -> int:
    """Decorators sit above the `def` line but belong to the function."""
    return min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])


def _signature(node: ast.AST) -> str:
    if isinstance(node, ast.ClassDef):
        bases = ", ".join(ast.unparse(b) for b in node.bases)
        return f"class {node.name}({bases})" if bases else f"class {node.name}"
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    returns = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    return f"{prefix} {node.name}({ast.unparse(node.args)}){returns}"


def _raises(node: ast.AST) -> list[str]:
    found = []
    for n in ast.walk(node):
        if isinstance(n, ast.Raise) and n.exc is not None:
            exc = n.exc.func if isinstance(n.exc, ast.Call) else n.exc
            name = ast.unparse(exc)
            if name[:1].isupper() or "." in name:
                found.append(name.split(".")[-1])
    return sorted(set(found))


def _call_targets(node: ast.AST) -> list[tuple[str, str]]:
    """Every call in the node as (receiver, name): self.foo() -> ("self", "foo")."""
    out = []
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            if isinstance(n.func, ast.Name):
                out.append(("", n.func.id))
            elif isinstance(n.func, ast.Attribute):
                recv = n.func.value
                if isinstance(recv, ast.Call) and ast.unparse(recv.func) == "super":
                    out.append(("super", n.func.attr))
                else:
                    out.append((ast.unparse(recv), n.func.attr))
    return list(dict.fromkeys(out))


def chunk_file(path: Path, rel: str) -> tuple[list[Chunk], dict[str, list], dict[str, list[str]]]:
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines()
    tree = ast.parse(source)
    chunks: list[Chunk] = []
    calls: dict[str, list] = {}
    bases: dict[str, list[str]] = {}
    seen: set[str] = set()
    # "from .blueprints import Blueprint as SansioBlueprint" -> the real name
    alias = {
        a.asname: a.name
        for n in tree.body if isinstance(n, ast.ImportFrom)
        for a in n.names if a.asname
    }

    def text(a: int, b: int) -> str:
        return "\n".join(lines[a - 1 : b])

    def add(node, kind: str, qualname: str, code: str, end: int | None = None) -> str:
        cid = f"{rel}::{qualname}"
        if cid in seen:  # property setters, or a name defined twice under if/else
            cid += f"@{node.lineno}"
        seen.add(cid)
        chunks.append(
            Chunk(
                id=cid, kind=kind, name=node.name, qualname=qualname, path=rel,
                start=_first_line(node), end=end or node.end_lineno,
                signature=_signature(node), doc=ast.get_docstring(node) or "",
                code=code, raises=[] if kind == "class" else _raises(node),
            )
        )
        return cid

    def visit(body: list[ast.stmt], prefix: str = "") -> None:
        for node in body:
            if isinstance(node, FUNC):
                if _is_overload(node):
                    continue
                kind = "method" if prefix else "function"
                cid = add(node, kind, prefix + node.name, text(_first_line(node), node.end_lineno))
                calls[cid] = _call_targets(node)
            elif isinstance(node, ast.ClassDef):
                # A class chunk is an outline: header, docstring and attributes,
                # with one line for each method. Method bodies have own chunks.
                parts, cursor = [], _first_line(node)
                for child in node.body:
                    if isinstance(child, (*FUNC, ast.ClassDef)):
                        first = _first_line(child)
                        parts.append(text(cursor, first - 1))
                        if not (isinstance(child, FUNC) and _is_overload(child)):
                            parts.append(" " * child.col_offset + _signature(child) + ": ...")
                        cursor = child.end_lineno + 1
                parts.append(text(cursor, node.end_lineno))
                code = "\n".join(p.rstrip() for p in parts if p.strip())
                cid = add(node, "class", prefix + node.name, code)
                names = [ast.unparse(b).split("[")[0].split(".")[-1] for b in node.bases]
                bases[cid] = [alias.get(n, n) for n in names]
                visit(node.body, prefix + node.name + ".")
            elif isinstance(node, (ast.If, ast.Try)):
                visit(node.body, prefix)
                visit(node.orelse, prefix)

    visit(tree.body)

    # Everything at module level that is not a def, class or import.
    top = [
        n for n in tree.body
        if not isinstance(n, (*FUNC, ast.ClassDef, ast.Import, ast.ImportFrom, ast.If))
    ]
    code = "\n".join(text(n.lineno, n.end_lineno) for n in top)
    if len(code) > 80:
        chunks.append(
            Chunk(
                id=f"{rel}::<module>", kind="module", name=Path(rel).stem,
                qualname=Path(rel).stem, path=rel, start=top[0].lineno,
                end=top[-1].end_lineno, signature=f"module {rel}",
                doc=ast.get_docstring(tree) or "", code=code,
            )
        )
    return chunks, calls, bases


def _link(chunks: list[Chunk], calls: dict[str, list], bases: dict[str, list[str]]) -> None:
    """Fill in calls and callers.

    Python cannot be resolved perfectly without running it, so this only links a
    call when the target is clear. A missing link is better than a wrong one.
    """
    by_id = {c.id: c for c in chunks}
    by_name: dict[str, list[Chunk]] = defaultdict(list)
    classes: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        if c.kind in ("function", "method"):
            by_name[c.name].append(c)
        elif c.kind == "class":
            classes[c.name].append(c)

    def method_of(cls: Chunk, name: str, depth: int = 0, skip_self: bool = False) -> Chunk | None:
        if not skip_self:
            hit = by_id.get(f"{cls.path}::{cls.qualname}.{name}")
            if hit:
                return hit
        if depth < 6:
            for base in bases.get(cls.id, []):
                for parent in classes.get(base, []):
                    if parent.id != cls.id or skip_self:
                        hit = method_of(parent, name, depth + 1)
                        if hit:
                            return hit
        return None

    for cid, targets in calls.items():
        src = by_id[cid]
        owner = by_id.get(f"{src.path}::{src.qualname.rpartition('.')[0]}")
        for recv, name in targets:
            hit = None
            if recv in ("self", "cls") and owner:
                hit = method_of(owner, name)
            elif recv == "super" and owner:
                hit = method_of(owner, name, skip_self=True)
            elif recv == "":
                if not hasattr(builtins, name):
                    pool = [c for c in by_name[name] if c.kind == "function"] + classes[name]
                    local = [c for c in pool if c.path == src.path]
                    hit = local[0] if local else pool[0] if len(pool) == 1 else None
            elif name not in AMBIGUOUS and len(by_name[name]) == 1:
                hit = by_name[name][0]
            if hit and hit.id != cid and hit.id not in src.calls:
                src.calls.append(hit.id)
                hit.callers.append(cid)


def chunk_repo(root: str | Path, subdir: str = "") -> list[Chunk]:
    root = Path(root)
    chunks, calls, bases = [], {}, {}
    for path in sorted((root / subdir).rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        try:
            c, k, b = chunk_file(path, rel)
        except (SyntaxError, UnicodeDecodeError) as err:
            print(f"skipped {rel}: {err}")
            continue
        chunks += c
        calls.update(k)
        bases.update(b)
    _link(chunks, calls, bases)
    return chunks
