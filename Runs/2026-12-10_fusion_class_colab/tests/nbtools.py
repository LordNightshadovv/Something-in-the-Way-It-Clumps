"""Stdlib-only helpers to read the notebook's cells (usable in the numpy-only torch environment as well)."""
import json
from pathlib import Path

RUN = Path(__file__).resolve().parent.parent
NOTEBOOK = RUN / "Week11_fusion_class.ipynb"


def load(path=NOTEBOOK) -> dict:
    return json.loads(Path(path).read_text())


def source(cell) -> str:
    return "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]


def code_cells(nb) -> list:
    return [source(c) for c in nb["cells"] if c["cell_type"] == "code"]


def markdown_cells(nb) -> list:
    return [source(c) for c in nb["cells"] if c["cell_type"] == "markdown"]


def defs_source(nb, tag: str) -> str:
    """The code cell whose first line is `# defs: <tag>`."""
    hits = [s for s in code_cells(nb) if s.startswith(f"# defs: {tag}\n")]
    assert len(hits) == 1, f"expected exactly one defs cell {tag!r}, found {len(hits)}"
    return hits[0]


def cell_containing(nb, needle: str) -> int:
    """Index (in nb['cells']) of the single code cell whose source contains ``needle``."""
    hits = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and needle in source(c)]
    assert len(hits) == 1, f"{needle!r} found in {len(hits)} cells"
    return hits[0]


def constant(nb, name: str):
    """Value of a top-level literal assignment ``name = dict(...)`` / ``[...]`` / ``{...}`` in the notebook's code cells (evaluated with builtins only)."""
    import ast

    found = []
    for src in code_cells(nb):
        if src.startswith("#@title"):
            continue
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], "id", None) == name:
                found.append(eval(compile(ast.Expression(node.value), "<const>", "eval"), {"__builtins__": {"dict": dict, "list": list}}))
    assert len(found) == 1, f"{name} assigned {len(found)} times"
    return found[0]
