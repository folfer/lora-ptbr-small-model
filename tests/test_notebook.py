"""The notebook only runs on a GPU, so CI checks that it is well-formed and that every code cell is valid Python."""

import ast
import json
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parent.parent / "notebooks" / "finetune_unsloth.ipynb"


def code_cells() -> list[str]:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def strip_ipython(src: str) -> str:
    """Drops IPython-only lines (%magics, !shell) and keeps indentation valid with `pass`."""
    lines = []
    for line in src.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("%", "!")):
            lines.append(line[: len(line) - len(stripped)] + "pass")
        else:
            lines.append(line)
    return "\n".join(lines)


def test_code_cells_parse() -> None:
    cells = code_cells()
    assert len(cells) >= 8
    for i, src in enumerate(cells):
        try:
            ast.parse(strip_ipython(src))
        except SyntaxError as e:  # pragma: no cover - message helps when it fails
            raise AssertionError(f"code cell {i} is not valid Python: {e}\n{src}") from e


def test_notebook_uses_shared_prompt_and_exports_gguf() -> None:
    src = "\n".join(code_cells())
    assert "from tickets.prompt import" in src  # same prompt as the local eval
    assert "train_on_responses_only" in src
    assert 'quantization_method="q4_k_m"' in src
