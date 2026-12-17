import json
from collections import Counter
from pathlib import Path

import pytest

from tickets.prompt import CATEGORIES, PRIORITIES

DATA = Path(__file__).resolve().parent.parent / "data"


def load(name: str) -> list[dict[str, str]]:
    return [json.loads(line) for line in (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("name", ["train", "test"])
def test_schema(name: str) -> None:
    rows = load(name)
    assert rows, f"{name}.jsonl is empty"
    for row in rows:
        assert set(row) == {"id", "texto", "categoria", "prioridade"}
        assert row["categoria"] in CATEGORIES
        assert row["prioridade"] in PRIORITIES
        assert 10 <= len(row["texto"]) <= 1500
    assert len({r["id"] for r in rows}) == len(rows)


def test_sizes_and_balance() -> None:
    train, test = load("train"), load("test")
    assert 300 <= len(train) <= 500
    assert 60 <= len(test) <= 100
    # every (category, priority) pair appears in both splits
    pairs = {(c, p) for c in CATEGORIES for p in PRIORITIES}
    assert set(Counter((r["categoria"], r["prioridade"]) for r in test)) == pairs
    assert set(Counter((r["categoria"], r["prioridade"]) for r in train)) == pairs


def test_no_leakage_between_splits() -> None:
    norm = lambda s: " ".join(s.lower().split())  # noqa: E731
    train = {norm(r["texto"]) for r in load("train")}
    assert not train & {norm(r["texto"]) for r in load("test")}
