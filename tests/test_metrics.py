import pytest

from tickets.metrics import accuracy, confusion, f1_per_label, macro_f1, percentile
from tickets.prompt import parse_label, target


def test_accuracy_counts_invalid_as_wrong() -> None:
    assert accuracy(["a", "b", "a", "b"], ["a", "b", None, "a"]) == 0.5


def test_f1_matches_hand_computation() -> None:
    gold = ["a", "a", "b", "b", "c"]
    pred = ["a", "b", "b", "b", None]
    # a: tp1 fp0 fn1 -> 2/3 ; b: tp2 fp1 fn0 -> 4/5 ; c: tp0 fp0 fn1 -> 0
    scores = f1_per_label(gold, pred, ["a", "b", "c"])
    assert scores == pytest.approx({"a": 2 / 3, "b": 0.8, "c": 0.0})
    assert macro_f1(gold, pred, ["a", "b", "c"]) == pytest.approx((2 / 3 + 0.8) / 3)


def test_perfect_predictions() -> None:
    gold = ["x", "y", "y"]
    assert macro_f1(gold, gold, ["x", "y"]) == 1.0
    assert accuracy(gold, gold) == 1.0


def test_confusion_has_invalid_column() -> None:
    m = confusion(["a", "a", "b"], ["a", None, "a"], ["a", "b"])
    assert m == {"a": {"a": 1, "b": 0, "invalid": 1}, "b": {"a": 1, "b": 0, "invalid": 0}}


def test_percentile_nearest_rank() -> None:
    values = [float(v) for v in range(1, 11)]
    assert percentile(values, 50) == 5
    assert percentile(values, 95) == 10
    assert percentile([], 95) == 0


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('{"categoria": "entrega", "prioridade": "alta"}', ("entrega", "alta")),
        ('Claro! ```json\n{"categoria": "cobranca", "prioridade": "baixa"}\n```', ("cobranca", "baixa")),
        ('{"categoria": "frete", "prioridade": "alta"}', (None, "alta")),
        ("não sei", (None, None)),
        ("{quebrado", (None, None)),
    ],
)
def test_parse_label(reply: str, expected: tuple[str | None, str | None]) -> None:
    assert parse_label(reply) == expected


def test_target_round_trips() -> None:
    assert parse_label(target("acesso_conta", "media")) == ("acesso_conta", "media")
