"""Generates the synthetic labeled dataset with an LLM.

Usage: uv run python -m tickets.generate   (needs DEEPSEEK_API_KEY; costs a few cents)

Labels come from construction (we ask for category X and priority Y), not from human annotation.
Each batch is cached in data/raw/, so an interrupted run resumes where it stopped.
"""

import json
import random
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from typing import Any

from tickets.llm import PRICES, client, cost_usd
from tickets.prompt import CATEGORIES, PRIORITIES

MODEL = "deepseek-flash"
PER_REQUEST = 10
REQUESTS_PER_LABEL = 3
TEST_PER_LABEL = 5
SEED = 42
DATA = Path(__file__).resolve().parent.parent / "data"
RAW = DATA / "raw"

STYLES = [
    "e-mail formal",
    "WhatsApp curto, com erros de digitação e sem acento",
    "chat irritado, com trechos em MAIÚSCULAS",
    "cliente mais velho, frases longas e educadas",
    "lojista objetivo, com número de pedido",
    "informal, com gírias",
    "mensagem que mistura um elogio com o problema",
]

GEN_PROMPT = """Gere {n} tickets de suporte DIFERENTES entre si, escritos por clientes de um e-commerce brasileiro.
Categoria: {cat} ({cat_desc}).
Prioridade: {pri} ({pri_desc}).
Varie produto, situação e tamanho (1 a 4 frases). Estilos a usar: {styles}.
Não cite o nome da categoria nem da prioridade. Use nomes e números de pedido fictícios.
Responda em JSON: {{"tickets": ["...", "..."]}}"""


def batch(cat: str, pri: str, k: int) -> dict[str, Any]:
    """One generation request, cached on disk."""
    path = RAW / f"{cat}-{pri}-{k}.json"
    if path.exists():
        cached: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return cached
    rng = random.Random(f"{SEED}-{cat}-{pri}-{k}")
    prompt = GEN_PROMPT.format(
        n=PER_REQUEST, cat=cat, cat_desc=CATEGORIES[cat], pri=pri, pri_desc=PRIORITIES[pri],
        styles="; ".join(rng.sample(STYLES, 4)),
    )
    resp = client("deepseek").chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=1.0,
        extra_body={"thinking": {"type": "disabled"}},
    )
    tickets = json.loads(resp.choices[0].message.content or "{}").get("tickets", [])
    u: Any = resp.usage
    result = {
        "categoria": cat,
        "prioridade": pri,
        "tickets": [t.strip() for t in tickets if isinstance(t, str) and t.strip()],
        "usage": {
            "prompt": u.prompt_tokens,
            "cached": getattr(u, "prompt_cache_hit_tokens", 0) or 0,
            "completion": u.completion_tokens,
        },
    }
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return result


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    jobs = [(c, p, k) for c, p in product(CATEGORIES, PRIORITIES) for k in range(REQUESTS_PER_LABEL)]
    with ThreadPoolExecutor(6) as pool:
        batches = list(pool.map(lambda j: batch(*j), jobs))

    seen: set[str] = set()
    by_label: dict[tuple[str, str], list[str]] = {}
    for b in batches:
        for t in b["tickets"]:
            key = " ".join(t.lower().split())
            if key not in seen:
                seen.add(key)
                by_label.setdefault((b["categoria"], b["prioridade"]), []).append(t)

    rng = random.Random(SEED)
    train: list[dict[str, str]] = []
    test: list[dict[str, str]] = []
    for (cat, pri), texts in sorted(by_label.items()):
        rng.shuffle(texts)
        rows = [{"texto": t, "categoria": cat, "prioridade": pri} for t in texts]
        test += rows[:TEST_PER_LABEL]
        train += rows[TEST_PER_LABEL:]
    for name, rows in (("train", train), ("test", test)):
        rng.shuffle(rows)
        with open(DATA / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for i, row in enumerate(rows):
                f.write(json.dumps({"id": f"{name}-{i:04d}", **row}, ensure_ascii=False) + "\n")

    tokens = {k: sum(b["usage"][k] for b in batches) for k in ("prompt", "cached", "completion")}
    meta = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": f"{MODEL} (thinking disabled, temperature 1.0)",
        "requests": len(jobs),
        "tokens": tokens,
        "estimated_cost_usd": round(cost_usd(PRICES[MODEL], tokens["prompt"], tokens["cached"], tokens["completion"]), 4),
        "duplicates_removed": sum(len(b["tickets"]) for b in batches) - len(seen),
        "train": len(train),
        "test": len(test),
    }
    (DATA / "generation.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
