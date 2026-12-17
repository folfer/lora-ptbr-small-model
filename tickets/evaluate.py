"""Runs the test set against any OpenAI-compatible endpoint and reports accuracy, macro-F1, latency and cost.

Examples:
  uv run python -m tickets.evaluate --provider deepseek --model deepseek-flash --no-thinking
  uv run python -m tickets.evaluate --provider ollama --model ptbr-tickets      # after the notebook
"""

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tickets.llm import PRICES, PROVIDERS, client, cost_usd
from tickets.metrics import accuracy, confusion, macro_f1, percentile
from tickets.prompt import CATEGORIES, PRIORITIES, build_messages, parse_label

ROOT = Path(__file__).resolve().parent.parent

# A laptop that suspends mid-run (lid closed) would show up as fake latency. A watchdog thread records
# wall-clock gaps between 1 s ticks; requests that overlap one are re-run.
SUSPENDS: list[tuple[float, float]] = []


def _watchdog() -> None:
    last = time.time()
    while True:
        time.sleep(1)
        now = time.time()
        if now - last > 10:
            SUSPENDS.append((last, now))
        last = now


def overlaps_suspend(start: float, end: float) -> bool:
    return any(s < end and e > start for s, e in SUSPENDS)


def load(path: Path) -> list[dict[str, str]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(rows: list[dict[str, str]], preds: list[dict[str, Any]], price: tuple[float, float, float]) -> dict[str, Any]:
    gold_c = [r["categoria"] for r in rows]
    gold_p = [r["prioridade"] for r in rows]
    pred_c = [p["categoria"] for p in preds]
    pred_p = [p["prioridade"] for p in preds]
    latencies = [p["latency_s"] for p in preds]
    cost = sum(cost_usd(price, p["prompt_tokens"], p["cached_tokens"], p["completion_tokens"]) for p in preds)
    return {
        "n": len(rows),
        "categoria_accuracy": accuracy(gold_c, pred_c),
        "categoria_macro_f1": macro_f1(gold_c, pred_c, list(CATEGORIES)),
        "prioridade_accuracy": accuracy(gold_p, pred_p),
        "prioridade_macro_f1": macro_f1(gold_p, pred_p, list(PRIORITIES)),
        "exact_match": sum(c == gc and p == gp for c, gc, p, gp in zip(pred_c, gold_c, pred_p, gold_p, strict=True)) / len(rows),
        "invalid_outputs": sum(c is None or p is None for c, p in zip(pred_c, pred_p, strict=True)),
        "latency_p50_s": percentile(latencies, 50),
        "latency_p95_s": percentile(latencies, 95),
        "cost_usd": cost,
        "cost_per_1k_tickets_usd": cost / len(rows) * 1000,
        "confusion_categoria": confusion(gold_c, pred_c, list(CATEGORIES)),
        "confusion_prioridade": confusion(gold_p, pred_p, list(PRIORITIES)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=list(PROVIDERS), default="deepseek")
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--base-url", help="override the provider URL (any OpenAI-compatible server)")
    ap.add_argument("--no-thinking", action="store_true", help="DeepSeek only: disable thinking mode")
    ap.add_argument("--price", help="USD per 1M tokens as input,cached_input,output (default: known list price or 0)")
    ap.add_argument("--limit", type=int, help="evaluate only the first N tickets")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "test.jsonl")
    ap.add_argument("--out", type=Path, help="results JSON (default: results/<model>.json)")
    args = ap.parse_args()

    if args.price:
        a, b, c = (float(x) for x in args.price.split(","))
        price = (a, b, c)
    else:
        price = PRICES.get(args.model, (0.0, 0.0, 0.0))
    rows = load(args.data)[: args.limit]
    llm = client(args.provider, args.base_url)
    extra = {"thinking": {"type": "disabled"}} if args.no_thinking else None

    def classify(row: dict[str, str]) -> dict[str, Any]:
        for _attempt in range(3):
            t0 = time.time()
            resp = llm.chat.completions.create(
                model=args.model, messages=build_messages(row["texto"]), temperature=0, extra_body=extra  # type: ignore[arg-type]
            )
            latency = time.time() - t0
            if not overlaps_suspend(t0, t0 + latency):
                break
        text = resp.choices[0].message.content or ""
        cat, pri = parse_label(text)
        u: Any = resp.usage
        return {
            "id": row["id"], "categoria": cat, "prioridade": pri, "raw": text, "latency_s": latency,
            "prompt_tokens": u.prompt_tokens if u else 0,
            "cached_tokens": (getattr(u, "prompt_cache_hit_tokens", 0) or 0) if u else 0,
            "completion_tokens": u.completion_tokens if u else 0,
        }

    threading.Thread(target=_watchdog, daemon=True).start()
    with ThreadPoolExecutor(args.workers) as pool:
        preds = list(pool.map(classify, rows))

    label = f"{args.model}{' (no thinking)' if args.no_thinking else ''}"
    summary = summarize(rows, preds, price)
    out = args.out or ROOT / "results" / f"{args.model.replace('/', '_')}{'-no-thinking' if args.no_thinking else ''}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "date": datetime.now(UTC).isoformat(timespec="seconds"), "provider": args.provider, "model": label,
        "price_usd_per_mtok": price, "summary": summary, "predictions": preds,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    s = summary
    print("| Model | Category acc | Category macro-F1 | Priority acc | Priority macro-F1 | Exact match | Invalid | p50 / p95 latency | Cost / 1k tickets |")
    print("|---|---|---|---|---|---|---|---|---|")
    print(
        f"| {label} | {s['categoria_accuracy']:.1%} | {s['categoria_macro_f1']:.3f} | {s['prioridade_accuracy']:.1%} | "
        f"{s['prioridade_macro_f1']:.3f} | {s['exact_match']:.1%} | {s['invalid_outputs']} | "
        f"{s['latency_p50_s']:.2f}s / {s['latency_p95_s']:.2f}s | ${s['cost_per_1k_tickets_usd']:.4f} |"
    )
    print(f"\nWrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")


if __name__ == "__main__":
    main()
