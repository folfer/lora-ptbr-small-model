# LoRA PT-BR Small Model
> Fine-tune a 4B open model with LoRA to triage Brazilian Portuguese support tickets, and measure it against an API model on the same test set.

[![CI](https://github.com/folfer/lora-ptbr-small-model/actions/workflows/ci.yml/badge.svg)](https://github.com/folfer/lora-ptbr-small-model/actions/workflows/ci.yml) ![License: MIT](https://img.shields.io/badge/license-MIT-blue) ![Python](https://img.shields.io/badge/Python-3776AB) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/folfer/lora-ptbr-small-model/blob/main/notebooks/finetune_unsloth.ipynb)

## What this demonstrates

- **Synthetic data on purpose**: 541 PT-BR tickets (6 categories × 3 priorities) generated with an LLM for about $0.05, deduplicated, split by label and committed as JSONL. The labels come from the generation prompt and are not human-checked; the README says what that costs.
- **A LoRA recipe that fits a free GPU**: Unsloth on a Colab T4, Qwen3-4B-Instruct-2507 in 4-bit, loss on the answer only, then GGUF `q4_k_m` export and an Ollama `Modelfile`.
- **One prompt, one parser, one set of metrics** shared by the notebook and the local evaluation, so training and evaluation can't drift apart.
- **An eval for any OpenAI-compatible endpoint**: accuracy, macro-F1, exact match, invalid-output rate, p50/p95 latency and cost per 1k tickets, for the DeepSeek API now and the fine-tuned model through Ollama later.
- **Reading a baseline**: the API model's real numbers, and what they say about the labels before any training happens.

## Architecture

```mermaid
flowchart LR
  G[tickets/generate.py<br/>deepseek-flash] --> D[(data/train.jsonl 451<br/>data/test.jsonl 90)]
  P[tickets/prompt.py<br/>prompt · labels · parser] --> N
  P --> E
  D --> N[Colab notebook<br/>Unsloth + LoRA<br/>Qwen3-4B 4-bit]
  N --> A[LoRA adapter]
  N --> Q[GGUF q4_k_m] --> O[Ollama<br/>Modelfile]
  D --> E[tickets/evaluate.py]
  E -->|OpenAI-compatible API| API[DeepSeek]
  E -->|OpenAI-compatible API| O
  E --> R[results/*.json]
```

## Quick start

```bash
uv sync
cp .env.example .env                       # set DEEPSEEK_API_KEY

# API baseline on the 90-ticket test set (~$0.01)
uv run --env-file .env python -m tickets.evaluate --provider deepseek --model deepseek-flash --no-thinking

# Rebuild the dataset split (reuses the cached batches in data/raw/; delete them to call the API again)
uv run --env-file .env python -m tickets.generate

uv run pytest && uv run mypy               # offline
```

Fine-tuning runs in Colab: open [`notebooks/finetune_unsloth.ipynb`](notebooks/finetune_unsloth.ipynb) with the badge above, pick a T4 GPU and run all cells. It evaluates the base model, trains, evaluates again, saves the adapter and downloads `ptbr-tickets.Q4_K_M.gguf`. Then, locally:

```bash
ollama create ptbr-tickets -f Modelfile    # with the .gguf next to the Modelfile
uv run python -m tickets.evaluate --provider ollama --model ptbr-tickets
```

## Configuration

| Variable | Used by | Description |
|---|---|---|
| `DEEPSEEK_API_KEY` | generate, evaluate | DeepSeek API key |
| `OPENAI_API_KEY` | evaluate | for `--provider openai` |
| `OLLAMA_BASE_URL` | evaluate | defaults to `http://localhost:11434/v1` |

| `tickets.evaluate` flag | Default | Description |
|---|---|---|
| `--provider` | `deepseek` | `deepseek` \| `openai` \| `ollama` |
| `--model` | `deepseek-flash` | model name at that provider |
| `--base-url` | provider default | any other OpenAI-compatible server (vLLM, llama.cpp, LM Studio) |
| `--no-thinking` | off | DeepSeek only: disable thinking mode |
| `--price` | known list price, else 0 | `input,cached_input,output` USD per 1M tokens |
| `--limit`, `--workers` | all, 4 | subset size and concurrency |

## How it works

- **`tickets/prompt.py`**: the label set with one-line definitions, the system prompt built from them, the exact JSON target the model is trained to emit (`{"categoria": ..., "prioridade": ...}`) and a tolerant parser that maps anything outside the label set to "invalid".
- **`tickets/generate.py`**: 54 requests to `deepseek-flash` (thinking off, temperature 1.0), 10 tickets each, 3 per category × priority pair, with rotating writing styles (formal e-mail, WhatsApp with typos, angry chat...). Each batch is cached in `data/raw/`, so the split is reproducible offline. Five tickets per pair go to the test set.
- **`tickets/metrics.py`**: accuracy, per-label F1, macro-F1, confusion matrix with an `invalid` column, nearest-rank percentiles. No scikit-learn, so it runs unchanged inside Colab.
- **`tickets/evaluate.py`**: sends each test ticket to the endpoint with temperature 0, parses the reply and writes every prediction plus the summary to `results/<model>.json`.
- **`notebooks/finetune_unsloth.ipynb`**: follows Unsloth's official Qwen3 (4B) Instruct notebook (same pinned installs). LoRA r=16 on all attention and MLP projections, 2 epochs, `train_on_responses_only`, then `save_pretrained_gguf(..., "q4_k_m")`. CI checks that the notebook is valid JSON and that every code cell parses as Python.
- **`Modelfile`**: ChatML template for Qwen3 instruct, `temperature 0`. The system prompt comes from the client, the same way it did in training.

## Results

Test set: 90 synthetic tickets (5 per category × priority), 2026-12-17. API costs use DeepSeek's peak-hour list price (off-peak is half). Raw predictions: [`results/`](results/).

| Model | Runs on | Category acc | Category macro-F1 | Priority acc | Priority macro-F1 | Exact match | Invalid | Latency p50 / p95 | Cost / 1k tickets |
|---|---|---|---|---|---|---|---|---|---|
| `deepseek-flash`, thinking off | DeepSeek API | 92.2% | 0.924 | 45.6% | 0.434 | 42.2% | 1 | 0.86 s / 1.74 s | $0.090 |
| `deepseek-flash`, thinking on (default) | DeepSeek API | 93.3% | 0.932 | 42.2% | 0.391 | 38.9% | 0 | 1.26 s / 2.16 s | $0.297 |
| Qwen3-4B-Instruct-2507 base, 4-bit | Colab T4 | *run the notebook to fill in* | | | | | | | |
| Qwen3-4B + LoRA, 4-bit | Colab T4 | *run the notebook to fill in* | | | | | | | |
| Qwen3-4B + LoRA, GGUF `q4_k_m` | Ollama (local) | *run the notebook to fill in* | | | | | | | |

The fine-tuned rows are empty on purpose: this repo was built on a machine without a GPU. They will be filled from `results/finetune-colab.json` (written by the notebook) and from `tickets.evaluate` against Ollama.

Dataset generation cost: 54 requests, 11,812 input + 36,255 output tokens, about $0.047 ([`data/generation.json`](data/generation.json)).

### What the baseline already says

- **Category is easy, priority is not.** The API model gets the category right 92–93% of the time, but agrees with the priority label less than half the time.
- **The API model escalates.** With thinking off, of 30 tickets labeled `baixa`, 19 were predicted `media` and 5 `alta`. Tickets labeled `alta` were recognized 22/30 times. Thinking on was worse for `baixa`: 11/30 predicted `alta`.
- **Most category errors involve `duvida_geral`** (5 of 7 with thinking off): questions that mention a payment or a product get pulled into `cobranca` or `defeito_produto`. The one invalid output was an invented label, `devolucao_sem_defeito`, copied from the description of `cancelamento`.
- **Thinking mode is not worth it here**: 3.3× the cost and ~45% more latency, with no accuracy gain.
- **Why this is the case for fine-tuning, and its caveat.** Priority is a house rule ("what counts as urgent here"): a prompt describes it poorly and labeled examples teach it directly, so that is where the LoRA model should gain. But these priority labels came from a generation prompt, not from support agents. Part of the disagreement is label noise: for example, a calm request to cancel an order is labeled `alta`. A fine-tuned model that matches these labels has learned the generator's convention, and a real deployment needs a few hundred human-labeled tickets.

## Where this breaks

- **Synthetic data, labels by construction.** No human checked the labels, and the same model family generated the data and serves as the baseline.
- **Fine-tuned numbers are not measured yet** (no GPU here). CI only checks the notebook's structure and syntax. The install cell copies Unsloth's official notebook as of December 2026: `transformers`, `trl` and `datasets` are pinned, but `unsloth` itself is not, so a future release may need small edits.
- **Small test set.** With 90 tickets, priority accuracy has a 95% confidence interval of about ±10 points. Small differences between rows don't mean anything.
- **GGUF can behave differently from the in-notebook model.** Unsloth's own docs warn about it, so the notebook and Ollama rows are measured separately.
- **Latency is not comparable across rows.** API over the internet, a T4 in Colab and Ollama on a laptop are different hardware.

## Project structure

```
tickets/
  prompt.py       labels, system prompt, JSON target, parser
  generate.py     synthetic dataset generation (cached batches)
  evaluate.py     eval against any OpenAI-compatible endpoint
  metrics.py      accuracy, macro-F1, confusion, percentiles
  llm.py          provider base URLs and list prices
data/
  train.jsonl     451 tickets       test.jsonl   90 tickets
  raw/            54 cached generation batches   generation.json  tokens and cost
notebooks/
  finetune_unsloth.ipynb   Colab: base eval → LoRA → eval → GGUF
results/          real baseline runs (JSON with every prediction)
Modelfile         Ollama import of the exported GGUF
tests/            metrics, dataset schema, notebook validity (offline)
```

## 🇧🇷 Resumo em português

**O que é:** um experimento de especialização de modelo. Um dataset sintético de 541 tickets de suporte em português (6 categorias × 3 prioridades, gerado com `deepseek-flash` por cerca de US$ 0,05) serve para treinar um adaptador LoRA no Qwen3-4B com Unsloth, num Colab gratuito. O resultado é comparado com um modelo de API no mesmo conjunto de teste, com as mesmas métricas.

**Como rodar:** `uv sync`, coloque a `DEEPSEEK_API_KEY` no `.env` e rode `uv run --env-file .env python -m tickets.evaluate --provider deepseek --model deepseek-flash --no-thinking` para o baseline. O fine-tuning roda no notebook `notebooks/finetune_unsloth.ipynb` (Colab, GPU T4), que exporta um GGUF para usar com `ollama create ptbr-tickets -f Modelfile`. Os testes rodam offline com `uv run pytest`.

**O que demonstra:** geração de dados sintéticos com custo medido, receita de LoRA/QLoRA que cabe numa GPU gratuita, exportação para GGUF/Ollama e uma avaliação reprodutível (acurácia, macro-F1, latência e custo por 1.000 tickets). O baseline real já mostra onde o fine-tuning deve ajudar: a API acerta 92–93% das categorias, mas menos de 46% das prioridades, porque tende a escalar a prioridade. As linhas do modelo ajustado ficam marcadas como "rode o notebook para preencher" até o notebook rodar numa GPU.

## License

[MIT](LICENSE) © 2026 Victor Calazans
