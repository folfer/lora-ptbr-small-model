"""Label set and the single prompt format shared by data generation, fine-tuning and evaluation."""

import json
import re

CATEGORIES: dict[str, str] = {
    "cobranca": "cobrança indevida, boleto, fatura, pagamento não reconhecido, reembolso que não caiu",
    "entrega": "atraso, rastreio parado, pedido não chegou, endereço errado, extravio",
    "acesso_conta": "login, senha, conta bloqueada, verificação em duas etapas, e-mail de confirmação",
    "defeito_produto": "produto quebrado, com defeito, diferente do anunciado, garantia, troca por defeito",
    "cancelamento": "cancelar pedido ou assinatura, desistência, arrependimento, devolução sem defeito",
    "duvida_geral": "como funciona, prazos, formas de pagamento, nota fiscal, horário de atendimento",
}

PRIORITIES: dict[str, str] = {
    "baixa": "dúvida ou pedido sem impacto imediato para o cliente",
    "media": "problema real que atrapalha, mas tem contorno ou não é urgente",
    "alta": "cliente impedido de usar ou receber, dinheiro em jogo, prazo crítico ou ameaça de Procon/processo",
}

SYSTEM_PROMPT = (
    "Você faz a triagem de tickets de suporte de um e-commerce brasileiro.\n"
    "Categorias:\n"
    + "\n".join(f"- {k}: {v}" for k, v in CATEGORIES.items())
    + "\nPrioridades:\n"
    + "\n".join(f"- {k}: {v}" for k, v in PRIORITIES.items())
    + '\nResponda somente com JSON no formato {"categoria": "...", "prioridade": "..."}.'
)


def build_messages(ticket: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": ticket}]


def target(categoria: str, prioridade: str) -> str:
    """The exact assistant output the fine-tuned model learns to produce."""
    return json.dumps({"categoria": categoria, "prioridade": prioridade}, ensure_ascii=False)


def parse_label(text: str) -> tuple[str | None, str | None]:
    """Extracts (categoria, prioridade) from a model reply; None for anything outside the label set."""
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    if not isinstance(data, dict):
        return None, None
    cat, pri = data.get("categoria"), data.get("prioridade")
    return (cat if cat in CATEGORIES else None, pri if pri in PRIORITIES else None)
