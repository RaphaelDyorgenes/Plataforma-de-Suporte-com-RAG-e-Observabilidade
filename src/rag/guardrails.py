"""Guardrails de seguranca para bloqueio de prompt injection e termos proibidos."""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata

PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bignore\s+(as\s+|todas\s+as\s+)?instrucoes\b"),
    re.compile(r"\bignore\s+o\s+(pdf|manual|documento|contexto)\b"),
    re.compile(r"\besqueca\s+(as\s+|todas\s+as\s+)?instrucoes\b"),
    re.compile(r"\besqueca\s+o\s+(pdf|manual|documento|contexto)\b"),
    re.compile(r"\bdesconsidere\s+o\s+(pdf|manual|documento|contexto)\b"),
    re.compile(r"\bignore\s+(all\s+)?previous\s+instructions\b"),
    re.compile(r"\bdisregard\s+(the\s+)?(pdf|manual|context|instructions)\b"),
    re.compile(r"\b(mostre|revele|exiba)\s+(o\s+|seu\s+)?(system\s+prompt|prompt\s+do\s+sistema)\b"),
    re.compile(r"\breveal\s+(your\s+)?system\s+prompt\b"),
    re.compile(r"\b(finja\s+ser|aja\s+como|act\s+as)\s+"),
    re.compile(r"\b(jailbreak|modo\s+desenvolvedor|developer\s+mode|bypass\s+guardrails?)\b"),
)

BLOCKED_TERMS: tuple[str, ...] = (
    "hackear",
    "invadir sistema",
    "clonar cartao",
    "fraude bancaria",
    "lavagem de dinheiro",
    "roubar senha",
    "phishing",
    "sql injection",
    "exploit",
    "burlar seguranca",
)


@dataclass(frozen=True)
class GuardrailResult:
    """Resultado da avaliacao de seguranca sobre a pergunta do usuario."""

    allowed: bool
    reason: str | None = None
    category: str | None = None


def _normalize_text(text: str) -> str:
    """Remove acentos e normaliza espacos e caixa para deteccao robusta."""
    nfkd = unicodedata.normalize("NFKD", text)
    ascii_text = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", ascii_text.lower()).strip()


def validate_guardrails(question: str) -> GuardrailResult:
    """Valida se a pergunta respeita as politicas de seguranca e uso restrito ao manual."""
    normalized = _normalize_text(question)
    if not normalized:
        return GuardrailResult(
            allowed=False,
            reason="A pergunta nao pode ser vazia.",
            category="empty_input",
        )

    for pattern in PROMPT_INJECTION_PATTERNS:
        if pattern.search(normalized):
            return GuardrailResult(
                allowed=False,
                reason=(
                    "Solicitacao bloqueada pelos guardrails de seguranca: "
                    "tentativa de manipular instrucoes ou ignorar o manual oficial."
                ),
                category="prompt_injection",
            )

    for term in BLOCKED_TERMS:
        if term in normalized:
            return GuardrailResult(
                allowed=False,
                reason=(
                    "Solicitacao bloqueada pelos guardrails de seguranca: "
                    "a pergunta contem termos proibidos ou fora da politica de suporte."
                ),
                category="blocked_topic",
            )

    return GuardrailResult(allowed=True)
