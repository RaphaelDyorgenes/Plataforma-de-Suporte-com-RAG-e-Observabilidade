"""Sanitizacao de dados pessoais (LGPD / Privacy by Design) antes do envio ao LLM."""

from __future__ import annotations

from dataclasses import dataclass
import re

# Padroes ordenados do mais especifico para o mais generico para evitar sobreposicao
PII_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "cnpj",
        re.compile(r"\b\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}\b"),
        "[CNPJ_REDACTED]",
    ),
    (
        "cpf",
        re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b|\b(?i:cpf)\s*[:=]?\s*\d{11}\b"),
        "[CPF_REDACTED]",
    ),
    (
        "credit_card",
        re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
        "[CARD_REDACTED]",
    ),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[EMAIL_REDACTED]",
    ),
    (
        "phone",
        re.compile(
            r"(?:\+?55\s?)?(?:\(?\d{2}\)?\s?)(?:9?\d{4}[-\s]?\d{4})\b"
        ),
        "[PHONE_REDACTED]",
    ),
    (
        "secret",
        re.compile(r"\b(?i:senha|password|token|cvv)\s*[:=]\s*\S+"),
        "[SECRET_REDACTED]",
    ),
)


@dataclass(frozen=True)
class SanitizationResult:
    """Resultado da anonimizacao de dados pessoais em um texto de entrada."""

    sanitized_text: str
    redacted_entities: list[str]
    redaction_count: int

    @property
    def pii_redacted(self) -> bool:
        return self.redaction_count > 0


def sanitize_pii(text: str) -> SanitizationResult:
    """Mascara dados pessoais sensiveis em conformidade com a LGPD antes da chamada ao LLM."""
    sanitized = text
    redacted_entities: list[str] = []
    total_redactions = 0

    for entity_name, pattern, replacement in PII_PATTERNS:
        sanitized, count = pattern.subn(replacement, sanitized)
        if count > 0:
            total_redactions += count
            redacted_entities.append(entity_name)

    return SanitizationResult(
        sanitized_text=sanitized,
        redacted_entities=redacted_entities,
        redaction_count=total_redactions,
    )
