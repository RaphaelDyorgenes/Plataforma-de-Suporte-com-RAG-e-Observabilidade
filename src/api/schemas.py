"""Esquemas Pydantic v2 estritos para validação estrutural de entrada e saída da API."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

JobType = Literal[
    "admin.",
    "blue-collar",
    "entrepreneur",
    "housemaid",
    "management",
    "retired",
    "self-employed",
    "services",
    "student",
    "technician",
    "unemployed",
    "unknown",
]
MaritalType = Literal["divorced", "married", "single", "unknown"]
EducationType = Literal[
    "basic.4y",
    "basic.6y",
    "basic.9y",
    "high.school",
    "illiterate",
    "professional.course",
    "university.degree",
    "unknown",
]
BinaryUnknownType = Literal["no", "yes", "unknown"]
ContactType = Literal["cellular", "telephone"]
MonthType = Literal[
    "jan",
    "feb",
    "mar",
    "apr",
    "may",
    "jun",
    "jul",
    "aug",
    "sep",
    "oct",
    "nov",
    "dec",
]
DayOfWeekType = Literal["mon", "tue", "wed", "thu", "fri"]
POutcomeType = Literal["failure", "nonexistent", "success"]


class ClientFeaturesRequest(BaseModel):
    """Payload de entrada para predição individual de subscrição de depósito a prazo."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    age: int = Field(..., ge=17, le=100, description="Idade do cliente em anos (17 a 100).")
    job: JobType = Field(..., description="Categoria de ocupação profissional do cliente.")
    marital: MaritalType = Field(..., description="Estado civil do cliente.")
    education: EducationType = Field(..., description="Nível de escolaridade.")
    default: BinaryUnknownType = Field(..., description="Possui crédito em inadimplência?")
    housing: BinaryUnknownType = Field(..., description="Possui financiamento habitacional?")
    loan: BinaryUnknownType = Field(..., description="Possui empréstimo pessoal?")
    contact: ContactType = Field(..., description="Canal de comunicação do contato.")
    month: MonthType = Field(..., description="Mês do último contato no ano.")
    day_of_week: DayOfWeekType = Field(..., description="Dia da semana do último contato.")
    campaign: int = Field(..., ge=1, le=100, description="Quantidade de contatos na campanha atual.")
    pdays: int = Field(..., ge=0, le=999, description="Dias desde o contato anterior (999 = sem contato prévio).")
    previous: int = Field(..., ge=0, le=50, description="Quantidade de contatos antes da campanha atual.")
    poutcome: POutcomeType = Field(..., description="Resultado da campanha de marketing anterior.")
    emp_var_rate: float = Field(
        ...,
        alias="emp.var.rate",
        ge=-10.0,
        le=10.0,
        allow_inf_nan=False,
        description="Taxa de variação do emprego (indicador trimestral).",
    )
    cons_price_idx: float = Field(
        ...,
        alias="cons.price.idx",
        ge=80.0,
        le=120.0,
        allow_inf_nan=False,
        description="Índice de preços ao consumidor (indicador mensal).",
    )
    cons_conf_idx: float = Field(
        ...,
        alias="cons.conf.idx",
        ge=-100.0,
        le=0.0,
        allow_inf_nan=False,
        description="Índice de confiança do consumidor (indicador mensal).",
    )
    euribor3m: float = Field(
        ...,
        ge=0.0,
        le=20.0,
        allow_inf_nan=False,
        description="Taxa Euribor de 3 meses (indicador diário).",
    )
    nr_employed: float = Field(
        ...,
        alias="nr.employed",
        ge=4000.0,
        le=6000.0,
        allow_inf_nan=False,
        description="Número de empregados (indicador trimestral).",
    )

    @model_validator(mode="after")
    def validate_campaign_history_consistency(self) -> "ClientFeaturesRequest":
        """Garante a consistência cruzada entre atributos do histórico de campanha."""
        if self.previous == 0:
            if self.poutcome != "nonexistent":
                raise ValueError("Quando previous == 0, poutcome deve ser 'nonexistent'.")
            if self.pdays != 999:
                raise ValueError("Quando previous == 0, pdays deve ser 999 (sem contato prévio).")
        else:
            if self.poutcome == "nonexistent":
                raise ValueError("Quando previous > 0, poutcome deve ser 'failure' ou 'success'.")
        return self

    def to_feature_dict(self) -> dict[str, object]:
        """Serializa a requisição utilizando os nomes exatos das colunas esperadas pelo modelo."""
        return self.model_dump(by_alias=True)


class BatchPredictRequest(BaseModel):
    """Payload de entrada para predições em lote."""

    model_config = ConfigDict(extra="forbid")

    records: list[ClientFeaturesRequest] = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Lista de registros de clientes para inferência (1 a 1.000).",
    )


class PredictionResponse(BaseModel):
    """Resultado de predição para um único registro."""

    prediction: Literal["no", "yes"]
    probability_yes: float = Field(..., ge=0.0, le=1.0)
    model_name: str
    mlflow_run_id: str | None = None


class BatchPredictionResponse(BaseModel):
    """Resultado de predição em lote."""

    total: int
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    """Resposta do endpoint de verificação de saúde da API."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    rag_loaded: bool = False
    best_model: str | None = None
    mlflow_run_id: str | None = None


class ChatRequest(BaseModel):
    """Payload de entrada para o assistente RAG de suporte tecnico."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Pergunta do chamado de suporte (entre 3 e 1000 caracteres).",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Quantidade maxima de trechos do manual recuperados no FAISS.",
    )

    @field_validator("question")
    @classmethod
    def validate_non_blank_question(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("A pergunta nao pode ser vazia nem conter apenas espacos.")
        return cleaned


class ChatSource(BaseModel):
    """Trecho do manual PDF utilizado como evidencia para a resposta."""

    page: int = Field(..., ge=1)
    snippet: str


class ChatResponse(BaseModel):
    """Resposta estruturada do endpoint /chat com metadados de seguranca e LGPD."""

    answer: str
    blocked: bool
    block_reason: str | None = None
    pii_redacted: bool
    redacted_entities: list[str]
    provider: str
    sources: list[ChatSource]
