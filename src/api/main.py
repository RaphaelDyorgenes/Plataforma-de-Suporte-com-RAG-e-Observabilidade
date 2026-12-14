"""Aplicação FastAPI para classificação Bank Marketing com validação estrutural de dados."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pandera.errors import SchemaError, SchemaErrors

from src.api.predictor import ModelPredictor
from src.api.schemas import (
    BatchPredictionResponse,
    BatchPredictRequest,
    ChatRequest,
    ChatResponse,
    ClientFeaturesRequest,
    HealthResponse,
    PredictionResponse,
)
from src.rag.pipeline import RAGSupportService

predictor = ModelPredictor()
rag_service = RAGSupportService()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Carrega o artefato do modelo e o indice vetorial RAG na inicializacao da aplicacao."""
    try:
        predictor.load()
    except FileNotFoundError:
        # Permite que /health reporte estado degradado antes da execucao do treinamento
        pass
    try:
        rag_service.load()
    except FileNotFoundError:
        pass
    yield


app = FastAPI(
    title="Plataforma de Suporte com Triagem ML, RAG e Observabilidade",
    description=(
        "API REST hibrida para classificacao de campanhas bancarias (modelo classico no MLflow), "
        "validacao estrutural com Pydantic e Pandera, e assistente de suporte via RAG com Guardrails e LGPD."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


@app.exception_handler(SchemaError)
@app.exception_handler(SchemaErrors)
async def pandera_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Retorna resposta HTTP 422 estruturada caso a validação tabular do Pandera falhe."""
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "detail": "Falha na validação estrutural do DataFrame.",
            "errors": str(exc),
        },
    )


def _require_loaded_model() -> None:
    if not predictor.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="O artefato do modelo não está carregado. Execute o pipeline de treinamento primeiro.",
        )


def _require_loaded_rag() -> None:
    if not rag_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="O indice RAG nao esta carregado. Gere o manual PDF antes de consultar /chat.",
        )


@app.get("/health", response_model=HealthResponse, tags=["Observabilidade"])
def health() -> HealthResponse:
    """Verifica a disponibilidade do serviço, do modelo em memória e do índice RAG."""
    return HealthResponse(
        status="ok" if predictor.is_loaded and rag_service.is_loaded else "degraded",
        model_loaded=predictor.is_loaded,
        rag_loaded=rag_service.is_loaded,
        best_model=predictor.metadata.get("best_model"),
        mlflow_run_id=predictor.metadata.get("mlflow_run_id"),
    )


@app.get("/model/info", tags=["Modelo"])
def model_info() -> dict[str, Any]:
    """Retorna metadados e métricas de avaliação registradas no MLflow para o modelo ativo."""
    _require_loaded_model()
    return predictor.metadata


@app.post("/predict", response_model=PredictionResponse, tags=["Inferência"])
def predict(payload: ClientFeaturesRequest) -> PredictionResponse:
    """Executa predição unitária para um registro validado de cliente."""
    _require_loaded_model()
    results = predictor.predict_records([payload.to_feature_dict()])
    return PredictionResponse(**results[0])


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inferência"])
def predict_batch(payload: BatchPredictRequest) -> BatchPredictionResponse:
    """Executa predição em lote para um conjunto validado de registros de clientes."""
    _require_loaded_model()
    rows = [record.to_feature_dict() for record in payload.records]
    results = predictor.predict_records(rows)
    return BatchPredictionResponse(
        total=len(results),
        predictions=[PredictionResponse(**item) for item in results],
    )


@app.post("/chat", response_model=ChatResponse, tags=["IA Generativa e RAG"])
def chat(payload: ChatRequest) -> ChatResponse:
    """Responde duvidas tecnicas com base no manual PDF, aplicando Guardrails e sanitizacao LGPD."""
    _require_loaded_rag()
    result = rag_service.ask(question=payload.question, top_k=payload.top_k)
    return ChatResponse(**result)
