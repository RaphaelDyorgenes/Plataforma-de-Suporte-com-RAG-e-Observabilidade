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
    ClientFeaturesRequest,
    HealthResponse,
    PredictionResponse,
)

predictor = ModelPredictor()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Carrega o artefato do modelo na inicialização da aplicação quando disponível."""
    try:
        predictor.load()
    except FileNotFoundError:
        # Permite que /health reporte estado degradado antes da execução do treinamento
        pass
    yield


app = FastAPI(
    title="Bank Marketing Classification API",
    description=(
        "API REST para classificação de subscrição de depósito a prazo: "
        "modelo clássico rastreado no MLflow, validação estrutural com Pydantic e Pandera e empacotamento Docker."
    ),
    version="1.0.0",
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


@app.get("/health", response_model=HealthResponse, tags=["Observabilidade"])
def health() -> HealthResponse:
    """Verifica a disponibilidade do serviço e do modelo em memória."""
    return HealthResponse(
        status="ok" if predictor.is_loaded else "degraded",
        model_loaded=predictor.is_loaded,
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
