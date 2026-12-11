"""Carregamento de artefatos e executor de inferência validada."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import FEATURE_COLUMNS, METADATA_PATH, MODEL_PATH
from src.validation.schemas import validate_features_dataframe


class ModelPredictor:
    """Carrega o pipeline Scikit-learn persistido e executa predições validadas via Pandera."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        metadata_path: Path = METADATA_PATH,
    ) -> None:
        self.model_path = model_path
        self.metadata_path = metadata_path
        self.pipeline: Any | None = None
        self.metadata: dict[str, Any] = {}

    @property
    def is_loaded(self) -> bool:
        """Retorna True quando o pipeline do modelo está carregado em memória."""
        return self.pipeline is not None

    def load(self) -> None:
        """Carrega o pipeline treinado e o arquivo JSON de metadados do disco."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Artefato do modelo não encontrado em '{self.model_path}'. Execute 'python -m src.training.train' antes."
            )
        self.pipeline = joblib.load(self.model_path)
        if self.metadata_path.exists():
            self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        else:
            self.metadata = {}

    def predict_records(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Valida a estrutura tabular com Pandera e retorna predições com probabilidades."""
        if not self.is_loaded:
            raise RuntimeError("O modelo não está carregado em memória.")

        df = pd.DataFrame(records)[list(FEATURE_COLUMNS)]
        validated_df = validate_features_dataframe(df)

        probas = self.pipeline.predict_proba(validated_df)[:, 1]
        preds = self.pipeline.predict(validated_df)

        model_name = str(self.metadata.get("best_model", "unknown"))
        run_id = self.metadata.get("mlflow_run_id")

        return [
            {
                "prediction": "yes" if int(pred) == 1 else "no",
                "probability_yes": round(float(proba), 6),
                "model_name": model_name,
                "mlflow_run_id": run_id,
            }
            for pred, proba in zip(preds, probas)
        ]
