"""Pipeline de treinamento clássico com validação Pandera e rastreamento local no MLflow."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import (
    CATEGORICAL_FEATURES,
    DATA_RAW_PATH,
    FEATURE_COLUMNS,
    METADATA_PATH,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_PATH,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.validation.schemas import validate_training_dataframe


@dataclass(frozen=True)
class ModelRunResult:
    """Resumo de uma execução individual de modelo candidato."""

    name: str
    run_id: str
    pipeline: Pipeline
    metrics: dict[str, float]


def load_and_clean_dataset(csv_path: Path = DATA_RAW_PATH) -> pd.DataFrame:
    """Carrega o CSV Bank Marketing, remove duplicatas e coluna de vazamento e valida o esquema."""
    df = pd.read_csv(csv_path, sep=";")
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip()

    df = df.drop_duplicates().reset_index(drop=True)
    if "duration" in df.columns:
        df = df.drop(columns=["duration"])

    expected_cols = list(FEATURE_COLUMNS) + [TARGET_COLUMN]
    df = df[expected_cols]
    return validate_training_dataframe(df)


def build_preprocessor() -> ColumnTransformer:
    """Cria o ColumnTransformer de pré-processamento para atributos numéricos e categóricos."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), list(NUMERIC_FEATURES)),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_FEATURES),
            ),
        ],
        remainder="drop",
    )


def build_candidate_models(scale_pos_weight: float) -> dict[str, tuple[Any, dict[str, Any]]]:
    """Retorna os classificadores candidatos e seus hiperparâmetros para registro."""
    lr_params = {
        "max_iter": 1000,
        "class_weight": "balanced",
        "C": 1.0,
        "random_state": RANDOM_STATE,
    }
    rf_params = {
        "n_estimators": 200,
        "max_depth": 12,
        "min_samples_leaf": 5,
        "class_weight": "balanced",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    }
    xgb_params = {
        "n_estimators": 250,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": round(float(scale_pos_weight), 4),
        "eval_metric": "logloss",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    }
    return {
        "logistic_regression": (LogisticRegression(**lr_params), lr_params),
        "random_forest": (RandomForestClassifier(**rf_params), rf_params),
        "xgboost": (XGBClassifier(**xgb_params), xgb_params),
    }


def evaluate_predictions(
    y_true: pd.Series,
    y_pred: Any,
    y_proba: Any,
) -> dict[str, float]:
    """Calcula métricas de classificação binária para a classe positiva 'yes' (1)."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def train_and_track(
    csv_path: Path = DATA_RAW_PATH,
    model_output_path: Path = MODEL_PATH,
    metadata_output_path: Path = METADATA_PATH,
    tracking_uri: str = MLFLOW_TRACKING_URI,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
) -> dict[str, Any]:
    """Treina modelos candidatos, registra experimentos no MLflow e persiste o melhor artefato."""
    df = load_and_clean_dataset(csv_path)
    X = df[list(FEATURE_COLUMNS)]
    y = (df[TARGET_COLUMN] == "yes").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    neg_count = int((y_train == 0).sum())
    pos_count = max(int((y_train == 1).sum()), 1)
    scale_pos_weight = neg_count / pos_count

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    results: list[ModelRunResult] = []
    candidates = build_candidate_models(scale_pos_weight=scale_pos_weight)

    for model_name, (estimator, params) in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )

        with mlflow.start_run(run_name=model_name) as run:
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
            y_proba = pipeline.predict_proba(X_test)[:, 1]
            metrics = evaluate_predictions(y_test, y_pred, y_proba)

            mlflow.log_params(
                {
                    "model_name": model_name,
                    "dropped_leakage_columns": "duration",
                    "train_rows": len(X_train),
                    "test_rows": len(X_test),
                    "positive_rate_train": round(float(y_train.mean()), 4),
                    **params,
                }
            )
            mlflow.log_metrics(metrics)

            input_example = X_train.head(5).copy()
            for col in NUMERIC_FEATURES:
                input_example[col] = input_example[col].astype("float64")
            signature = infer_signature(input_example, pipeline.predict_proba(input_example))
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
                signature=signature,
                input_example=input_example,
            )

            results.append(
                ModelRunResult(
                    name=model_name,
                    run_id=run.info.run_id,
                    pipeline=pipeline,
                    metrics=metrics,
                )
            )

    best = max(results, key=lambda r: (r.metrics["f1"], r.metrics["roc_auc"]))

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best.pipeline, model_output_path)

    metadata = {
        "best_model": best.name,
        "mlflow_run_id": best.run_id,
        "mlflow_experiment_name": experiment_name,
        "mlflow_tracking_uri": tracking_uri,
        "dataset_rows_cleaned": len(df),
        "feature_columns": list(FEATURE_COLUMNS),
        "target_mapping": {"0": "no", "1": "yes"},
        "metrics": best.metrics,
        "all_runs": [
            {"model_name": r.name, "run_id": r.run_id, "metrics": r.metrics}
            for r in results
        ],
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    metadata_output_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    summary = train_and_track()
    print(json.dumps(summary, indent=2))
