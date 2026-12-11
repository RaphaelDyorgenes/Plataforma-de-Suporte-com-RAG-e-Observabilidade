"""Testes de limpeza do dataset e pipeline de treinamento com MLflow."""

from pathlib import Path
import json

import mlflow
import pandas as pd

from src.config import DATA_RAW_PATH
from src.training.train import load_and_clean_dataset, train_and_track


def test_load_and_clean_dataset_removes_duplicates_and_duration() -> None:
    df = load_and_clean_dataset(DATA_RAW_PATH)
    assert "duration" not in df.columns
    assert len(df) == 41176  # 41.188 linhas brutas menos 12 registros duplicados exatos
    assert set(df["y"].unique()) == {"no", "yes"}


def test_train_and_track_logs_to_mlflow_and_saves_artifacts(tmp_path: Path) -> None:
    # Cria um subconjunto estratificado temporário para teste rápido e isolado
    raw_df = pd.read_csv(DATA_RAW_PATH, sep=";")
    yes_rows = raw_df[raw_df["y"] == "yes"].head(120)
    no_rows = raw_df[raw_df["y"] == "no"].head(480)
    sample_csv = tmp_path / "sample.csv"
    pd.concat([yes_rows, no_rows], ignore_index=True).to_csv(sample_csv, sep=";", index=False)

    model_path = tmp_path / "models" / "model.joblib"
    metadata_path = tmp_path / "models" / "metadata.json"
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"

    summary = train_and_track(
        csv_path=sample_csv,
        model_output_path=model_path,
        metadata_output_path=metadata_path,
        tracking_uri=tracking_uri,
        experiment_name="test-bank-marketing",
    )

    assert model_path.exists()
    assert metadata_path.exists()
    saved_meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert saved_meta["best_model"] in {"logistic_regression", "random_forest", "xgboost"}
    assert 0.0 <= saved_meta["metrics"]["accuracy"] <= 1.0
    assert 0.0 <= saved_meta["metrics"]["f1"] <= 1.0
    assert 0.0 <= saved_meta["metrics"]["roc_auc"] <= 1.0
    assert len(summary["all_runs"]) == 3

    mlflow.set_tracking_uri(tracking_uri)
    runs = mlflow.search_runs(experiment_names=["test-bank-marketing"])
    assert len(runs) == 3
