"""Simulacao de degradacao estatistica (Data Drift) e geracao de relatorio HTML com Evidently AI."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from evidently import Report
from evidently.presets import DataDriftPreset
import numpy as np
import pandas as pd

from src.config import (
    DATA_RAW_PATH,
    DRIFT_REPORT_PATH,
    DRIFT_SUMMARY_PATH,
    FEATURE_COLUMNS,
    RANDOM_STATE,
    ROOT_DIR,
)
from src.training.train import load_and_clean_dataset


def prepare_reference_sample(
    csv_path: Path = DATA_RAW_PATH,
    sample_size: int = 2500,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Carrega o dataset limpo e retorna uma amostra de referencia com as colunas de entrada."""
    df = load_and_clean_dataset(csv_path)
    features_df = df[list(FEATURE_COLUMNS)].copy()
    if sample_size and len(features_df) > sample_size:
        features_df = features_df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)
    return features_df


def simulate_data_drift(
    reference_df: pd.DataFrame,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Aplica deslocamento estatistico controlado preservando o dominio valido das variaveis.

    A simulacao representa um cenario de mudanca de perfil de clientes e de cenario
    macroeconomico em producao, no qual os registros continuam validos estruturalmente
    pelo contrato Pandera/Pydantic, mas sofrem degradacao estatistica significativa.
    """
    rng = np.random.default_rng(random_state)
    drifted = reference_df.copy()
    n = len(drifted)

    # Deslocamento de variaveis numericas dentro dos limites aceitos pelo contrato
    drifted["age"] = np.clip(drifted["age"] + rng.integers(12, 24, size=n), 17, 100).astype(int)
    drifted["campaign"] = np.clip(drifted["campaign"] + rng.integers(4, 12, size=n), 1, 100).astype(int)
    drifted["emp.var.rate"] = np.clip(drifted["emp.var.rate"] - rng.uniform(2.0, 3.5, size=n), -10.0, 10.0).round(2)
    drifted["cons.price.idx"] = np.clip(drifted["cons.price.idx"] + rng.uniform(1.5, 3.0, size=n), 80.0, 120.0).round(3)
    drifted["cons.conf.idx"] = np.clip(drifted["cons.conf.idx"] - rng.uniform(8.0, 14.0, size=n), -100.0, 0.0).round(1)
    drifted["euribor3m"] = np.clip(drifted["euribor3m"] - rng.uniform(2.2, 3.8, size=n), 0.0, 20.0).round(3)
    drifted["nr.employed"] = np.clip(drifted["nr.employed"] - rng.uniform(140.0, 240.0, size=n), 4000.0, 6000.0).round(1)

    # Deslocamento de variaveis categoricas para categorias validas mas com nova distribuicao
    drifted["contact"] = rng.choice(["telephone", "cellular"], size=n, p=[0.85, 0.15])
    drifted["month"] = rng.choice(["nov", "dec", "oct", "mar"], size=n, p=[0.45, 0.25, 0.20, 0.10])
    drifted["job"] = rng.choice(
        ["retired", "student", "unemployed", "admin.", "blue-collar"],
        size=n,
        p=[0.35, 0.25, 0.20, 0.10, 0.10],
    )
    drifted["education"] = rng.choice(
        ["basic.4y", "basic.6y", "high.school", "university.degree"],
        size=n,
        p=[0.35, 0.25, 0.25, 0.15],
    )
    drifted["marital"] = rng.choice(["single", "divorced", "married"], size=n, p=[0.50, 0.30, 0.20])

    return drifted


def _extract_drift_summary(
    report_dict: dict[str, Any],
    total_columns: int,
) -> dict[str, Any]:
    """Extrai metricas consolidadas do dicionario retornado pelo snapshot do Evidently."""
    drifted_columns_count = 0
    share_of_drifted_columns = 0.0
    drift_share_threshold = 0.5
    drifted_columns: list[str] = []
    column_details: dict[str, dict[str, Any]] = {}

    for metric in report_dict.get("metrics", []):
        config = metric.get("config", {})
        metric_type = str(config.get("type", ""))
        value = metric.get("value")

        if metric_type.endswith("DriftedColumnsCount") and isinstance(value, dict):
            drifted_columns_count = int(round(float(value.get("count", 0))))
            share_of_drifted_columns = round(float(value.get("share", 0.0)), 4)
            drift_share_threshold = float(config.get("drift_share", 0.5))

        elif metric_type.endswith("ValueDrift") and "column" in config:
            col = str(config["column"])
            method = str(config.get("method", ""))
            threshold = float(config.get("threshold", 0.05))
            stat_value = float(value) if value is not None else 0.0

            if "p_value" in method.lower():
                is_drifted = stat_value < threshold
            else:
                is_drifted = stat_value >= threshold

            if is_drifted:
                drifted_columns.append(col)

            column_details[col] = {
                "method": method,
                "threshold": threshold,
                "value": round(stat_value, 6),
                "drift_detected": is_drifted,
            }

    dataset_drift_detected = share_of_drifted_columns >= drift_share_threshold
    return {
        "dataset_drift_detected": dataset_drift_detected,
        "drift_share_threshold": drift_share_threshold,
        "number_of_columns": total_columns,
        "drifted_columns_count": drifted_columns_count,
        "share_of_drifted_columns": share_of_drifted_columns,
        "drifted_columns": sorted(drifted_columns),
        "column_details": column_details,
    }


def generate_drift_report(
    reference_df: pd.DataFrame | None = None,
    current_df: pd.DataFrame | None = None,
    csv_path: Path = DATA_RAW_PATH,
    html_output_path: Path = DRIFT_REPORT_PATH,
    summary_output_path: Path = DRIFT_SUMMARY_PATH,
    sample_size: int = 2500,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Gera o relatorio HTML do Evidently AI e persiste o resumo estruturado em JSON."""
    if reference_df is None:
        reference_df = prepare_reference_sample(
            csv_path=csv_path,
            sample_size=sample_size,
            random_state=random_state,
        )
    if current_df is None:
        current_df = simulate_data_drift(reference_df, random_state=random_state)

    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(current_data=current_df, reference_data=reference_df)

    html_output_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(html_output_path))

    try:
        report_rel_path = html_output_path.resolve().relative_to(ROOT_DIR.resolve()).as_posix()
    except ValueError:
        report_rel_path = html_output_path.as_posix()

    parsed = _extract_drift_summary(snapshot.dict(), total_columns=len(reference_df.columns))
    summary = {
        **parsed,
        "reference_rows": len(reference_df),
        "current_rows": len(current_df),
        "html_report_path": report_rel_path,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    summary_output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = generate_drift_report()
    print(
        json.dumps(
            {
                "dataset_drift_detected": result["dataset_drift_detected"],
                "drifted_columns_count": result["drifted_columns_count"],
                "number_of_columns": result["number_of_columns"],
                "share_of_drifted_columns": result["share_of_drifted_columns"],
                "drifted_columns": result["drifted_columns"],
                "html_report_path": result["html_report_path"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
