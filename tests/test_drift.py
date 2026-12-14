"""Testes de simulacao de data drift e geracao de relatorio com Evidently AI."""

import json
from pathlib import Path

from src.observability.drift import (
    generate_drift_report,
    prepare_reference_sample,
    simulate_data_drift,
)
from src.validation.schemas import validate_features_dataframe


def test_simulate_data_drift_preserves_schema_and_shifts_distributions() -> None:
    reference = prepare_reference_sample(sample_size=400, random_state=42)
    drifted = simulate_data_drift(reference, random_state=42)

    assert list(drifted.columns) == list(reference.columns)
    assert len(drifted) == len(reference)

    # Mesmo com degradacao estatistica, o conjunto segue valido estruturalmente
    validated = validate_features_dataframe(drifted)
    assert len(validated) == len(drifted)

    assert drifted["age"].mean() > reference["age"].mean() + 10.0
    assert drifted["campaign"].mean() > reference["campaign"].mean() + 3.0
    assert drifted["euribor3m"].mean() < reference["euribor3m"].mean() - 1.5


def test_generate_drift_report_detects_drift_and_creates_artifacts(tmp_path: Path) -> None:
    reference = prepare_reference_sample(sample_size=400, random_state=42)
    drifted = simulate_data_drift(reference, random_state=42)

    html_path = tmp_path / "drift.html"
    summary_path = tmp_path / "drift_summary.json"

    summary = generate_drift_report(
        reference_df=reference,
        current_df=drifted,
        html_output_path=html_path,
        summary_output_path=summary_path,
    )

    assert html_path.exists()
    assert html_path.stat().st_size > 10_000
    assert summary_path.exists()

    saved = json.loads(summary_path.read_text(encoding="utf-8"))
    assert saved["dataset_drift_detected"] is True
    assert saved["drifted_columns_count"] >= 10
    assert saved["share_of_drifted_columns"] >= 0.5
    assert "age" in saved["drifted_columns"]
    assert "euribor3m" in saved["drifted_columns"]


def test_generate_drift_report_without_drift_reports_no_dataset_drift(tmp_path: Path) -> None:
    reference = prepare_reference_sample(sample_size=400, random_state=42)
    same_distribution = reference.copy()

    html_path = tmp_path / "no_drift.html"
    summary_path = tmp_path / "no_drift_summary.json"

    summary = generate_drift_report(
        reference_df=reference,
        current_df=same_distribution,
        html_output_path=html_path,
        summary_output_path=summary_path,
    )

    assert html_path.exists()
    assert summary["dataset_drift_detected"] is False
    assert summary["drifted_columns_count"] == 0
