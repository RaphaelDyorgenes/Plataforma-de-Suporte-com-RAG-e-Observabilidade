"""Testes para esquemas Pydantic da API e validação tabular com Pandera."""

import pandas as pd
from pandera.errors import SchemaErrors
from pydantic import ValidationError
import pytest

from src.api.schemas import ClientFeaturesRequest
from src.validation.schemas import (
    validate_features_dataframe,
    validate_training_dataframe,
)


def valid_payload() -> dict:
    """Retorna um payload válido de exemplo para os testes."""
    return {
        "age": 35,
        "job": "technician",
        "marital": "married",
        "education": "university.degree",
        "default": "no",
        "housing": "yes",
        "loan": "no",
        "contact": "cellular",
        "month": "may",
        "day_of_week": "mon",
        "campaign": 2,
        "pdays": 999,
        "previous": 0,
        "poutcome": "nonexistent",
        "emp.var.rate": 1.1,
        "cons.price.idx": 93.994,
        "cons.conf.idx": -36.4,
        "euribor3m": 4.857,
        "nr.employed": 5191.0,
    }


def test_pydantic_accepts_valid_payload_with_aliases() -> None:
    req = ClientFeaturesRequest(**valid_payload())
    dumped = req.to_feature_dict()
    assert dumped["emp.var.rate"] == 1.1
    assert dumped["nr.employed"] == 5191.0


def test_pydantic_rejects_extra_leakage_field_duration() -> None:
    payload = valid_payload()
    payload["duration"] = 250
    with pytest.raises(ValidationError):
        ClientFeaturesRequest(**payload)


def test_pydantic_rejects_out_of_range_age_and_invalid_category() -> None:
    bad_age = valid_payload()
    bad_age["age"] = 12
    with pytest.raises(ValidationError):
        ClientFeaturesRequest(**bad_age)

    bad_job = valid_payload()
    bad_job["job"] = "astronaut"
    with pytest.raises(ValidationError):
        ClientFeaturesRequest(**bad_job)


def test_pydantic_enforces_campaign_history_consistency() -> None:
    bad_zero_prev = valid_payload()
    bad_zero_prev["previous"] = 0
    bad_zero_prev["poutcome"] = "failure"
    with pytest.raises(ValidationError):
        ClientFeaturesRequest(**bad_zero_prev)

    bad_zero_pdays = valid_payload()
    bad_zero_pdays["previous"] = 0
    bad_zero_pdays["pdays"] = 5
    with pytest.raises(ValidationError):
        ClientFeaturesRequest(**bad_zero_pdays)

    bad_pos_prev = valid_payload()
    bad_pos_prev["previous"] = 1
    bad_pos_prev["pdays"] = 6
    bad_pos_prev["poutcome"] = "nonexistent"
    with pytest.raises(ValidationError):
        ClientFeaturesRequest(**bad_pos_prev)


def test_pandera_validates_feature_and_training_dataframes() -> None:
    row = valid_payload()
    df = pd.DataFrame([row])
    validated = validate_features_dataframe(df)
    assert len(validated) == 1

    train_df = df.copy()
    train_df["y"] = "no"
    validated_train = validate_training_dataframe(train_df)
    assert validated_train["y"].iloc[0] == "no"


def test_pandera_rejects_invalid_dataframe() -> None:
    bad_row = valid_payload()
    bad_row["poutcome"] = "success"  # Viola a regra de consistência para previous == 0
    df = pd.DataFrame([bad_row])
    with pytest.raises(SchemaErrors):
        validate_features_dataframe(df)
