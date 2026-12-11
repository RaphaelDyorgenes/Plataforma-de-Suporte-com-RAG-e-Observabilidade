"""Esquemas de validação estrutural com Pandera e regras de domínio para o dataset Bank Marketing."""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa

ALLOWED_JOBS = (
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
)

ALLOWED_MARITAL = ("divorced", "married", "single", "unknown")

ALLOWED_EDUCATION = (
    "basic.4y",
    "basic.6y",
    "basic.9y",
    "high.school",
    "illiterate",
    "professional.course",
    "university.degree",
    "unknown",
)

ALLOWED_BINARY_WITH_UNKNOWN = ("no", "yes", "unknown")
ALLOWED_CONTACT = ("cellular", "telephone")
ALLOWED_MONTHS = (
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
)
ALLOWED_DAYS = ("mon", "tue", "wed", "thu", "fri")
ALLOWED_POUTCOME = ("failure", "nonexistent", "success")
ALLOWED_TARGET = ("no", "yes")


def _check_previous_poutcome_consistency(df: pd.DataFrame) -> pd.Series:
    """Garante que previous == 0 implique poutcome == 'nonexistent' e pdays == 999."""
    no_prev = df["previous"] == 0
    consistent_zero = (df["poutcome"] == "nonexistent") & (df["pdays"] == 999)
    consistent_pos = df["poutcome"].isin(["failure", "success"])
    return (no_prev & consistent_zero) | (~no_prev & consistent_pos)


def build_feature_dataframe_schema() -> pa.DataFrameSchema:
    """Retorna o esquema Pandera para DataFrames de inferência (sem duration e sem alvo)."""
    return pa.DataFrameSchema(
        columns={
            "age": pa.Column(int, checks=[pa.Check.ge(17), pa.Check.le(100)], coerce=True),
            "job": pa.Column(str, checks=pa.Check.isin(ALLOWED_JOBS)),
            "marital": pa.Column(str, checks=pa.Check.isin(ALLOWED_MARITAL)),
            "education": pa.Column(str, checks=pa.Check.isin(ALLOWED_EDUCATION)),
            "default": pa.Column(str, checks=pa.Check.isin(ALLOWED_BINARY_WITH_UNKNOWN)),
            "housing": pa.Column(str, checks=pa.Check.isin(ALLOWED_BINARY_WITH_UNKNOWN)),
            "loan": pa.Column(str, checks=pa.Check.isin(ALLOWED_BINARY_WITH_UNKNOWN)),
            "contact": pa.Column(str, checks=pa.Check.isin(ALLOWED_CONTACT)),
            "month": pa.Column(str, checks=pa.Check.isin(ALLOWED_MONTHS)),
            "day_of_week": pa.Column(str, checks=pa.Check.isin(ALLOWED_DAYS)),
            "campaign": pa.Column(int, checks=[pa.Check.ge(1), pa.Check.le(100)], coerce=True),
            "pdays": pa.Column(int, checks=[pa.Check.ge(0), pa.Check.le(999)], coerce=True),
            "previous": pa.Column(int, checks=[pa.Check.ge(0), pa.Check.le(50)], coerce=True),
            "poutcome": pa.Column(str, checks=pa.Check.isin(ALLOWED_POUTCOME)),
            "emp.var.rate": pa.Column(float, checks=[pa.Check.ge(-10.0), pa.Check.le(10.0)], coerce=True),
            "cons.price.idx": pa.Column(float, checks=[pa.Check.ge(80.0), pa.Check.le(120.0)], coerce=True),
            "cons.conf.idx": pa.Column(float, checks=[pa.Check.ge(-100.0), pa.Check.le(0.0)], coerce=True),
            "euribor3m": pa.Column(float, checks=[pa.Check.ge(0.0), pa.Check.le(20.0)], coerce=True),
            "nr.employed": pa.Column(float, checks=[pa.Check.ge(4000.0), pa.Check.le(6000.0)], coerce=True),
        },
        checks=[
            pa.Check(
                _check_previous_poutcome_consistency,
                error=(
                    "Histórico de campanha inconsistente: previous==0 exige poutcome=='nonexistent' "
                    "e pdays==999; previous>0 exige poutcome em {'failure','success'}."
                ),
            )
        ],
        strict=True,
        coerce=True,
    )


def build_training_dataframe_schema() -> pa.DataFrameSchema:
    """Retorna o esquema Pandera para DataFrames limpos de treinamento (atributos + alvo)."""
    feature_schema = build_feature_dataframe_schema()
    return feature_schema.add_columns(
        {
            "y": pa.Column(str, checks=pa.Check.isin(ALLOWED_TARGET)),
        }
    )


def validate_features_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Valida um DataFrame de inferência com o esquema Pandera de atributos."""
    return build_feature_dataframe_schema().validate(df, lazy=True)


def validate_training_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Valida um DataFrame limpo de treinamento com o esquema Pandera completo."""
    return build_training_dataframe_schema().validate(df, lazy=True)
