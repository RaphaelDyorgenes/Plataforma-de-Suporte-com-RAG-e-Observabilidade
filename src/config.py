"""Configurações do projeto, caminhos de arquivos e definições de atributos."""

from pathlib import Path
import os

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_PATH = ROOT_DIR / "data" / "raw" / "bank-additional-full.csv"
MODELS_DIR = Path(os.getenv("MODELS_DIR", str(ROOT_DIR / "models")))
MODEL_PATH = MODELS_DIR / "model.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", str(ROOT_DIR / "reports")))
DRIFT_REPORT_PATH = REPORTS_DIR / "data_drift_report.html"
DRIFT_SUMMARY_PATH = REPORTS_DIR / "drift_summary.json"

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{(ROOT_DIR / 'mlflow.db').as_posix()}",
)
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "bank-marketing-triage")

# O atributo 'duration' é excluído intencionalmente das variáveis preditivas para evitar
# vazamento de dados (data leakage), pois a duração da chamada só é conhecida após o contato.
NUMERIC_FEATURES: tuple[str, ...] = (
    "age",
    "campaign",
    "pdays",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
)

FEATURE_COLUMNS: tuple[str, ...] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "y"
RANDOM_STATE = 42
TEST_SIZE = 0.2
