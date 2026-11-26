"""Leitura e escrita de artefatos (CSV, JSON e modelos)."""

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


def read_csv(path: Path) -> pd.DataFrame:
    """Lê um CSV, falhando com mensagem clara se ele não existir."""
    if not path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {path}. Rode 'dvc pull' ou 'dvc repro'.")
    return pd.read_csv(path)


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Grava um DataFrame em CSV, criando a pasta de destino."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def write_json(payload: dict[str, Any], path: Path) -> None:
    """Grava um dicionário em JSON legível, criando a pasta de destino."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    """Lê um arquivo JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


def save_model(model: Any, path: Path) -> None:
    """Serializa um modelo com joblib, criando a pasta de destino."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path) -> Any:
    """Carrega um modelo serializado com joblib."""
    return joblib.load(path)
