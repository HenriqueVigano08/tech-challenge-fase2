"""Utilitários de reprodutibilidade: seeds e impressão digital de arquivos."""

import hashlib
import os
import random
from pathlib import Path

import numpy as np

_CHUNK_SIZE = 1 << 20


def set_global_seed(seed: int) -> None:
    """Fixa as fontes de aleatoriedade do Python e do NumPy."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def file_md5(path: Path) -> str:
    """Calcula o MD5 de um arquivo (mesmo algoritmo que o DVC usa para versionar)."""
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()
