# syntax=docker/dockerfile:1

# ---------- Estágio 1: instala as dependências com Poetry ----------
FROM python:3.12.10-slim AS builder

ENV POETRY_VERSION=2.5.2 \
    POETRY_VIRTUALENVS_IN_PROJECT=true \
    POETRY_NO_INTERACTION=1 \
    PIP_NO_CACHE_DIR=1

RUN pip install "poetry==${POETRY_VERSION}"

WORKDIR /app

# Só os manifestos primeiro: esta camada fica em cache enquanto as deps não mudarem
COPY pyproject.toml poetry.lock poetry.toml ./
RUN poetry install --only main --no-root

# Código do pacote e instalação do próprio projeto
COPY src/ ./src/
COPY README.md ./
RUN poetry install --only main

# ---------- Estágio 2: imagem final enxuta, sem Poetry ----------
FROM python:3.12.10-slim AS runtime

# git é usado pelo DVC para ler o histórico do repositório montado
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 mluser

ENV VIRTUAL_ENV=/app/.venv \
    PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app
COPY --from=builder --chown=mluser:mluser /app /app
COPY --chown=mluser:mluser configs/ ./configs/
COPY --chown=mluser:mluser dvc.yaml dvc.lock* ./

USER mluser

# Padrão: reexecuta o pipeline DVC (preprocess -> train -> evaluate -> register).
# O repositório (dados versionados, .dvc/ e .git/) é montado em /app pelo docker compose.
CMD ["dvc", "repro"]
