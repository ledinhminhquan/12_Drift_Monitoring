# Multi-stage Docker image for driftwatch (CPU default).
# Builds the core package + serving + report extras; the heavy ML libs (torch,
# transformers, sentence-transformers) are optional — the service answers in degraded
# mode (TF-IDF reference model + hashing embedder + numpy detectors) without them.
FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DRIFTWATCH_ARTIFACTS_DIR=/data/artifacts \
    HF_HOME=/data/hf_cache \
    MPLBACKEND=Agg

WORKDIR /app

# core + serving + report deps first (better layer caching)
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip && \
    pip install ".[api,report]"

COPY configs ./configs
COPY sample_data ./sample_data

RUN mkdir -p /data/artifacts /data/hf_cache
EXPOSE 8000 7860

# default: REST API (+ dashboard at /ui). Override CMD for the standalone dashboard.
CMD ["uvicorn", "driftwatch.api.app_combined:app", "--host", "0.0.0.0", "--port", "8000"]
