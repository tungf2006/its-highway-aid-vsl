# Stage 1: build Python wheelhouse so runtime image avoids build tooling & pip cache bloat
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build
COPY requirements.txt ./
RUN pip wheel --wheel-dir=/wheels -r requirements.txt

# Stage 2: lean runtime image with non-root appuser (uid 1000) and pre-built demo artifacts
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ITS_AUTO_BOOTSTRAP_DEMO=1

WORKDIR /app

COPY --from=builder /wheels /wheels
COPY requirements.txt ./
RUN pip install --no-index --find-links=/wheels -r requirements.txt \
    && rm -rf /wheels

COPY .streamlit/ ./.streamlit/
COPY configs/ ./configs/
COPY scripts/ ./scripts/
COPY src/ ./src/
COPY pyproject.toml streamlit_app.py ./

RUN mkdir -p data/raw data/processed data/outputs \
    && python scripts/run_pipeline_demo.py \
    && python scripts/run_full_evaluation.py --strict-all-models \
    && useradd --create-home --uid 1000 appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)" || exit 1

CMD ["streamlit", "run", "src/tv5_eval_dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
