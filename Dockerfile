FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ITS_AUTO_BOOTSTRAP_DEMO=1

WORKDIR /app

COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY .streamlit/ ./.streamlit/
COPY configs/ ./configs/
COPY scripts/ ./scripts/
COPY src/ ./src/
COPY pyproject.toml streamlit_app.py ./

RUN mkdir -p data/raw data/processed data/outputs \
    && python scripts/run_pipeline_demo.py \
    && python scripts/run_full_evaluation.py --strict-all-models

RUN useradd --create-home --uid 1000 appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)" || exit 1

CMD ["streamlit", "run", "src/tv5_eval_dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
