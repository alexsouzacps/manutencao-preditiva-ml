# Imagem da API de inferência.
# Estágio 1 baixa a base e treina; estágio 2 leva só o necessário para servir.
# O modelo sai do mesmo código, então a imagem é reproduzível a partir do repositório.

FROM python:3.12-slim AS train
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY scripts ./scripts
RUN python scripts/download_data.py \
    && PYTHONPATH=src python -m predictive_maintenance.train

FROM python:3.12-slim AS serve
WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/models/model.joblib
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && useradd --create-home --uid 1000 api
COPY src ./src
COPY --from=train /app/models/model.joblib ./models/model.joblib
USER api
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "predictive_maintenance.api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
