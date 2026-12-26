FROM python:3.12-slim AS build
WORKDIR /app
RUN pip install --no-cache-dir uv==0.13.15
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --group serving --no-install-project --no-cache

FROM python:3.12-slim
WORKDIR /app
RUN useradd --create-home --uid 10001 api
ENV PATH="/app/.venv/bin:$PATH" \
    MODEL_DIR=/model \
    MLFLOW_ENABLE_TELEMETRY=false \
    PYTHONDONTWRITEBYTECODE=1
COPY --from=build /app/.venv .venv
COPY src/serving/ src/serving/
USER api
EXPOSE 8000
CMD ["uvicorn", "src.serving.main:app", "--host", "0.0.0.0", "--port", "8000"]
