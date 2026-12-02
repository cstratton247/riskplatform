FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY config ./config
COPY migrations ./migrations
COPY app ./app
# Editable install keeps the source at /app/src, so the package finds /app/config/config.yaml.
RUN pip install -e ".[api,app]"

EXPOSE 8000 8501
CMD ["riskplatform", "serve", "--host", "0.0.0.0", "--port", "8000"]
