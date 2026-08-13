FROM python:3.11-slim AS base

# Fewer surprises for numpy/torch/transformers on slim images; keeps layer
# small since we only need the CPU wheel of torch.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt \
    && python -m spacy download en_core_web_sm

COPY . .

RUN mkdir -p /app/data /app/eval/results

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

EXPOSE 8000 8501

# Default: FastAPI service. The dashboard/batch commands are overridden by
# docker-compose for the other services.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
