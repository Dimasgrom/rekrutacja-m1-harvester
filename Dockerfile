FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    HF_HOME=/app/.models_cache

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .

# Model embeddingow wpieczony w obraz — recenzent nie potrzebuje dostepu do HuggingFace
# w czasie uruchomienia ani zadnego klucza API.
RUN python -c "from fastembed import TextEmbedding; \
    TextEmbedding('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')"

CMD ["uvicorn", "harvester.api:app", "--host", "0.0.0.0", "--port", "8000", "--app-dir", "/app/src"]
