FROM python:3.11.2-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

RUN pip install --no-cache-dir \
    numpy==2.1.3 \
    scipy==1.15.2 \
    pandas==2.2.3 \
    pytest==8.3.4

COPY pyproject.toml README.md SUBMISSION.md Makefile ./
COPY src/ ./src/
COPY tests/ ./tests/

CMD ["python3", "-m", "illiquid_val.pipeline"]
