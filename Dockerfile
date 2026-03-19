# Multi-stage Dockerfile for Insurance Risk ML
# Stages: builder, runtime

# ---- Builder Stage ----
FROM python:3.10-slim as builder

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Poetry
RUN pip install --no-cache-dir poetry==1.7.1

# Copy dependency files
COPY pyproject.toml poetry.lock* ./

# Install dependencies (including dev)
RUN poetry config virtualenvs.in-project true && \
    poetry install --no-interaction --no-ansi

# ---- Runtime Stage ----
FROM python:3.10-slim

WORKDIR /app

# Copy virtual environment from builder
COPY --from=builder /app/.venv .venv
ENV PATH="/app/.venv/bin:$PATH"

# Install system dependencies for runtime
RUN apt-get update && apt-get install -y \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN useradd --create-home --shell /bin/bash appuser
USER appuser

# Copy application code
COPY --chown=appuser:appuser . .

# Expose ports
# API
EXPOSE 8000
# MLflow UI
EXPOSE 5000
# Airflow webserver
EXPOSE 8080
# Prefect server
EXPOSE 4200
# Evidently dashboard
EXPOSE 8081

# Health check
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command (override in docker-compose)
CMD ["python", "-m", "src.serving.api"]
