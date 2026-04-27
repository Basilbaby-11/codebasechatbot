# ════════════════════════════════════════════════════════════════
# CodeRAG — Multi-stage Dockerfile
# Stage 1: Python dependencies
# Stage 2: Final image with Ollama pre-configured
# ════════════════════════════════════════════════════════════════

FROM python:3.11-slim AS builder

WORKDIR /app

# System dependencies for sentence-transformers and FAISS
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    gcc \
    g++ \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY backend/requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ── Final Image ──────────────────────────────────────────────────
FROM python:3.11-slim

WORKDIR /app

# System runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application code
COPY backend/ ./backend/
COPY frontend/ ./frontend/

# Create data directories
RUN mkdir -p backend/uploads backend/vector_stores

# Default environment
ENV OLLAMA_BASE_URL=http://ollama:11434
ENV PYTHONPATH=/app/backend
ENV PYTHONUNBUFFERED=1

WORKDIR /app/backend

EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
