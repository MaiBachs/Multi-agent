# ============================================================
# Agentverse Local Multi-Agent System — Dockerfile
# ============================================================
# Production-ready container image following SRE/Guardian patterns:
#   - Minimal base image (python:3.11-slim)
#   - Non-root user
#   - Health check built-in
#   - Graceful shutdown via SIGTERM
#
# Build:
#   docker build -t agentverse-local:latest .
#
# Run:
#   docker run --env-file .env -p 8001:8001 agentverse-local:latest
# ============================================================

FROM python:3.11-slim

# Metadata
LABEL maintainer="agentverse-local"
LABEL description="Local Agentverse Multi-Agent System"
LABEL version="1.0.0"

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (security best practice — Guardian pattern)
RUN groupadd --gid 1001 agentverse && \
    useradd --uid 1001 --gid agentverse --shell /bin/bash --create-home agentverse

# Working directory
WORKDIR /app

# Install Python dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY --chown=agentverse:agentverse . .

# Create workspace directory
RUN mkdir -p /app/workspace && chown agentverse:agentverse /app/workspace

# Switch to non-root user
USER agentverse

# Expose ports
EXPOSE 8001 8002 8003

# Health check (SRE/Guardian pattern — validates the service is alive)
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8001/health || exit 1

# Entry point — main agent system
CMD ["python", "main.py"]
