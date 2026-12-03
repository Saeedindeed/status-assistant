# Applicant Status Assistant: API image. Small, reproducible (uv.lock), runs as a non-root user.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1
WORKDIR /app

# Dependencies first: this layer is cached until pyproject.toml or uv.lock change.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY README.md alembic.ini ./
COPY src ./src
COPY alembic ./alembic
COPY data ./data
COPY web ./web
COPY scripts/start.sh ./scripts/start.sh
RUN uv sync --frozen --no-dev

RUN chmod -R a+rX /app && useradd --create-home --uid 10001 app
USER app

ENV PATH="/app/.venv/bin:$PATH" AUTO_SETUP=false
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')"
CMD ["sh", "scripts/start.sh"]
