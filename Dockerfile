# Stage 1: Build React + TypeScript frontend with pnpm
FROM node:22-slim AS frontend-builder
WORKDIR /frontend

RUN npm install -g pnpm@12.24.0

COPY frontend/package.json frontend/pnpm-lock.yaml frontend/pnpm-workspace.yaml ./
RUN pnpm install --frozen-lockfile

COPY frontend/ ./
RUN pnpm build

# Stage 2: Python 3.12 + uv runtime serving FastAPI + compiled static SPA
FROM python:3.12-slim AS runtime
WORKDIR /app

LABEL org.opencontainers.image.source="https://github.com/KIC/nashboard" \
      org.opencontainers.image.description="The Nashboard - News aggregation, sentiment heatmap, and world indices dashboard"

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    DB_PATH=/app/data/nashboard.db \
    NEWS_PROMPT_PATH=/app/prompts/news.prompt \
    NEWS_CONFIG_PATH=/app/config/news.yaml \
    CONSPIRACY_PROMPT_PATH=/app/prompts/conspiracy.prompt \
    CONSPIRACY_CONFIG_PATH=/app/config/conspiracy.yaml \
    HEATMAP_CONFIG_PATH=/app/config/heatmap.yaml \
    RATIOS_CONFIG_PATH=/app/config/ratios.yaml \
    SP500_CONFIG_PATH=/app/config/sp500.yaml \
    ANALYTICS_CONFIG_PATH=/app/config/analytics.yaml \
    LEGAL_CONFIG_PATH=/app/config/legal.yaml \
    STATIC_DIR=/app/static

COPY backend/pyproject.toml backend/uv.lock backend/.python-version ./
RUN uv sync --frozen --no-dev --no-install-project

COPY backend/app ./app
COPY prompts /app/prompts
COPY config /app/config
COPY --from=frontend-builder /frontend/dist /app/static

RUN mkdir -p /app/data

EXPOSE 8000

CMD ["uv", "run", "--no-dev", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
