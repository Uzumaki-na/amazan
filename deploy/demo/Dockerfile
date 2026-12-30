FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY offline/pyproject.toml offline/
COPY core/pyproject.toml core/
COPY api/pyproject.toml api/
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --package api --no-dev --no-install-workspace

FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
COPY --from=build /app/.venv .venv
COPY core core
COPY api api
USER 10001:10001
HEALTHCHECK --interval=10s --timeout=4s --start-period=12s CMD ["python","-c","import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready',timeout=3)"]
CMD [".venv/bin/python","-m","uvicorn","api.demo:app","--host","0.0.0.0","--port","8000"]
