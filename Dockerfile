# syntax=docker/dockerfile:1
# The service's image (#51): the agent of stage 3 behind FastAPI (src/api/app.py).
#   docker compose up --build        # api + redis + qdrant, see compose.yaml
# Two stages: the builder has uv and installs exactly uv.lock into /app/.venv; the image keeps
# only that .venv and the code, on the same Python, without uv.

FROM ghcr.io/astral-sh/uv:0.12.19-python3.14-trixie-slim AS builder
# bytecode now, not at the first start; copy from the cache mount, which links cannot cross;
# no dev tools (pytest, mypy); the Python of the base image, never a download
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_DEV=1 UV_PYTHON_DOWNLOADS=0
WORKDIR /app
# The dependencies first, from the lock alone: a change of the code does not reinstall them.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-install-project
# The code last (.dockerignore keeps secrets, .venv and the farmers' data out).
COPY . /app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked

FROM python:3.14-slim-trixie
RUN groupadd --system --gid 999 garman \
    && useradd --system --gid 999 --uid 999 --create-home garman
COPY --from=builder --chown=garman:garman /app /app
WORKDIR /app
USER garman
# The folders the volumes of compose.yaml are mounted on, made here so a new volume is the
# user's, not root's: the farmers' contracts, their memory, reminders and traces, the models.
RUN mkdir -p data/raw/farmers data/memory data/outbox data/traces /home/garman/.cache/fastembed
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
EXPOSE 8000
# Exec form: uvicorn is PID 1 and gets the SIGTERM of `docker stop` itself, so it finishes the
# open requests (up to 30 s, as make serve) before the farmers' MCP servers close.
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000", \
     "--timeout-graceful-shutdown", "30"]
