# syntax=docker/dockerfile:1

FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Только зависимости: слой кэшируется, пока не меняется uv.lock
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# Код и сам пакет
COPY README.md ./
COPY src/ ./src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable

# --- Агент: тот же код плюс зависимости группы agent и браузер Chromium -------------
# Собирается только явно: docker build --target agent. Образ приложения (последняя стадия
# файла, она же по умолчанию) этих зависимостей и браузера не получает
FROM builder AS agent-builder
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --group agent --no-editable

FROM python:3.12-slim AS agent

# Браузер в общедоступном каталоге: ставится от root, запускается от appuser.
# --only-shell: headless-сборка без полного Chrome, заметно меньше
ENV PLAYWRIGHT_BROWSERS_PATH=/ms-playwright \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY --from=agent-builder /app/.venv /app/.venv
# libatomic1 нужна node из драйвера Playwright: в slim её нет, и сам install не запускается.
# --with-deps тянет системные библиотеки Chromium через apt; списки пакетов в слое не оставляем
RUN apt-get update && apt-get install -y --no-install-recommends libatomic1 \
    && playwright install --with-deps --only-shell chromium \
    && rm -rf /var/lib/apt/lists/* \
    && chmod -R a+rX /ms-playwright

RUN useradd --create-home --uid 1000 appuser

ARG GIT_COMMIT=unknown
ARG BUILD_TIME=unknown
ENV GIT_COMMIT=${GIT_COMMIT} \
    BUILD_TIME=${BUILD_TIME}

USER 1000:1000
EXPOSE 8010

# Liveness только через /healthz: он не ходит ни в LLM, ни в базу
HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8010/healthz', timeout=2).status == 200 else 1)"]

CMD ["uvicorn", "mlops_phishing.agent.main:app", "--host", "0.0.0.0", "--port", "8010"]

# --- Образ приложения (API, воркер, источник). Стадия по умолчанию: последняя в файле ---
FROM python:3.12-slim AS runtime

RUN useradd --create-home --uid 1000 appuser

WORKDIR /app
COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Метаданные сборки: в конце, чтобы не ломать кэш слоёв выше
ARG GIT_COMMIT=unknown
ARG BUILD_TIME=unknown
ENV GIT_COMMIT=${GIT_COMMIT} \
    BUILD_TIME=${BUILD_TIME}

USER 1000:1000
EXPOSE 8000

# Liveness только через /healthz
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2).status == 200 else 1)"]

CMD ["uvicorn", "mlops_phishing.app:app", "--host", "0.0.0.0", "--port", "8000"]
