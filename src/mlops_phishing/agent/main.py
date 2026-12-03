"""Точка входа сервиса агента: `uvicorn mlops_phishing.agent.main:app`.

Отдельный модуль, чтобы service.py не зависел от реализаций: он знает только протоколы,
а здесь к нему подключается настоящая сборка (LLM-шлюз, Postgres, браузер).
"""

from mlops_phishing.agent.factory import open_runtime
from mlops_phishing.agent.service import create_app

app = create_app(open_runtime)
