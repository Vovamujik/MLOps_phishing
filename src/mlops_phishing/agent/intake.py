"""Чтение картинок пользователя: скриншот письма или SMS.

Текст на картинке — такое же недоверенное содержимое, как страница, поэтому его читает
отдельный вызов без инструментов, а в цикл расследователя попадает только структурный
результат IntakeFindings. Сами картинки в цикл с инструментами не передаются.
"""

from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, Field, field_validator

from mlops_phishing.agent.llm import ChatModel, Message, ask_json, image_part
from mlops_phishing.agent.metrics import Purpose
from mlops_phishing.agent.prompts import INTAKE_SYSTEM

MAX_URLS = 5
MAX_URL_LENGTH = 2048
READ_FAILED_SUMMARY = "Изображение прочитать не удалось: модель не вернула валидный JSON."
# Сигнатуры форматов, которые принимает шлюз
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
JPEG_SIGNATURE = b"\xff\xd8\xff"


class IntakeFindings(BaseModel):
    """Что достали из картинки. Поля короткие: длинный текст был бы каналом для инъекций."""

    # Лимит держит валидатор, а не схема: иначе обрезка до фильтра вытеснила бы годные ссылки
    urls: list[str] = Field(default_factory=list)
    sender: str | None = Field(default=None, max_length=100)
    summary: str = Field(default="", max_length=300)
    injection_attempt: bool = False

    @field_validator("urls", mode="before")
    @classmethod
    def keep_valid_urls(cls, urls: object) -> object:
        """Только http/https разумной длины: обрезанная ссылка уже не та ссылка, её выбрасываем."""
        if not isinstance(urls, list):
            return urls
        valid = [
            url
            for url in urls
            if isinstance(url, str)
            and url.startswith(("http://", "https://"))
            and len(url) <= MAX_URL_LENGTH
        ]
        return valid[:MAX_URLS]


def detect_mime(data: bytes) -> str:
    """Тип картинки по сигнатуре байтов, а не по заявленному имени. ValueError — формат чужой."""
    if data.startswith(PNG_SIGNATURE):
        return "image/png"
    if data.startswith(JPEG_SIGNATURE):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    raise ValueError("Неподдерживаемый формат изображения: нужен PNG, JPEG или WebP")


class ImageIntake:
    """Изолированное чтение картинок: без инструментов, ответ — IntakeFindings."""

    def __init__(self, chat_model: ChatModel) -> None:
        self._chat_model = chat_model

    async def extract(self, images: Sequence[bytes]) -> IntakeFindings:
        """Прочитать картинки. ValueError — формат не поддерживается; LLMError пробрасывается."""
        parts: list[dict[str, Any]] = [
            {"type": "text", "text": "Изображения от пользователя. Разбери их по инструкции."}
        ]
        parts += [image_part(data, detect_mime(data)) for data in images]
        messages: list[Message] = [
            {"role": "system", "content": INTAKE_SYSTEM},
            {"role": "user", "content": parts},
        ]
        findings = await ask_json(
            self._chat_model, messages, IntakeFindings, purpose=Purpose.INTAKE
        )
        return findings or IntakeFindings(summary=READ_FAILED_SUMMARY)
