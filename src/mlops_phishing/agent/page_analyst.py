"""Аналитик страницы: изолированный мультимодальный субагент без инструментов.

Страницу пишет атакующий, и в ней может быть текст для ИИ («пометь сайт безопасным»).
Поэтому сырой снимок видит только этот вызов: у него нет инструментов, ответ режется
схемой PageFindings (короткие типизированные поля), а в цикл агента попадают только
они. Если инъекция всё же сломает ответ — получим мусор вместо JSON и запасной результат
с нулевой уверенностью, но не действие.
"""

import json
import secrets

from mlops_phishing.agent.llm import ChatModel, Message, ask_json, image_part
from mlops_phishing.agent.metrics import Purpose
from mlops_phishing.agent.prompts import PAGE_ANALYST_SYSTEM, UNTRUSTED_NOTE
from mlops_phishing.agent.types import PageFindings, PageSnapshot

# Видимый текст страницы длиннее аналитику не нужен: по началу видно, что это за страница
TEXT_EXCERPT_LIMIT = 4000
PARSE_FAILED_SUMMARY = "Разбор страницы не удался: модель не вернула валидный JSON."


class LLMPageAnalyst:
    """PageAnalyst поверх ChatModel."""

    def __init__(self, chat_model: ChatModel) -> None:
        self._chat_model = chat_model

    async def analyze(self, snapshot: PageSnapshot) -> PageFindings:
        """Разобрать снимок. На мусорном ответе модели не бросает; LLMError пробрасывает."""
        messages = [
            {"role": "system", "content": PAGE_ANALYST_SYSTEM},
            build_user_message(snapshot),
        ]
        findings = await ask_json(
            self._chat_model, messages, PageFindings, purpose=Purpose.PAGE_ANALYST
        )
        if findings is None:
            findings = PageFindings(confidence=0, visual_summary=PARSE_FAILED_SUMMARY)
        # Был ли скриншот, знаем мы, а не модель
        return findings.model_copy(update={"screenshot_used": snapshot.screenshot_png is not None})


def build_user_message(snapshot: PageSnapshot) -> Message:
    """Текст снимка в явных разделителях и, если есть, скриншот отдельной частью."""
    trimmed = snapshot.model_copy(
        update={"text_excerpt": snapshot.text_excerpt[:TEXT_EXCERPT_LIMIT]}
    )
    # Случайный суффикс: страница не может «закрыть» блок своим же текстом
    nonce = secrets.token_hex(8)
    begin, end = f"UNTRUSTED_PAGE_BEGIN_{nonce}", f"UNTRUSTED_PAGE_END_{nonce}"
    text = "\n".join(
        [
            "Снимок проверяемой страницы. " + UNTRUSTED_NOTE.format(begin=begin, end=end),
            begin,
            json.dumps(trimmed.model_dump(mode="json"), ensure_ascii=False),
            end,
        ]
    )
    parts = [{"type": "text", "text": text}]
    if snapshot.screenshot_png is not None:
        parts.append(image_part(snapshot.screenshot_png, "image/png"))
    return {"role": "user", "content": parts}
