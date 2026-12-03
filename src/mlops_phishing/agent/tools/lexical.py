"""explain_url_features: признаки URL, на которых обучена модель, и красные флаги словами.

Без сети: считается только по строке URL. Признаки берутся из `features.url_features`, то
есть те самые 12 чисел, что видит модель, поэтому объяснение не расходится со скорингом.
"""

from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from mlops_phishing.agent.tools.base import Tool, ToolContext, ToolResult
from mlops_phishing.agent.tools.guard import normalize_host
from mlops_phishing.features import normalize_urls, url_features

# Пороги выбраны по здравому смыслу, а не подогнаны под данные: это подсказка для
# человека, а не второй классификатор. Легитимные домены редко глубже трёх поддоменов,
# с двумя дефисами в хосте и длиннее ~75 символов (адреса длиннее обрезаются в письмах)
MAX_SUBDOMAINS = 3
MAX_HOST_HYPHENS = 2
MAX_URL_LENGTH = 75

_FLAGS = ("is_ip", "has_punycode", "has_login", "has_verify", "has_account", "free_hosting")
_RATIOS = ("digit_ratio", "special_ratio")


class ExplainArgs(BaseModel):
    url: str = Field(description="Проверяемый URL целиком, например http://paypa1-login.example/x.")


def readable(features: dict[str, float]) -> dict[str, Any]:
    """Признаки в человеческих типах: флаги — bool, доли — округлены, счётчики — int."""
    return {
        name: bool(value) if name in _FLAGS else round(value, 3) if name in _RATIOS else int(value)
        for name, value in features.items()
    }


def red_flags(features: dict[str, float]) -> list[str]:
    flags: list[str] = []
    if features["is_ip"]:
        flags.append("Вместо доменного имени используется IP-адрес")
    if features["has_punycode"]:
        flags.append("В хосте есть punycode (xn--): возможна подмена букв похожими символами")
    words = [
        word for word, key in (("login", "has_login"), ("verify", "has_verify")) if features[key]
    ] + (["account"] if features["has_account"] else [])
    if words:
        flags.append(f"В URL есть слова, типичные для фишинга: {', '.join(words)}")
    if features["free_hosting"]:
        flags.append("Бесплатный хостинг, на котором легко поднять фишинговую страницу")
    if features["subdomains"] >= MAX_SUBDOMAINS:
        flags.append(
            f"Много поддоменов ({int(features['subdomains'])}): настоящий бренд прячут в середине"
        )
    if features["host_hyphens"] >= MAX_HOST_HYPHENS:
        flags.append(
            f"Дефисы в хосте ({int(features['host_hyphens'])}): бренд склеивают со словами"
        )
    if features["length"] > MAX_URL_LENGTH:
        flags.append(f"Очень длинный URL ({int(features['length'])} символов)")
    return flags


async def handler(args: ExplainArgs, ctx: ToolContext) -> ToolResult:
    features = url_features(pd.Series([args.url])).iloc[0].to_dict()
    flags = red_flags(features)
    return ToolResult(
        content={
            "host": normalize_host(args.url),
            "normalized_url": str(normalize_urls([args.url])[0]),
            "features": readable(features),
            "red_flags": flags,
        },
        summary=f"Признаки URL: красных флагов {len(flags)}",
    )


def explain_url_features_tool() -> Tool:
    return Tool(
        name="explain_url_features",
        description=(
            "Разбирает сам URL без обращения в сеть: считает те 12 признаков, на которых обучена "
            "ML-модель (длина, доля цифр, поддомены, IP вместо домена, punycode, слова "
            "login/verify/account, бесплатный хостинг), и называет красные флаги словами. "
            "Вызывай для любого URL, чтобы объяснить, почему адрес выглядит подозрительно. "
            "Возвращает хост, нормализованный URL, значения признаков и список красных флагов."
        ),
        args_model=ExplainArgs,
        handler=handler,
    )
