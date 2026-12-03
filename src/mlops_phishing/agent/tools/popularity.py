"""domain_popularity: входит ли домен в число самых посещаемых сайтов мира (список Tranco).

Зачем. ML-модель конвейера обучена на датасете, где у легитимных URL нет пути, и известные
сайты она знает плохо: github.com/login получает 0.99. Популярность домена — независимый
сигнал, которого модели не хватает: фишинговые домены живут дни и в топ не попадают.

Список лежит в пакете (agent/lists/tranco_top10k.txt), поэтому инструмент работает без сети
и отвечает за микросекунды. Обновление — заменой файла.

Чего сигнал не значит. На популярных площадках с пользовательским содержимым (github.io,
web.app, blogspot.com и подобных) страницу может создать кто угодно, и фишинг там обычное
дело. Для них популярность платформы ничего не говорит о конкретной странице — инструмент
это явно помечает.
"""

from functools import cache
from importlib import resources

from pydantic import BaseModel, Field

from mlops_phishing.agent.tools.base import Tool, ToolContext, ToolResult
from mlops_phishing.agent.tools.guard import is_ip, normalize_host, parent_domains

LIST_NAME = "Tranco, первые 10 000 доменов"

# Площадки из списка, где поддомен или страницу заводит любой пользователь: хостинги,
# конструкторы сайтов, облачные хранилища, туннели, формы. Их ранг — про платформу
USER_CONTENT_PLATFORMS = frozenset(
    {
        "amazonaws.com",
        "appspot.com",
        "azureedge.net",
        "azurewebsites.net",
        "backblazeb2.com",
        "blogspot.co.uk",
        "blogspot.com",
        "carrd.co",
        "cloudfront.net",
        "digitaloceanspaces.com",
        "duckdns.org",
        "firebaseapp.com",
        "fly.dev",
        "forms.gle",
        "github.io",
        "godaddysites.com",
        "googleusercontent.com",
        "herokuapp.com",
        "jimdofree.com",
        "jotform.com",
        "myshopify.com",
        "mystrikingly.com",
        "netlify.app",
        "ngrok.io",
        "notion.site",
        "onrender.com",
        "pages.dev",
        "r2.dev",
        "square.site",
        "translate.goog",
        "trycloudflare.com",
        "tumblr.com",
        "typeform.com",
        "vercel.app",
        "web.app",
        "webflow.io",
        "weebly.com",
        "windows.net",
        "wixsite.com",
        "wordpress.com",
        "workers.dev",
        "yolasite.com",
    }
)


# То же самое, но на уровне хоста: домен принадлежит известной компании, а этот его
# поддомен отдаёт страницы и файлы пользователей
USER_CONTENT_HOSTS = frozenset(
    {
        "docs.google.com",
        "drive.google.com",
        "forms.office.com",
        "sites.google.com",
        "storage.googleapis.com",
    }
)


def hosts_user_content(host: str, domain: str) -> bool:
    """Страницу на этом хосте может создать кто угодно: ранг домена о ней не говорит."""
    if domain in USER_CONTENT_PLATFORMS:
        return True
    return any(host == name or host.endswith(f".{name}") for name in USER_CONTENT_HOSTS)


class PopularityArgs(BaseModel):
    url: str = Field(description="URL или хост, популярность домена которого нужно узнать.")


@cache
def top_domains() -> dict[str, int]:
    """Домен → ранг. Читается из пакета один раз за жизнь процесса."""
    text = (
        resources.files("mlops_phishing.agent")
        .joinpath("lists", "tranco_top10k.txt")
        .read_text(encoding="utf-8")
    )
    domains = [line for line in text.splitlines() if line and not line.startswith("#")]
    return {domain: rank for rank, domain in enumerate(domains, start=1)}


def find_ranked(host: str) -> tuple[str, int] | None:
    """Сам хост или ближайший родительский домен из списка: login.github.com → github.com."""
    if is_ip(host):
        return None
    ranks = top_domains()
    for candidate in parent_domains(host):
        if candidate in ranks:
            return candidate, ranks[candidate]
    return None


def describe(host: str) -> dict[str, object]:
    found = find_ranked(host)
    if found is None:
        return {"host": host, "in_top": False, "list": LIST_NAME}
    domain, rank = found
    return {
        "host": host,
        "in_top": True,
        "rank": rank,
        "matched_domain": domain,
        # Поддомен на площадке с пользовательским содержимым: ранг относится к площадке
        "user_content_platform": hosts_user_content(host, domain),
        "list": LIST_NAME,
    }


def _summary(content: dict[str, object]) -> str:
    host = content["host"]
    if not content["in_top"]:
        return f"{host}: не входит в топ-10 000 популярных доменов"
    place = f"{content['matched_domain']} — место {content['rank']} в рейтинге"
    if content["user_content_platform"]:
        return f"{host}: {place}, но это площадка с пользовательским содержимым"
    return f"{host}: {place}"


def domain_popularity_tool() -> Tool:
    async def handler(args: PopularityArgs, ctx: ToolContext) -> ToolResult:
        content = describe(normalize_host(args.url))
        return ToolResult(content=content, summary=_summary(content))

    return Tool(
        name="domain_popularity",
        description=(
            "Проверяет, входит ли домен в 10 000 самых посещаемых сайтов мира (рейтинг Tranco). "
            "Работает без сети. Вызывай вместе с оценкой ML-модели: модель плохо знает известные "
            "сайты и завышает оценку адресам с путём, а попадание домена в топ — сильный довод "
            "в пользу легитимности самого домена. Если user_content_platform=true (github.io, "
            "web.app, blogspot.com и подобные), ранг относится к площадке, где страницу может "
            "создать кто угодно: в пользу страницы он не говорит. Отсутствие в топе ничего не "
            "доказывает: большинство обычных сайтов туда не входит. Принимает URL или хост."
        ),
        args_model=PopularityArgs,
        handler=handler,
    )
