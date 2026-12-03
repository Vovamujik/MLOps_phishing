"""domain_popularity: рейтинг Tranco из пакета, без сети."""

import pytest

from mlops_phishing.agent.tools.base import ToolContext
from mlops_phishing.agent.tools.popularity import (
    USER_CONTENT_PLATFORMS,
    PopularityArgs,
    domain_popularity_tool,
    find_ranked,
    top_domains,
)


async def call(url: str):
    return await domain_popularity_tool().handler(PopularityArgs(url=url), ToolContext("s"))


def test_list_is_packaged_and_ranked_from_one():
    ranks = top_domains()

    assert len(ranks) == 10_000
    assert ranks["google.com"] == 1
    assert sorted(ranks.values()) == list(range(1, 10_001))
    # Строки-комментарии в ранги не попали
    assert not any(domain.startswith("#") for domain in ranks)


def test_every_listed_platform_is_in_the_list():
    # Иначе запись в USER_CONTENT_PLATFORMS мёртвая: такой домен никогда не будет найден
    assert set(top_domains()) >= USER_CONTENT_PLATFORMS


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("github.com", "github.com"),
        ("gist.github.com", "github.com"),
        ("login.secure.github.com", "github.com"),
        ("github.com.evil-login.test", None),
        ("githuub.com", None),
        ("140.82.121.4", None),
    ],
)
def test_host_is_matched_by_itself_or_parent_domain(host, expected):
    found = find_ranked(host)

    assert (found[0] if found else None) == expected


async def test_popular_domain_reports_rank():
    result = await call("https://github.com/login?next=/")

    assert result.ok
    assert result.content["host"] == "github.com"
    assert result.content["in_top"] is True
    assert result.content["matched_domain"] == "github.com"
    assert result.content["rank"] == top_domains()["github.com"]
    assert result.content["user_content_platform"] is False
    assert result.summary.startswith("github.com: github.com — место ")


async def test_user_content_platform_is_flagged():
    result = await call("https://paypal-verify.web.app/login")

    assert result.content["in_top"] is True
    assert result.content["matched_domain"] == "web.app"
    assert result.content["user_content_platform"] is True
    assert "площадка с пользовательским содержимым" in result.summary


async def test_unknown_domain_is_not_in_top():
    result = await call("http://sevkredit-online.secure-login-verify.test:8080/")

    assert result.content == {
        "host": "sevkredit-online.secure-login-verify.test",
        "in_top": False,
        "list": "Tranco, первые 10 000 доменов",
    }
    assert "не входит в топ" in result.summary


@pytest.mark.parametrize(
    "host", ["sites.google.com", "docs.google.com", "x.storage.googleapis.com"]
)
async def test_user_content_host_of_a_known_company_is_flagged(host):
    result = await call(f"https://{host}/view/secure-login")

    assert result.content["in_top"] is True
    assert result.content["user_content_platform"] is True


async def test_other_hosts_of_the_same_company_are_not_flagged():
    result = await call("https://accounts.google.com/signin")

    assert result.content["matched_domain"] == "google.com"
    assert result.content["user_content_platform"] is False
