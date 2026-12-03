"""Дополнение обучающей выборки: легитимные URL с путями и известные домены из Tranco.

Зачем. В PhiUSIIL у легитимных URL нет пути, а у фишинга он почти всегда есть, и модель
учит правило «есть путь → фишинг»: github.com/login получает 0.998. Дополнение показывает
ей легитимные страницы с путями и известные домены. Синтетика лечит утечку пути и знание
известных доменов, но не заменяет настоящих легитимных данных.

Дополняется только train. Val и test остаются как есть, поэтому метрики на них сравнимы
с вариантами без дополнения.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mlops_phishing.agent.tools.popularity import USER_CONTENT_PLATFORMS, top_domains
from mlops_phishing.features import extract_hosts, normalize_urls
from training.data import SEED, TARGET, Splits

# Известные домены, которых в дополнении нет намеренно, вместе с поддоменами: на них
# проверяется обобщение. Если модель права только там, где видела домен в списке,
# она заучила список, а не научилась отличать путь от фишинга
HOLDOUT_DOMAINS = frozenset(
    {
        "github.com",
        "python.org",
        "wikipedia.org",
        "stackoverflow.com",
        "mozilla.org",
        "apple.com",
        "yandex.ru",
        "habr.com",
        "kernel.org",
        "debian.org",
        "nytimes.com",
        "bbc.co.uk",
        "arxiv.org",
        "gitlab.com",
        "npmjs.com",
    }
)

# Обычная лексика для путей. Намеренно без слов-подсказок фишинга: login, verify, secure
# встречаются в путях отдельными шаблонами, а не в общем словаре
WORDS = (
    "news", "article", "story", "guide", "review", "report", "update", "release", "travel",
    "recipe", "garden", "music", "movie", "sport", "weather", "health", "science", "history",
    "design", "market", "team", "project", "event", "photo", "video", "download", "support",
    "service", "catalog", "category", "tutorial", "course", "lesson", "city", "family", "book",
    "magazine", "forum", "topic", "overview", "summary", "install", "version", "reference",
    "manual", "api", "tools", "partners",
)  # fmt: skip

# Вход есть у каждого настоящего сайта, поэтому login/signin/account встречаются и среди
# легитимных путей. Сигналом фишинга должно остаться слово в хосте, а не в пути
FIXED_PATHS = (
    "/about",
    "/contact",
    "/login",
    "/signin",
    "/signup",
    "/account",
    "/account/settings",
    "/help",
    "/pricing",
    "/careers",
    "/privacy",
    "/users/login",
    "/account/login",
)
EXTENSIONS = (".html", ".php", ".aspx")
MONTHS = tuple(f"{month:02d}" for month in range(1, 13))
SECTIONS = ("docs", "blog", "news", "products", "support", "en", "shop", "wiki")


def _word(rng: np.random.Generator) -> str:
    return str(rng.choice(WORDS))


def _slug(rng: np.random.Generator, count: int) -> str:
    return "-".join(_word(rng) for _ in range(count))


def _nested(rng: np.random.Generator) -> str:
    """Вложенные каталоги глубиной от 1 до 4, иногда с расширением в конце."""
    parts = [_word(rng) for _ in range(int(rng.integers(1, 5)))]
    if rng.random() < 0.5:
        parts[-1] += str(rng.choice(EXTENSIONS))
    return "/" + "/".join(parts)


_TEMPLATES: tuple[Callable[[np.random.Generator], str], ...] = (
    # Фиксированные пути с login/signin/account выпадают чаще остальных шаблонов
    lambda rng: str(rng.choice(FIXED_PATHS)),
    lambda rng: str(rng.choice(FIXED_PATHS)),
    lambda rng: f"/products/{rng.integers(1, 100000)}",
    lambda rng: f"/blog/{rng.integers(2005, 2026)}/{rng.choice(MONTHS)}/{_slug(rng, 3)}",
    lambda rng: f"/docs/{_word(rng)}/{_word(rng)}.html",
    lambda rng: f"/search?q={_word(rng)}",
    lambda rng: f"/en/news/{_slug(rng, 2)}-{rng.integers(1, 100000)}",
    lambda rng: f"/user/{_word(rng)}",
    lambda rng: f"/{rng.choice(SECTIONS)}/{_word(rng)}{rng.choice(EXTENSIONS)}",
    _nested,
    _nested,
)


def synthetic_path(rng: np.random.Generator) -> str:
    """Путь, каким выглядит страница обычного сайта: начинается с /, без пробелов."""
    return _TEMPLATES[int(rng.integers(len(_TEMPLATES)))](rng)


def _hosts(urls: Iterable[str]) -> pd.Series:
    """Хосты в нижнем регистре, без схемы, www., логина и порта."""
    hosts = pd.Series(extract_hosts(urls), dtype=str).str.lower()
    return hosts.str.rsplit("@", n=1).str[-1].str.replace(r":\d+$", "", regex=True)


def _suffixes(host: str) -> list[str]:
    """Хост и его родительские домены, пока в них не меньше двух меток: a.b.c → a.b.c, b.c."""
    labels = host.split(".")
    return [".".join(labels[i:]) for i in range(max(len(labels) - 1, 1))]


def _under(domain: str, parents: frozenset[str] | set[str]) -> bool:
    """Домен сам из набора или лежит под доменом из набора."""
    return any(suffix in parents for suffix in _suffixes(domain))


def eligible_tranco_domains(splits: Splits) -> list[str]:
    """Домены Tranco, которые можно добавить в train как легитимные.

    Исключаются: отложенные домены, площадки с пользовательским содержимым, домены из val
    и test (сплит по доменам не должен нарушаться) и домены фишинговых хостов датасета.
    Блокирует сам хост домена или его родитель в данных (x.com в данных закрывает и
    mail.x.com из списка). Обратно не блокируем: docs.google.com среди фишинга, а
    google.com в списке остаётся, иначе самый известный домен выпал бы из дополнения.
    """
    held_out = pd.concat([splits.val["URL"], splits.test["URL"]])
    phishing = pd.concat([part.loc[part[TARGET] == 1, "URL"] for _, part in splits.named()])
    blocked_hosts = set(_hosts(held_out)) | set(_hosts(phishing))

    return [
        domain
        for domain in top_domains()
        if not _under(domain, HOLDOUT_DOMAINS)
        and not _under(domain, USER_CONTENT_PLATFORMS)
        and not _under(domain, blocked_hosts)
    ]


@dataclass(frozen=True)
class AugmentConfig:
    # Доля легитимных главных страниц train, для которых добавляется копия с путём
    path_share: float = 0.5
    # Сколько URL с синтетическим путём добавляется на каждый домен Tranco
    tranco_paths: int = 2
    seed: int = SEED


@dataclass(frozen=True)
class Augmented:
    splits: Splits
    # Для логов: сколько строк добавили и откуда
    counts: dict[str, int]


def _rows(urls: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"URL": urls, "Domain": _hosts(urls).tolist(), TARGET: 0})


def _legit_copies_with_path(
    train: pd.DataFrame, config: AugmentConfig, rng: np.random.Generator
) -> pd.DataFrame:
    """Копии части легитимных главных страниц train с синтетическим путём."""
    legit = train.loc[train[TARGET] == 0, "URL"]
    # Только главные страницы: к URL, у которого путь уже есть, второй путь не дописываем
    bare = legit[normalize_urls(legit) == extract_hosts(legit)]
    allowed = ~_hosts(bare).map(lambda host: _under(host, HOLDOUT_DOMAINS)).to_numpy()
    chosen = bare[allowed & (rng.random(len(bare)) < config.path_share)]
    return _rows([url.rstrip("/") + synthetic_path(rng) for url in chosen])


def _tranco_rows(
    domains: list[str], config: AugmentConfig, rng: np.random.Generator
) -> pd.DataFrame:
    urls = [f"https://{domain}" for domain in domains]
    urls += [
        f"https://{domain}{synthetic_path(rng)}"
        for domain in domains
        for _ in range(config.tranco_paths)
    ]
    return _rows(urls)


def augment_splits(splits: Splits, config: AugmentConfig) -> Augmented:
    """Возвращает splits с дополненным train; val и test те же объекты."""
    rng = np.random.default_rng(config.seed)
    domains = eligible_tranco_domains(splits)
    copies = _legit_copies_with_path(splits.train, config, rng)
    tranco = _tranco_rows(domains, config, rng)
    train = pd.concat([splits.train, copies, tranco], ignore_index=True)
    train = train.drop_duplicates(subset="URL").reset_index(drop=True)
    counts = {
        "path_copies": len(copies),
        "tranco_domains": len(domains),
        "tranco_rows": len(tranco),
        "train_rows_original": len(splits.train),
    }
    return Augmented(Splits(train=train, val=splits.val, test=splits.test), counts)
