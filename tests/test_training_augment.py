from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import pytest

from training import augment
from training.data import TARGET, Splits


def frame(rows: list[tuple[str, int]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "URL": [url for url, _ in rows],
            "Domain": [url for url, _ in rows],
            TARGET: [y for _, y in rows],
        }
    )


@pytest.fixture
def splits() -> Splits:
    train = frame(
        [
            ("https://www.shop-one.com", 0),
            ("https://www.shop-two.com", 0),
            ("https://www.apple.com", 0),
            ("https://www.page-with-path.com/news", 0),
            ("http://evil-one.test/login", 1),
            ("https://secure-pay.test", 1),
        ]
    )
    val = frame([("https://www.in-val.com", 0), ("http://val-phish.test/x", 1)])
    test = frame([("https://www.in-test.com", 0), ("http://test-phish.test/x", 1)])
    return Splits(train=train, val=val, test=test)


@pytest.fixture
def fake_tranco(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    domains = [
        "good-site.com",
        "mail.good-site2.org",
        "github.com",
        "docs.github.com",
        "apple.com",
        "foo.github.io",
        "something.web.app",
        "in-val.com",
        "sub.in-test.com",
        "evil-one.test",
        "secure-pay.test",
        "cdn.val-phish.test",
    ]
    monkeypatch.setattr(augment, "top_domains", lambda: {d: i for i, d in enumerate(domains, 1)})
    return domains


def test_synthetic_path_is_deterministic():
    first = [augment.synthetic_path(np.random.default_rng(7)) for _ in range(5)]
    second = [augment.synthetic_path(np.random.default_rng(7)) for _ in range(5)]

    assert first == second


def test_synthetic_paths_are_valid_and_varied():
    rng = np.random.default_rng(1)
    paths = [augment.synthetic_path(rng) for _ in range(2000)]

    for path in paths:
        parsed = urlsplit(f"https://example.test{path}")
        assert path.startswith("/")
        assert " " not in path
        assert parsed.netloc == "example.test"
    assert len(set(paths)) > 500
    # Вход есть у настоящих сайтов: слово в пути не должно быть признаком одного класса
    assert any("login" in path for path in paths)
    assert any("signin" in path for path in paths)
    assert any("account" in path for path in paths)
    assert any(path.count("/") >= 3 for path in paths)
    assert {".html", ".php", ".aspx"} <= {path[path.rfind(".") :] for path in paths if "." in path}


def test_eligible_domains_skip_holdout_platforms_data_and_phishing(splits, fake_tranco):
    eligible = augment.eligible_tranco_domains(splits)

    assert eligible == ["good-site.com", "mail.good-site2.org"]


def test_augment_leaves_val_and_test_untouched(splits, fake_tranco):
    result = augment.augment_splits(splits, augment.AugmentConfig())

    assert result.splits.val is splits.val
    assert result.splits.test is splits.test


def test_augment_adds_only_legit_rows_and_keeps_original_train(splits, fake_tranco):
    result = augment.augment_splits(splits, augment.AugmentConfig(path_share=1.0, tranco_paths=2))
    train = result.splits.train
    added = train.iloc[len(splits.train) :]

    assert train.iloc[: len(splits.train)]["URL"].tolist() == splits.train["URL"].tolist()
    assert (added[TARGET] == 0).all()
    # Фишинг не размножается
    assert train[TARGET].sum() == splits.train[TARGET].sum()
    assert result.counts["tranco_domains"] == 2
    assert result.counts["tranco_rows"] == 2 * (1 + 2)


def test_augment_copies_only_bare_legit_urls_outside_holdout(splits, fake_tranco):
    result = augment.augment_splits(splits, augment.AugmentConfig(path_share=1.0, tranco_paths=0))
    added = result.splits.train["URL"].iloc[len(splits.train) :].tolist()
    copies = [url for url in added if url.startswith(("https://www.shop", "https://www.apple"))]

    assert len(copies) == 2
    assert all(
        url.startswith(("https://www.shop-one.com/", "https://www.shop-two.com/")) for url in copies
    )
    # URL с путём не получает второй путь
    assert not any("page-with-path.com/news/" in url for url in added)
    assert not any("apple" in url for url in added)


def test_augment_is_reproducible(splits, fake_tranco):
    config = augment.AugmentConfig()

    first = augment.augment_splits(splits, config).splits.train
    second = augment.augment_splits(splits, config).splits.train

    assert first["URL"].tolist() == second["URL"].tolist()


def test_zero_share_adds_no_path_copies(splits, fake_tranco):
    result = augment.augment_splits(splits, augment.AugmentConfig(path_share=0.0, tranco_paths=0))

    assert result.counts["path_copies"] == 0


def test_hosts_strip_scheme_www_port_and_login():
    hosts = augment._hosts(["https://www.A.com:8080/x", "http://user@b.org/path?q=1"])

    assert hosts.tolist() == ["a.com", "b.org"]


def test_holdout_list_has_about_fifteen_known_domains():
    assert 12 <= len(augment.HOLDOUT_DOMAINS) <= 20
    assert {"github.com", "python.org", "wikipedia.org"} <= augment.HOLDOUT_DOMAINS
