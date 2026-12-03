import numpy as np
import pandas as pd
import pytest

from mlops_phishing.agent.tools.popularity import USER_CONTENT_PLATFORMS, find_ranked
from mlops_phishing.features import extract_hosts, normalize_urls
from training import sanity
from training.augment import HOLDOUT_DOMAINS, _hosts, _under
from training.evaluation import pr_auc_without_path


@pytest.fixture(scope="module")
def sanity_set() -> pd.DataFrame:
    return sanity.load_sanity()


def has_path(url: str) -> bool:
    return normalize_urls([url])[0] != extract_hosts([url])[0]


def test_sanity_set_has_expected_size_and_groups(sanity_set):
    counts = sanity_set["group"].value_counts().to_dict()

    assert 60 <= len(sanity_set) <= 80
    assert set(counts) == {*sanity.LEGIT_GROUPS, sanity.PHISH_GROUP}
    assert min(counts.values()) >= 10
    assert (sanity_set["label"] == (sanity_set["group"] == "phish_like")).all()
    assert sanity_set["note"].notna().all()


def test_holdout_group_is_holdout_domains_with_path(sanity_set):
    part = sanity_set[sanity_set["group"] == "legit_holdout_path"]

    assert all(_under(host, HOLDOUT_DOMAINS) for host in _hosts(part["url"]))
    assert all(has_path(url) for url in part["url"])


def test_known_path_group_is_ranked_domains_outside_holdout_and_platforms(sanity_set):
    part = sanity_set[sanity_set["group"] == "legit_known_path"]

    for url, host in zip(part["url"], _hosts(part["url"]), strict=True):
        found = find_ranked(host)
        assert found is not None, url
        assert not _under(host, HOLDOUT_DOMAINS)
        assert found[0] not in USER_CONTENT_PLATFORMS
        assert has_path(url)


def test_bare_group_has_no_path_and_phish_group_is_not_a_known_site(sanity_set):
    bare = sanity_set[sanity_set["group"] == "legit_bare"]
    phish = sanity_set[sanity_set["group"] == "phish_like"]

    assert not any(has_path(url) for url in bare["url"])
    assert any(_under(host, HOLDOUT_DOMAINS) for host in _hosts(bare["url"]))
    # В топе могут быть только площадки (web.app) и зарезервированные example.com/.org
    ranked = {found[0] for host in _hosts(phish["url"]) if (found := find_ranked(host))}
    assert ranked <= USER_CONTENT_PLATFORMS | {"example.com", "example.org"}


def test_load_sanity_rejects_label_that_does_not_match_group(tmp_path, monkeypatch):
    bad = tmp_path / "bad.csv"
    bad.write_text("url,label,group,note\nhttps://a.test,1,legit_bare,x\n")
    monkeypatch.setattr(sanity, "SANITY_CSV", bad)

    with pytest.raises(ValueError, match="Метка"):
        sanity.load_sanity()


def test_load_sanity_rejects_unknown_group(tmp_path, monkeypatch):
    bad = tmp_path / "bad.csv"
    bad.write_text("url,label,group,note\nhttps://a.test,0,mystery,x\n")
    monkeypatch.setattr(sanity, "SANITY_CSV", bad)

    with pytest.raises(ValueError, match="группы"):
        sanity.load_sanity()


def test_load_sanity_rejects_duplicate_urls(tmp_path, monkeypatch):
    bad = tmp_path / "bad.csv"
    bad.write_text(
        "url,label,group,note\nhttps://a.test,0,legit_bare,x\nhttps://a.test,0,legit_bare,y\n"
    )
    monkeypatch.setattr(sanity, "SANITY_CSV", bad)

    with pytest.raises(ValueError, match="повторяющиеся"):
        sanity.load_sanity()


def test_group_stats_counts_rate_at_threshold_and_mean():
    df = pd.DataFrame(
        {
            "url": ["a", "b", "c", "d"],
            "label": [0, 0, 1, 1],
            "group": ["legit_bare", "legit_bare", "phish_like", "phish_like"],
        }
    )

    stats = sanity.group_stats(df, pd.Series([0.1, 0.5, 0.4, 0.9]))

    assert stats["legit_bare"] == {"n": 2.0, "rate": 0.5, "mean_proba": pytest.approx(0.3)}
    assert stats["phish_like"]["rate"] == 0.5
    assert stats["phish_like"]["mean_proba"] == pytest.approx(0.65)


class ConstantModel:
    """Модель-заглушка: фишингом считает URL с «verify» в адресе."""

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        phish = frame["URL"].str.contains("verify").to_numpy().astype(float)
        return np.column_stack([1 - phish, phish])


def test_sanity_metrics_names_and_values(sanity_set):
    metrics = sanity.sanity_metrics(ConstantModel(), sanity_set)

    assert metrics["sanity_fpr_holdout_path"] == 0.0
    assert metrics["sanity_fpr_known_path"] == 0.0
    assert metrics["sanity_fpr_bare"] == 0.0
    phish = sanity_set[sanity_set["group"] == "phish_like"]["url"]
    assert metrics["sanity_recall_phish"] == pytest.approx(phish.str.contains("verify").mean())
    assert 0 < metrics["sanity_recall_phish"] < 1


def test_pr_auc_without_path_ignores_urls_with_path():
    part = pd.DataFrame(
        {
            "URL": ["https://a.test", "https://b.test/", "http://c.test", "http://d.test/x/y"],
            "is_phishing": [0, 1, 1, 0],
        }
    )
    # На URL с путём модель ошибается, без пути - ранжирует идеально
    proba = np.array([0.1, 0.8, 0.9, 0.99])

    assert pr_auc_without_path(part, proba) == pytest.approx(1.0)
