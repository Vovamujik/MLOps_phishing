"""Проверочный набор реальных адресов и сравнение вариантов на нём.

Метрики на val и test смещение «путь → фишинг» не показывают: там у легитимных URL тоже
нет пути. Поэтому есть небольшой набор, составленный вручную (training/sanity_urls.csv).
Настоящих фишинговых адресов в нём нет: фишинг сконструирован по типичным приёмам на
зарезервированных зонах и вымышленных доменах.

Запуск: uv run python -m training.sanity normalized host-only augmented
Аргумент - имя варианта (берётся последний ран) или run_id.
"""

import argparse
from pathlib import Path

import mlflow
import mlflow.sklearn as mlflow_sklearn
import pandas as pd
from sklearn.pipeline import Pipeline

from training.evaluation import THRESHOLD
from training.tracking import setup_mlflow

SANITY_CSV = Path(__file__).with_name("sanity_urls.csv")
# Группа → суффикс метрики. У легитимных групп это доля ложных тревог, у фишинга - полнота
LEGIT_GROUPS = {
    "legit_holdout_path": "holdout_path",
    "legit_known_path": "known_path",
    "legit_bare": "bare",
}
PHISH_GROUP = "phish_like"
# Адреса из README (таблица «Проверка на отдельных URL») и вход на github
SPOT_URLS = (
    "https://www.google.com",
    "https://github.com/mlflow/mlflow",
    "https://github.com",
    "https://www.wikipedia.org",
    "https://www.microsoft.com",
    "https://docs.python.org/3/library/os.html",
    "http://paypal-verify-account.web.app",
    "https://secure-login-paypal.example.com/verify/account",
    "https://github.com/login",
)
RUN_METRICS = (
    "val_pr_auc",
    "test_pr_auc",
    "val_pr_auc_nopath",
    "val_recall",
    "test_recall",
    "val_fpr",
    "test_fpr",
)


def load_sanity() -> pd.DataFrame:
    """Читает проверочный набор и проверяет, что группы и метки согласованы."""
    df = pd.read_csv(SANITY_CSV)
    groups = {*LEGIT_GROUPS, PHISH_GROUP}
    if not set(df["group"]) <= groups:
        raise ValueError(f"Неизвестные группы: {sorted(set(df['group']) - groups)}")
    if df["url"].duplicated().any():
        raise ValueError("В проверочном наборе есть повторяющиеся URL")
    expected = (df["group"] == PHISH_GROUP).astype(int)
    if not (df["label"] == expected).all():
        raise ValueError("Метка не совпадает с группой: phish_like - 1, остальные - 0")
    return df


def group_stats(sanity: pd.DataFrame, proba: pd.Series) -> dict[str, dict[str, float]]:
    """По группе: число URL, доля с p >= порога и средняя вероятность фишинга.

    Доля у легитимных групп - ложные тревоги, у phish_like - полнота.
    """
    stats = {}
    for group, part in sanity.assign(proba=proba.to_numpy()).groupby("group"):
        stats[str(group)] = {
            "n": float(len(part)),
            "rate": float((part["proba"] >= THRESHOLD).mean()),
            "mean_proba": float(part["proba"].mean()),
        }
    return stats


def predict_sanity(model: Pipeline, sanity: pd.DataFrame) -> pd.Series:
    """Вероятности фишинга для URL набора; модель ждёт колонку URL."""
    return pd.Series(model.predict_proba(sanity[["url"]].rename(columns={"url": "URL"}))[:, 1])


def sanity_metrics(model: Pipeline, sanity: pd.DataFrame | None = None) -> dict[str, float]:
    """Метрики проверочного набора для записи в MLflow: sanity_fpr_*, sanity_recall_phish."""
    sanity = load_sanity() if sanity is None else sanity
    proba = predict_sanity(model, sanity)
    metrics = {}
    for group, stats in group_stats(sanity, proba).items():
        if group == PHISH_GROUP:
            metrics["sanity_recall_phish"] = stats["rate"]
            metrics["sanity_mean_proba_phish"] = stats["mean_proba"]
        else:
            suffix = LEGIT_GROUPS[group]
            metrics[f"sanity_fpr_{suffix}"] = stats["rate"]
            metrics[f"sanity_mean_proba_{suffix}"] = stats["mean_proba"]
    return metrics


def resolve_run_id(name_or_id: str, experiment: str) -> str:
    """Имя варианта → последний ран с этим тегом variant; иначе считаем аргумент run_id."""
    runs = mlflow.search_runs(
        experiment_names=[experiment],
        filter_string=f"tags.variant = '{name_or_id}'",
        order_by=["start_time DESC"],
        max_results=1,
        output_format="list",
    )
    return runs[0].info.run_id if runs else name_or_id


def load_run_model(run_id: str) -> Pipeline:
    """Модель рана; ищется так же, как в training.registry."""
    run = mlflow.get_run(run_id)
    models = mlflow.search_logged_models(
        experiment_ids=[run.info.experiment_id],
        filter_string=f"source_run_id = '{run_id}'",
        output_format="list",
    )
    if len(models) != 1:
        raise SystemExit(f"У рана {run_id} должна быть ровно одна модель, найдено {len(models)}")
    return mlflow_sklearn.load_model(f"models:/{models[0].model_id}")


def _print_table(title: str, table: pd.DataFrame) -> None:
    print(f"\n{title}")
    print(table.to_string(float_format=lambda value: f"{value:.3f}"))


def compare(names: list[str], experiment: str) -> None:
    """Печатает три таблицы: метрики ранов, группы проверочного набора, отдельные URL."""
    sanity = load_sanity()
    run_rows, group_rows, url_rows = {}, {}, {}
    for name in names:
        run_id = resolve_run_id(name, experiment)
        model = load_run_model(run_id)
        run_rows[name] = mlflow.get_run(run_id).data.metrics
        proba = predict_sanity(model, sanity)
        for group, stats in group_stats(sanity, proba).items():
            kind = "recall" if group == PHISH_GROUP else "fpr"
            group_rows.setdefault(f"{group} ({kind})", {})[name] = stats["rate"]
            group_rows.setdefault(f"{group} (mean p)", {})[name] = stats["mean_proba"]
        spot = pd.DataFrame({"URL": SPOT_URLS})
        url_rows[name] = dict(zip(SPOT_URLS, model.predict_proba(spot)[:, 1], strict=True))

    metrics = pd.DataFrame(run_rows).reindex(RUN_METRICS)
    _print_table("Метрики ранов (val/test)", metrics)
    _print_table("Проверочный набор по группам", pd.DataFrame(group_rows).T)
    _print_table("Вероятность фишинга для отдельных URL", pd.DataFrame(url_rows))


def main() -> None:
    from training.train import EXPERIMENT

    parser = argparse.ArgumentParser(description="Сравнение вариантов на проверочном наборе")
    parser.add_argument("runs", nargs="+", help="имя варианта или run_id")
    args = parser.parse_args()

    setup_mlflow(EXPERIMENT)
    compare(args.runs, EXPERIMENT)


if __name__ == "__main__":
    main()
