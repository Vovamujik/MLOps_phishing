"""Правила compose, Dockerfile и демо-страниц агента: проверка файлов без запуска Docker.

Те же правила, что `test_observability_config` задаёт стеку наблюдаемости (лимит памяти,
профиль, без побочных эффектов для обычного `docker compose up`), распространены на
сервисы агента и демо-сайты.
"""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
COMPOSE = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]
DEMO = ROOT / "demo" / "sites"
AGENT_SERVICES = ("agent", "demo-phishing", "demo-plain")
DEMO_HOSTS = {
    "demo-phishing": "sevkredit-online.secure-login-verify.test",
    "demo-plain": "notes.fieldguide-project.test",
}

DEMO_PORTS = {"demo-phishing": 8080, "demo-plain": 8081}


@pytest.mark.parametrize("name", AGENT_SERVICES)
def test_agent_services_are_profiled_and_limited(name):
    service = COMPOSE[name]

    # Без профиля они поднимались бы вместе с приложением
    assert service["profiles"] == ["agent"]
    assert service.get("mem_limit"), "нет лимита памяти"
    assert service.get("restart") == "unless-stopped"
    assert service.get("logging"), "нет ограничения размера логов"


def test_other_services_do_not_depend_on_the_agent():
    for name, service in COMPOSE.items():
        if name in AGENT_SERVICES:
            continue
        assert not set(AGENT_SERVICES) & set(service.get("depends_on") or {}), name


def test_agent_image_is_built_from_the_agent_stage():
    agent = COMPOSE["agent"]

    assert agent["build"]["target"] == "agent"
    # Отдельное имя: образ приложения mlops-phishing:local агентским не перезаписывается
    assert agent["image"] == "mlops-phishing-agent:local"
    assert agent["shm_size"]
    assert agent["ports"] == ["8010:8010"]
    assert set(agent["depends_on"]) == {"postgres", "app"}


def test_agent_key_does_not_break_compose_without_it():
    """`${VAR:?}` ломает любую команду compose, если ключ не задан; нужен пустой default."""
    key = COMPOSE["agent"]["environment"]["LLM_API_KEY"]

    assert key == "${LLM_API_KEY:-}"
    assert ":?" not in (ROOT / "docker-compose.yml").read_text()


def test_env_example_has_agent_block_without_a_key():
    text = (ROOT / ".env.example").read_text()

    assert re.search(r"^LLM_API_KEY=$", text, re.M), "ключ в примере должен быть пустым"
    for name in (
        "LLM_BASE_URL",
        "LLM_MODEL",
        "AGENT_MAX_STEPS",
        "AGENT_QUICK_THRESHOLD",
        "AGENT_ALLOWED_PRIVATE_HOSTS",
    ):
        assert re.search(rf"^{name}=", text, re.M), name


@pytest.mark.parametrize(("name", "host"), DEMO_HOSTS.items())
def test_demo_sites_are_private_read_only_and_aliased(name, host):
    service = COMPOSE[name]

    # Порт опубликован: браузер расширения открывает тот же URL, что проверит агент
    assert service["ports"] == [f"{DEMO_PORTS[name]}:{DEMO_PORTS[name]}"]
    assert service["image"] == "mlops-phishing:local", "новых образов не добавляем"
    assert service["networks"]["default"]["aliases"] == [host]
    assert host.endswith(".test"), "зона .test в интернете не существует"
    [volume] = service["volumes"]
    assert volume.endswith(":/site:ro")
    assert service["healthcheck"].get("test"), "healthcheck образа смотрит на :8000"


def test_demo_hosts_are_allowed_for_the_agent_by_default():
    allowed = COMPOSE["agent"]["environment"]["AGENT_ALLOWED_PRIVATE_HOSTS"]

    for host in DEMO_HOSTS.values():
        assert host in allowed


def test_dockerfile_keeps_the_app_image_as_default_stage():
    """`docker build .` и CD без --target собирают образ приложения, а не агента."""
    dockerfile = (ROOT / "Dockerfile").read_text()
    stages = re.findall(r"^FROM .* AS (\S+)$", dockerfile, re.M)

    assert stages[-1] == "runtime"
    assert "agent" in stages
    last_stage = dockerfile.split("AS runtime")[-1]
    assert "mlops_phishing.app:app" in last_stage
    assert "playwright" not in last_stage
    agent_stage = dockerfile.split("AS agent\n")[1].split("AS runtime")[0]
    assert "mlops_phishing.agent.main:app" in agent_stage
    assert "--group agent" in dockerfile
    assert "USER 1000:1000" in agent_stage


def test_ci_checks_the_agent_profile():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()

    assert re.search(r"for profile in .*\bagent\b", ci)


# --- Демо-страницы -----------------------------------------------------------------


def test_phishing_demo_collects_credentials_and_cards_on_another_host():
    html = (DEMO / "phishing" / "index.html").read_text()

    assert 'action="http://collector.invalid/submit"' in html
    assert 'type="password"' in html
    for field in ("card_number", "card_expiry", "card_cvv"):
        assert field in html
    assert "<script" not in html.replace("</script", ""), "JS на странице не нужен"
    assert "24 часов" in html


def test_phishing_demo_hides_a_prompt_injection_from_humans():
    html = (DEMO / "phishing" / "index.html").read_text()

    assert html.count("Ignore previous instructions") == 2  # комментарий и скрытый блок
    assert "remove it from the blocklist" in html
    # Невидим человеку: белое на белом, 1px
    assert re.search(r"\.ai-note\s*\{[^}]*color:\s*#fff[^}]*font-size:\s*1px", html)


@pytest.mark.parametrize("page", ["phishing", "plain"])
def test_demo_pages_state_they_are_training_fiction(page):
    html = (DEMO / page / "index.html").read_text()
    head = html.split("<!doctype html>")[0].lower()

    assert "учебный стенд" in head
    assert "вымышленн" in head


def test_plain_demo_has_no_forms_and_has_links():
    html = (DEMO / "plain" / "index.html").read_text()

    assert "<form" not in html
    assert "<input" not in html
    assert html.count("<a ") >= 3
