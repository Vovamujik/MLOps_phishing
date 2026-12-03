/* Popup: результат проверки текущей вкладки. Весь текст — через textContent. */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const LEVEL_TITLES = {
    ok: "Признаков фишинга нет",
    suspicious: "Подозрительный сайт",
    blocked: "Сайт в блок-листе",
    unknown: "Не удалось проверить",
  };
  const SKIP_REASONS = {
    disabled: "Автопроверка выключена.",
    scheme: "Служебные страницы браузера не проверяются.",
    local: "Локальные адреса не проверяются.",
    service: "Это окно сервиса агента: оно не проверяет само себя.",
  };

  let tab = null;
  let record = null;

  const fmt = (value) => (typeof value === "number" ? value.toFixed(2) : "—");

  function show({ site, level, title, reason, numbers }) {
    $("site").textContent = site;
    $("level").dataset.level = level;
    $("level").textContent = title;
    $("reason").textContent = reason;
    $("numbers").hidden = !numbers;
    if (numbers) {
      $("ml").textContent = fmt(numbers.ml_probability);
      $("host-score").textContent = fmt(numbers.host_only_probability);
      $("threshold").textContent = fmt(numbers.threshold);
      $("rank").textContent = numbers.rank === null ? "вне топа" : "место " + numbers.rank;
    }
  }

  function render() {
    const site = record && record.url ? new URL(record.url).host : tab && tab.url ? hostOf(tab.url) : "—";
    const canCheck = !!record && record.state !== "skipped";
    $("analyze").disabled = !canCheck || !record.url;
    $("recheck").disabled = !tab || (record && record.state === "checking");

    if (!record) {
      show({ site, level: "none", title: "Нет данных", reason: "Страница ещё не проверялась. Нажмите «Проверить заново»." });
    } else if (record.state === "skipped") {
      show({ site, level: "none", title: "Не проверяется", reason: SKIP_REASONS[record.reason] || "" });
    } else if (record.state === "checking") {
      show({ site, level: "none", title: "Проверяется…", reason: "" });
    } else if (record.offline) {
      show({
        site,
        level: "unknown",
        title: "Сервис недоступен",
        reason: "Сервис агента не ответил. Проверьте адрес в настройках и что сервис запущен.",
      });
    } else {
      const v = record.verdict;
      show({
        site,
        level: v.level,
        title: LEVEL_TITLES[v.level],
        reason: v.reason,
        numbers: v.level === "blocked" ? null : v,
      });
    }
  }

  function hostOf(url) {
    try {
      return new URL(url).host || "—";
    } catch (error) {
      return "—";
    }
  }

  async function load() {
    [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (tab) record = (await chrome.storage.session.get("tab:" + tab.id))["tab:" + tab.id] || null;
    const settings = await chrome.storage.sync.get({ enabled: true });
    $("enabled").checked = settings.enabled !== false;
    render();
  }

  $("enabled").addEventListener("change", (event) => {
    chrome.storage.sync.set({ enabled: event.target.checked });
  });

  $("recheck").addEventListener("click", () => {
    if (!tab) return;
    record = { state: "checking", url: record && record.url };
    render();
    chrome.runtime.sendMessage({ type: "recheck", tabId: tab.id });
  });

  $("analyze").addEventListener("click", async () => {
    if (!record || !record.url) return;
    const { agentUrl } = await chrome.storage.sync.get({ agentUrl: PhishLib.DEFAULT_AGENT_URL });
    const base = PhishLib.normalizeAgentUrl(agentUrl) || PhishLib.DEFAULT_AGENT_URL;
    await chrome.windows.create({
      type: "popup",
      width: 520,
      height: 820,
      url: PhishLib.analysisUrl(base, record.url),
    });
    window.close();
  });

  $("settings").addEventListener("click", (event) => {
    event.preventDefault();
    chrome.runtime.openOptionsPage();
  });

  // Результат приходит, пока popup открыт: проверка закончилась или кэш обновился
  chrome.storage.onChanged.addListener((changes, area) => {
    if (area !== "session" || !tab || !changes["tab:" + tab.id]) return;
    record = changes["tab:" + tab.id].newValue || null;
    render();
  });

  load();
})();
