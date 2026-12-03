/* Service worker: быстрая проверка каждого перехода, значок, плашка и окно анализа.
 *
 * Service worker MV3 засыпает в любой момент, поэтому глобальных переменных с состоянием
 * здесь нет: всё лежит в chrome.storage (sync — настройки, session — кэш и результаты).
 */
importScripts("lib.js");

const { DEFAULT_AGENT_URL, REQUEST_TIMEOUT_MS } = PhishLib;

async function getSettings() {
  const stored = await chrome.storage.sync.get({
    agentUrl: DEFAULT_AGENT_URL,
    enabled: true,
    autoOpen: true,
  });
  return {
    agentUrl: PhishLib.normalizeAgentUrl(stored.agentUrl) || DEFAULT_AGENT_URL,
    enabled: stored.enabled !== false,
    autoOpen: stored.autoOpen !== false,
  };
}

const tabKey = (tabId) => "tab:" + tabId;

/** Запись о вкладке для popup: { state: checking | done | skipped, url, verdict, offline, reason }. */
async function saveTab(tabId, record) {
  await chrome.storage.session.set({ [tabKey(tabId)]: { ...record, ts: Date.now() } });
}

async function setBadge(tabId, text, color) {
  try {
    await chrome.action.setBadgeText({ tabId, text });
    if (text) await chrome.action.setBadgeBackgroundColor({ tabId, color });
  } catch (error) {
    // Вкладка уже закрыта: значок ставить некуда
  }
}

/** Запрос к сервису агента. null — сервис не ответил или ответил не так, как ожидается. */
async function fetchVerdict(agentUrl, url) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  try {
    const response = await fetch(agentUrl + "/api/v1/agent/quick-check", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
      signal: controller.signal,
    });
    if (!response.ok) return null;
    return PhishLib.parseVerdict(await response.json());
  } catch (error) {
    // Сеть, таймаут, не JSON: тихо считаем, что сервис недоступен
    return null;
  } finally {
    clearTimeout(timer);
  }
}

async function removeExpiredCache(now) {
  const all = await chrome.storage.session.get(null);
  const expired = Object.keys(all).filter(
    (key) => key.startsWith("c:") && !PhishLib.isFresh(all[key], now),
  );
  if (expired.length) await chrome.storage.session.remove(expired);
}

/** Вердикт из кэша или от сервиса; в кэш попадают только настоящие ответы. */
async function getVerdict(settings, url, force) {
  const key = PhishLib.cacheKey(url);
  const now = Date.now();
  if (!force) {
    const cached = (await chrome.storage.session.get(key))[key];
    if (PhishLib.isFresh(cached, now)) return { verdict: cached.verdict };
  }
  const verdict = await fetchVerdict(settings.agentUrl, url);
  if (verdict === null) return { verdict: null };
  if (verdict.level !== "unknown") {
    await removeExpiredCache(now);
    await chrome.storage.session.set({ [key]: { verdict, ts: now } });
  }
  return { verdict };
}

/** Плашка вверху страницы. Выполняется в странице: самодостаточная функция, без внешних имён. */
function showBanner(data) {
  const ID = "phishing-guard-banner";
  const old = document.getElementById(ID);
  if (old) old.remove();

  const make = (tag, css, text) => {
    const el = document.createElement(tag);
    el.style.cssText = css;
    if (text) el.textContent = text;
    return el;
  };
  const buttonCss =
    "all:initial;font:600 13px system-ui,-apple-system,sans-serif;cursor:pointer;" +
    "padding:7px 14px;border-radius:6px;border:1px solid #fff;";

  const root = make(
    "div",
    "all:initial;position:fixed;top:0;left:0;right:0;z-index:2147483647;display:flex;" +
      "align-items:center;gap:16px;padding:12px 20px;box-sizing:border-box;" +
      "background:#1f1a1a;color:#fff;border-bottom:3px solid #d92d20;" +
      "font:14px/1.4 system-ui,-apple-system,sans-serif;box-shadow:0 2px 12px rgba(0,0,0,.35);",
  );
  root.id = ID;
  root.setAttribute("role", "alert");

  const text = make("div", "all:initial;flex:1;font:14px/1.4 system-ui,-apple-system,sans-serif;color:#fff;");
  text.append(
    make("div", "all:initial;display:block;font:600 15px system-ui,-apple-system,sans-serif;color:#fff;", data.title),
    make("div", "all:initial;display:block;margin-top:2px;font:13px system-ui,-apple-system,sans-serif;color:#d8d2d0;", data.reason),
  );

  const show = make("button", buttonCss + "background:#fff;color:#1f1a1a;", "Показать разбор");
  show.type = "button";
  show.addEventListener("click", () => chrome.runtime.sendMessage({ type: "open-analysis", url: data.url }));
  const hide = make("button", buttonCss + "background:transparent;color:#fff;", "Скрыть");
  hide.type = "button";
  hide.addEventListener("click", () => root.remove());

  root.append(text, show, hide);
  document.documentElement.append(root);
}

async function injectBanner(tabId, url, verdict) {
  const title = verdict.level === "blocked" ? "Сайт в блок-листе" : "Возможен фишинг";
  try {
    await chrome.scripting.executeScript({
      target: { tabId },
      func: showBanner,
      args: [{ title, reason: verdict.reason, url }],
    });
  } catch (error) {
    // Служебные страницы и закрытые вкладки скрипты не принимают: плашки не будет, значок остаётся
  }
}

async function openAnalysis(url) {
  const { agentUrl } = await getSettings();
  await chrome.windows.create({
    type: "popup",
    width: 520,
    height: 820,
    url: PhishLib.analysisUrl(agentUrl, url),
  });
}

/** Само открыть окно анализа: не чаще раза на хост за 30 минут (лимит шлюза LLM — 20 в минуту). */
async function autoOpenAnalysis(settings, url, host) {
  const now = Date.now();
  const stored = await chrome.storage.session.get({ opened: {} });
  if (!PhishLib.canAutoOpen(stored.opened, host, now, settings.autoOpen)) return;
  const opened = PhishLib.pruneOpened(stored.opened, now);
  opened[host] = now;
  await chrome.storage.session.set({ opened });
  await openAnalysis(url);
}

async function checkTab(tabId, rawUrl, { force = false } = {}) {
  const settings = await getSettings();
  const decision = PhishLib.decide(rawUrl, settings.agentUrl, settings.enabled);
  if (!decision.check) {
    await saveTab(tabId, { state: "skipped", reason: decision.reason });
    await setBadge(tabId, "", "");
    return;
  }

  const url = decision.url;
  await saveTab(tabId, { state: "checking", url });
  const { verdict } = await getVerdict(settings, url, force);
  if (verdict === null) {
    await saveTab(tabId, { state: "done", url, offline: true });
    await setBadge(tabId, "?", "#b54708");
    return;
  }

  await saveTab(tabId, { state: "done", url, verdict });
  const badge = PhishLib.badgeFor(verdict.level);
  await setBadge(tabId, badge.text, badge.color);
  if (PhishLib.isAlarm(verdict.level)) {
    await injectBanner(tabId, url, verdict);
    await autoOpenAnalysis(settings, url, verdict.host || new URL(url).hostname);
  }
}

chrome.webNavigation.onCompleted.addListener((details) => {
  if (details.frameId !== 0) return;
  checkTab(details.tabId, details.url);
});

chrome.tabs.onRemoved.addListener((tabId) => {
  chrome.storage.session.remove(tabKey(tabId));
});

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message && message.type === "open-analysis" && typeof message.url === "string") {
    // Адрес приходит из страницы: пропускаем через ту же очистку, что и всё остальное
    const url = PhishLib.stripUrl(message.url);
    if (url) openAnalysis(url);
  } else if (message && message.type === "recheck" && Number.isInteger(message.tabId)) {
    chrome.tabs
      .get(message.tabId)
      .then((tab) => checkTab(tab.id, tab.url, { force: true }))
      .catch(() => {}); // вкладку закрыли, пока шло сообщение
  }
  sendResponse();
});
