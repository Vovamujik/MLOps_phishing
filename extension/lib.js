/* Чистая логика расширения: без chrome.* и без DOM, чтобы её можно было проверить в node.
 *
 * В service worker и на страницах подключается как обычный скрипт (глобальный PhishLib),
 * в node — через require.
 */
(function (root) {
  "use strict";

  const DEFAULT_AGENT_URL = "http://localhost:8010";
  const CACHE_TTL_MS = 10 * 60 * 1000;
  const AUTO_OPEN_COOLDOWN_MS = 30 * 60 * 1000;
  const REQUEST_TIMEOUT_MS = 8000;
  const MAX_URL_LENGTH = 2048;
  const LEVELS = ["ok", "suspicious", "blocked", "unknown"];

  /** Адрес сервиса агента: только http/https, без пути; иначе null. */
  function normalizeAgentUrl(input) {
    let url;
    try {
      url = new URL(String(input).trim());
    } catch (error) {
      return null;
    }
    if (url.protocol !== "http:" && url.protocol !== "https:") return null;
    return url.origin;
  }

  /** Что уходит на сервис: origin + pathname. Query и fragment (токены, личные данные) режутся. */
  function stripUrl(raw) {
    let url;
    try {
      url = new URL(raw);
    } catch (error) {
      return null;
    }
    if (url.protocol !== "http:" && url.protocol !== "https:") return null;
    const stripped = url.origin + url.pathname;
    return stripped.length <= MAX_URL_LENGTH ? stripped : null;
  }

  function isLocalHost(hostname) {
    const host = hostname.replace(/^\[|\]$/g, "");
    return (
      host === "localhost" ||
      host.endsWith(".localhost") ||
      host === "::1" ||
      /^127(\.\d{1,3}){3}$/.test(host)
    );
  }

  /**
   * Проверять ли страницу. Возвращает { check: true, url } или { check: false, reason }.
   * reason: disabled | scheme | local | service.
   */
  function decide(rawUrl, agentUrl, enabled) {
    if (!enabled) return { check: false, reason: "disabled" };
    let url;
    try {
      url = new URL(rawUrl);
    } catch (error) {
      return { check: false, reason: "scheme" };
    }
    if (url.protocol !== "http:" && url.protocol !== "https:") {
      return { check: false, reason: "scheme" };
    }
    if (isLocalHost(url.hostname)) return { check: false, reason: "local" };
    // Окно анализа открывается на адресе сервиса: проверять его значило бы проверять себя
    if (url.origin === normalizeAgentUrl(agentUrl)) return { check: false, reason: "service" };
    const stripped = stripUrl(rawUrl);
    return stripped ? { check: true, url: stripped } : { check: false, reason: "scheme" };
  }

  /** Ключ кэша: тот же origin + pathname, что уходит на сервис. */
  function cacheKey(strippedUrl) {
    return "c:" + strippedUrl;
  }

  function isFresh(entry, now) {
    return !!entry && typeof entry.ts === "number" && now - entry.ts < CACHE_TTL_MS;
  }

  /** Ответ сервиса в виде, который хранит расширение, или null, если он не похож на ожидаемый. */
  function parseVerdict(data) {
    if (!data || typeof data !== "object" || !LEVELS.includes(data.level)) return null;
    const num = (value) => (typeof value === "number" ? value : null);
    return {
      level: data.level,
      reason: typeof data.reason === "string" ? data.reason : "",
      host: typeof data.host === "string" ? data.host : "",
      ml_probability: num(data.ml_probability),
      host_only_probability: num(data.host_only_probability),
      trigger_score: num(data.trigger_score),
      threshold: num(data.threshold),
      rank: data.popular ? num(data.popular.rank) : null,
    };
  }

  function isAlarm(level) {
    return level === "suspicious" || level === "blocked";
  }

  /** Значок: текст и цвет. */
  function badgeFor(level) {
    if (isAlarm(level)) return { text: "!", color: "#d92d20" };
    if (level === "ok") return { text: "ok", color: "#1a7f37" };
    return { text: "?", color: "#b54708" };
  }

  /** Можно ли сейчас само открыть окно анализа для хоста; opened — карта хост → время. */
  function canAutoOpen(opened, host, now, autoOpen) {
    if (!autoOpen) return false;
    const last = opened && opened[host];
    return typeof last !== "number" || now - last >= AUTO_OPEN_COOLDOWN_MS;
  }

  /** Карта автооткрытий без устаревших записей. */
  function pruneOpened(opened, now) {
    const result = {};
    for (const [host, ts] of Object.entries(opened || {})) {
      if (now - ts < AUTO_OPEN_COOLDOWN_MS) result[host] = ts;
    }
    return result;
  }

  /** Адрес окна анализа: веб-чат агента; фрагмент на сервер не уходит. */
  function analysisUrl(agentUrl, url) {
    return normalizeAgentUrl(agentUrl) + "/#check=" + encodeURIComponent(url);
  }

  const api = {
    DEFAULT_AGENT_URL,
    CACHE_TTL_MS,
    AUTO_OPEN_COOLDOWN_MS,
    REQUEST_TIMEOUT_MS,
    normalizeAgentUrl,
    stripUrl,
    isLocalHost,
    decide,
    cacheKey,
    isFresh,
    parseVerdict,
    isAlarm,
    badgeFor,
    canAutoOpen,
    pruneOpened,
    analysisUrl,
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.PhishLib = api;
})(typeof self !== "undefined" ? self : globalThis);
