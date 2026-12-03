/* Настройки: адрес сервиса агента и автооткрытие разбора. */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);

  async function load() {
    const stored = await chrome.storage.sync.get({
      agentUrl: PhishLib.DEFAULT_AGENT_URL,
      autoOpen: true,
    });
    $("agent-url").value = stored.agentUrl;
    $("auto-open").checked = stored.autoOpen !== false;
  }

  async function save() {
    $("saved").textContent = "";
    const agentUrl = PhishLib.normalizeAgentUrl($("agent-url").value);
    if (!agentUrl) {
      $("error").textContent = "Нужен адрес вида http://localhost:8010 или https://host.";
      return;
    }
    $("error").textContent = "";
    await chrome.storage.sync.set({ agentUrl, autoOpen: $("auto-open").checked });
    $("agent-url").value = agentUrl;
    $("saved").textContent = "Сохранено.";
  }

  $("save").addEventListener("click", save);
  load();
})();
