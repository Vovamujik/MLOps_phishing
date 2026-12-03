/* Веб-чат аналитика фишинга. Без сборки и без внешних ресурсов.
 *
 * Весь текст от сервера и модели попадает в страницу через textContent или renderMarkdown
 * (DOM-узлы): HTML-строки из чужих данных не собираются нигде.
 */
(function () {
  "use strict";

  const API = "/api/v1/agent";
  const MAX_IMAGES = 3;
  const MAX_IMAGE_BYTES = 4 * 1024 * 1024;
  const IMAGE_TYPES = ["image/png", "image/jpeg", "image/webp"];

  const DEMO_PHISHING = "http://sevkredit-online.secure-login-verify.test:8080/";
  const DEMO_PLAIN = "http://notes.fieldguide-project.test:8081/";
  const EXAMPLES = [
    { label: "Подозрительный вход в банк", hint: "демо", text: "Проверь эту ссылку из SMS: " + DEMO_PHISHING },
    { label: "Безобидные заметки", hint: "демо", text: "Что это за сайт, безопасен ли он? " + DEMO_PLAIN },
    { label: "wikipedia.org", hint: "обычный сайт", text: "Проверь https://www.wikipedia.org/" },
    { label: "github.com", hint: "обычный сайт", text: "Проверь https://github.com/" },
  ];

  const VERDICTS = {
    phishing: "Фишинг",
    suspicious: "Подозрительно",
    legitimate: "Легитимно",
    unknown: "Неизвестно",
  };

  // Названия инструментов человеческим языком; ключ ищется по подстроке имени инструмента
  const TOOL_TITLES = [
    [/^score_url$/, "Оценка ML-моделью конвейера"],
    [/^explain_url_features$/, "Признаки URL"],
    [/^domain_popularity$/, "Популярность домена"],
    [/^domain_info$/, "Домен: DNS и возраст"],
    [/^tls_certificate$/, "TLS-сертификат"],
    [/^inspect_page$/, "Страница: скриншот и анализ"],
    [/^check_history$/, "История проверок и блок-лист"],
    [/^add_to_blocklist$/, "Добавление хоста в блок-лист"],
    [/^remove_from_blocklist$/, "Удаление хоста из блок-листа"],
    [/^save_report$/, "Сохранение отчёта"],
    // Запасные шаблоны: если набор инструментов поменяется, шаг всё равно получит название
    [/blocklist.*(add|block)|(add|block).*blocklist/, "Добавление хоста в блок-лист"],
    [/blocklist/, "Проверка блок-листа"],
    [/report/, "Сохранение отчёта"],
    [/history/, "История проверок хоста"],
    [/tls|cert|ssl/, "TLS-сертификат"],
    [/screenshot|page|browse|analy[sz]e/, "Страница: скриншот и анализ"],
    [/whois|rdap|domain|(^|_)age(_|$)/, "Возраст домена"],
    [/ml|model|score|predict|pipeline|classif/, "Оценка ML-моделью конвейера"],
  ];

  const $ = (id) => document.getElementById(id);
  const log = $("log");
  const input = $("input");
  const sendBtn = $("send");
  const composer = $("composer");

  const state = {
    sessionId: newSessionId(),
    busy: false,
    pending: null, // { card, setCancelled }
    attachments: [], // { file, url }
  };

  // --- Мелочи ---------------------------------------------------------------

  function newSessionId() {
    return Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join("");
  }

  function h(tag, props, ...kids) {
    const el = document.createElement(tag);
    for (const [key, value] of Object.entries(props || {})) {
      if (value === undefined || value === null || value === false) continue;
      if (key === "class") el.className = value;
      else if (key === "text") el.textContent = value;
      else if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
      else el.setAttribute(key, value === true ? "" : value);
    }
    for (const kid of kids) if (kid !== undefined && kid !== null) el.append(kid);
    return el;
  }

  function toolTitle(tool) {
    const name = String(tool || "").toLowerCase();
    for (const [pattern, title] of TOOL_TITLES) if (pattern.test(name)) return title;
    return name.replace(/[_-]+/g, " ") || "Инструмент";
  }

  function formatDuration(ms) {
    if (typeof ms !== "number" || !isFinite(ms)) return "";
    return ms < 1000 ? Math.round(ms) + " мс" : (ms / 1000).toFixed(1).replace(".", ",") + " с";
  }

  function formatDate(iso) {
    const d = new Date(iso);
    if (isNaN(d)) return "";
    return d.toLocaleString("ru-RU", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
  }

  function verdictChip(verdict) {
    const key = VERDICTS[verdict] ? verdict : "unknown";
    return h("span", { class: "verdict " + key, text: VERDICTS[key] });
  }

  function nearBottom() {
    return log.scrollHeight - log.scrollTop - log.clientHeight < 120;
  }

  function scrollDown(force) {
    if (force || nearBottom()) log.scrollTop = log.scrollHeight;
  }

  function artifactUrl(sessionId, name) {
    return API + "/sessions/" + encodeURIComponent(sessionId) + "/artifacts/" + encodeURIComponent(name);
  }

  // --- Сеть -----------------------------------------------------------------

  class ApiError extends Error {
    constructor(status, message) {
      super(message);
      this.status = status;
    }
  }

  function describeDetail(detail, status) {
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail) && detail.length) {
      const msg = String(detail[0].msg || "").replace(/^Value error, /, "");
      return "Запрос отклонён: " + (msg || "проверьте текст и картинки") + ".";
    }
    if (status === 502) return "LLM-шлюз недоступен, попробуйте позже.";
    if (status === 503) return "Хранилище агента недоступно, попробуйте позже.";
    return "Сервис ответил ошибкой " + status + ".";
  }

  async function failFrom(response) {
    let detail = null;
    try {
      detail = (await response.json()).detail;
    } catch {
      /* тело не JSON: хватит кода статуса */
    }
    return new ApiError(response.status, describeDetail(detail, response.status));
  }

  async function request(path, options) {
    let response;
    try {
      response = await fetch(API + path, options);
    } catch {
      throw new ApiError(0, "Нет связи с сервисом агента. Проверьте, что он запущен.");
    }
    if (!response.ok) throw await failFrom(response);
    return response;
  }

  const getJson = async (path) => (await request(path)).json();
  const postJson = (path, body) =>
    request(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

  async function* sseEvents(response) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
      let end;
      while ((end = buffer.indexOf("\n\n")) >= 0) {
        const block = buffer.slice(0, end);
        buffer = buffer.slice(end + 2);
        let name = "message";
        const data = [];
        for (const line of block.split("\n")) {
          if (line.startsWith("event:")) name = line.slice(6).trim();
          else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
        }
        if (!data.length) continue; // комментарий keepalive
        try {
          yield { event: name, data: JSON.parse(data.join("\n")) };
        } catch {
          /* битое событие пропускаем, итог придёт в reply */
        }
      }
    }
  }

  // --- Лента ----------------------------------------------------------------

  function hideEmpty() {
    const empty = $("empty");
    if (empty) empty.hidden = true;
  }

  function showEmpty() {
    log.replaceChildren($("empty"));
    $("empty").hidden = false;
  }

  function addUserMessage(text, images) {
    hideEmpty();
    const thumbs = images.length
      ? h("div", { class: "thumbs" }, ...images.map((a) => h("img", { src: a.url, alt: "Приложенная картинка" })))
      : null;
    log.append(h("div", { class: "msg-user" }, thumbs, h("div", { class: "bubble", text })));
    scrollDown(true);
  }

  function stepItem(tool) {
    const icon = h("span", { class: "step-icon run", "aria-hidden": "true" });
    const title = h("span", { class: "step-title", text: toolTitle(tool) });
    const summary = h("span", { class: "step-summary" });
    const time = h("span", { class: "step-time" });
    const li = h("li", { class: "step" }, icon, h("span", {}, title, summary), time);
    li.dataset.tool = tool;
    li.dataset.state = "run";
    return { li, icon, summary, time };
  }

  function fillStep(item, data) {
    const ok = data.ok !== false;
    item.li.dataset.state = "done";
    item.icon.className = "step-icon " + (ok ? "ok" : "fail");
    item.icon.setAttribute("aria-label", ok ? "успешно" : "ошибка");
    item.summary.textContent = String(data.summary || (ok ? "" : "Инструмент вернул ошибку"));
    item.time.textContent = formatDuration(data.duration_ms);
  }

  /** Один ход агента: ход расследования, статус, ответ. */
  function createTurn() {
    hideEmpty();
    const stepsList = h("ol");
    const stepsTitle = h("span", { text: "Ход расследования" });
    const steps = h("details", { class: "steps", open: true, hidden: true }, h("summary", {}, stepsTitle), stepsList);
    const status = h("div", { class: "status" }, h("span", { class: "dots", "aria-hidden": "true" }, h("i"), h("i"), h("i")), h("span", { text: "Запрос к модели" }));
    const body = h("div", { class: "answer" });
    const extras = h("div", { class: "extras" });
    const root = h("article", { class: "turn", "aria-busy": "true" }, steps, status, body, extras);
    log.append(root);
    scrollDown(true);

    const running = [];
    let count = 0;
    const setStatus = (text) => {
      status.hidden = !text;
      if (text) status.lastChild.textContent = text;
    };
    const countSteps = () => {
      stepsTitle.textContent = "Ход расследования" + (count ? ": " + count + " " + plural(count) : "");
    };

    return {
      root,
      body,
      extras,
      thinking() {
        setStatus("Запрос к модели");
      },
      toolStart(data) {
        const item = stepItem(data.tool);
        running.push(item);
        stepsList.append(item.li);
        steps.hidden = false;
        count += 1;
        countSteps();
        setStatus("");
        scrollDown(false);
      },
      toolEnd(data) {
        let item = running.find((it) => it.li.dataset.state === "run" && it.li.dataset.tool === data.tool);
        if (!item) {
          item = stepItem(data.tool);
          running.push(item);
          stepsList.append(item.li);
          steps.hidden = false;
          count += 1;
          countSteps();
        }
        fillStep(item, data);
        setStatus("Запрос к модели");
        scrollDown(false);
      },
      /** Итог — источник истины: заменяет шаги, собранные из событий. */
      finish(reply) {
        setStatus("");
        root.removeAttribute("aria-busy");
        if (Array.isArray(reply.steps) && reply.steps.length) {
          stepsList.replaceChildren();
          for (const step of reply.steps) {
            const item = stepItem(step.tool);
            fillStep(item, step);
            stepsList.append(item.li);
          }
          count = reply.steps.length;
          countSteps();
          steps.hidden = false;
        } else if (!count) {
          steps.hidden = true;
        }
        body.replaceChildren(window.renderMarkdown(reply.text || ""));
        if (!reply.text) body.hidden = true;
      },
      fail(error, retry) {
        setStatus("");
        root.removeAttribute("aria-busy");
        for (const item of running) {
          if (item.li.dataset.state === "run") fillStep(item, { ok: false, summary: "Прервано" });
        }
        extras.replaceChildren(
          h("div", { class: "error-box", role: "alert" }, h("span", { text: error.message }), retry ? h("button", { type: "button", class: "btn small", onclick: retry, text: "Повторить" }) : null),
        );
        body.hidden = !body.childNodes.length;
        scrollDown(true);
      },
    };
  }

  function plural(n) {
    const rest = n % 100;
    if (rest >= 11 && rest <= 14) return "шагов";
    return { 1: "шаг", 2: "шага", 3: "шага", 4: "шага" }[n % 10] || "шагов";
  }

  // --- Элементы ответа -------------------------------------------------------

  function renderArtifacts(turn, reply) {
    const names = (reply.artifacts || []).filter((n) => n.startsWith("screenshot:"));
    if (!names.length) return;
    const shots = h("div", { class: "shots" });
    for (const name of names) {
      const url = artifactUrl(reply.session_id, name);
      const label = name.slice("screenshot:".length);
      shots.append(
        h(
          "button",
          { type: "button", class: "shot", "aria-label": "Скриншот " + label + ", открыть крупно", onclick: () => openLightbox(url) },
          h("img", { src: url, alt: "Скриншот страницы " + label, loading: "lazy" }),
          h("span", { text: label }),
        ),
      );
    }
    turn.extras.append(shots);
  }

  async function renderReportCard(turn, reportId) {
    const link = h("a", { class: "btn small", href: "#/reports/" + encodeURIComponent(reportId), text: "Открыть отчёт" });
    const main = h("div", { class: "report-main" }, h("span", { class: "card-title", text: "Отчёт сохранён" }));
    const card = h("div", { class: "card report" }, main, link);
    turn.extras.append(card);
    try {
      const report = await getJson("/reports/" + encodeURIComponent(reportId));
      main.append(verdictChip(report.verdict), h("span", { class: "host", text: report.host }));
    } catch {
      /* карточка остаётся со ссылкой: отчёт всё равно открывается отдельно */
    }
  }

  function renderPending(turn, action, sessionId) {
    const card = h("div", { class: "card action", role: "group", "aria-label": "Подтверждение действия" });
    const title = h("div", { class: "card-title", text: "Нужно подтверждение" });
    const text = h("p", { text: action.summary });
    const args = action.arguments && Object.keys(action.arguments).length
      ? h("details", {}, h("summary", { text: "Параметры вызова" }), h("pre", { text: JSON.stringify(action.arguments, null, 2) }))
      : null;
    const errorLine = h("p", { class: "card-error", hidden: true });
    const approve = h("button", { type: "button", class: "btn primary", text: "Подтвердить" });
    const reject = h("button", { type: "button", class: "btn", text: "Отклонить" });
    const buttons = h("div", { class: "card-buttons" }, approve, reject);
    card.append(title, text, args, errorLine, buttons);
    turn.extras.append(card);

    const resolve = (label) => {
      card.classList.add("resolved");
      buttons.replaceChildren(h("span", { class: "card-result", text: label }));
      errorLine.hidden = true;
      if (state.pending && state.pending.card === card) {
        state.pending = null;
        updateNote();
      }
    };

    async function decide(approved) {
      if (state.busy) return;
      approve.disabled = reject.disabled = true;
      errorLine.hidden = true;
      state.busy = true;
      syncComposer();
      const next = createTurn();
      try {
        const reply = await (await postJson("/confirm", { session_id: sessionId, action_id: action.action_id, approved })).json();
        resolve(approved ? "Подтверждено" : "Отклонено");
        showReply(next, reply);
      } catch (error) {
        next.root.remove();
        approve.disabled = reject.disabled = false;
        errorLine.textContent = error.message;
        errorLine.hidden = false;
        scrollDown(true);
      } finally {
        state.busy = false;
        syncComposer();
      }
    }
    approve.addEventListener("click", () => decide(true));
    reject.addEventListener("click", () => decide(false));

    // Новое сообщение пользователя отменяет ожидающее действие на стороне агента
    state.pending = {
      card,
      cancel() {
        card.classList.add("resolved");
        buttons.replaceChildren(h("span", { class: "card-result", text: "Отменено новым сообщением" }));
      },
    };
    updateNote();
  }

  function showReply(turn, reply) {
    turn.finish(reply);
    renderArtifacts(turn, reply);
    if (reply.report_id) renderReportCard(turn, reply.report_id);
    if (reply.pending_action) renderPending(turn, reply.pending_action, reply.session_id || state.sessionId);
    scrollDown(true);
  }

  // --- Отправка --------------------------------------------------------------

  async function readBase64(file) {
    const dataUrl = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(new Error("Не удалось прочитать файл"));
      reader.readAsDataURL(file);
    });
    return dataUrl.slice(dataUrl.indexOf(",") + 1);
  }

  async function runChat(turn, body) {
    state.busy = true;
    syncComposer();
    const retry = () => {
      if (state.busy) return;
      turn.root.remove();
      runChat(createTurn(), body);
    };
    try {
      const response = await request("/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      let reply = null;
      let failure = null;
      for await (const { event, data } of sseEvents(response)) {
        if (event === "thinking") turn.thinking();
        else if (event === "tool_start") turn.toolStart(data);
        else if (event === "tool_end") turn.toolEnd(data);
        else if (event === "reply") reply = data;
        else if (event === "error") failure = new ApiError(data.status || 502, data.message || "Сбой агента.");
      }
      if (failure) throw failure;
      if (!reply) throw new ApiError(0, "Соединение прервалось до ответа агента.");
      showReply(turn, reply);
    } catch (error) {
      turn.fail(error instanceof ApiError ? error : new ApiError(0, "Нет связи с сервисом агента."), retry);
    } finally {
      state.busy = false;
      syncComposer();
      input.focus({ preventScroll: true });
    }
  }

  async function send(text) {
    text = text.trim();
    if (state.busy || !text) return;
    setComposerError("");
    const attached = state.attachments.slice();
    let images;
    try {
      images = await Promise.all(attached.map((a) => readBase64(a.file)));
    } catch (error) {
      setComposerError(error.message);
      return;
    }
    if (state.pending) {
      state.pending.cancel();
      state.pending = null;
      updateNote();
    }
    addUserMessage(text, attached);
    input.value = "";
    autosize();
    // Превью остаётся в ленте, поэтому objectURL не отзываем
    state.attachments = [];
    renderAttachments();
    const body = { session_id: state.sessionId, message: text };
    if (images.length) body.images = images;
    await runChat(createTurn(), body);
  }

  // --- Поле ввода ------------------------------------------------------------

  function syncComposer() {
    sendBtn.disabled = state.busy;
    sendBtn.textContent = state.busy ? "Работаю…" : "Отправить";
    for (const button of document.querySelectorAll(".chip")) button.disabled = state.busy;
  }

  function setComposerError(text) {
    const el = $("composer-error");
    el.textContent = text;
    el.hidden = !text;
  }

  function updateNote() {
    const note = $("composer-note");
    note.hidden = !state.pending;
    note.textContent = state.pending ? "Действие ждёт подтверждения. Новое сообщение отменит его." : "";
  }

  function autosize() {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 190) + "px";
  }

  function renderAttachments() {
    const box = $("attachments");
    box.hidden = !state.attachments.length;
    box.replaceChildren(
      ...state.attachments.map((item, index) =>
        h(
          "div",
          { class: "attachment" },
          h("img", { src: item.url, alt: "Превью: " + item.file.name }),
          h("button", {
            type: "button",
            "aria-label": "Убрать картинку " + item.file.name,
            text: "✕",
            onclick: () => {
              URL.revokeObjectURL(item.url);
              state.attachments.splice(index, 1);
              renderAttachments();
            },
          }),
        ),
      ),
    );
  }

  function addFiles(files) {
    setComposerError("");
    for (const file of files) {
      if (!IMAGE_TYPES.includes(file.type)) {
        setComposerError("Подходят только PNG, JPEG и WebP.");
        continue;
      }
      if (file.size > MAX_IMAGE_BYTES) {
        setComposerError("Картинка «" + file.name + "» больше 4 МБ.");
        continue;
      }
      if (state.attachments.length >= MAX_IMAGES) {
        setComposerError("Не больше " + MAX_IMAGES + " картинок в сообщении.");
        break;
      }
      state.attachments.push({ file, url: URL.createObjectURL(file) });
    }
    renderAttachments();
  }

  function bindComposer() {
    composer.addEventListener("submit", (event) => {
      event.preventDefault();
      send(input.value);
    });
    input.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        send(input.value);
      }
    });
    input.addEventListener("input", autosize);
    input.addEventListener("paste", (event) => {
      const files = Array.from(event.clipboardData ? event.clipboardData.files : []);
      if (files.length) {
        event.preventDefault();
        addFiles(files);
      }
    });
    $("attach").addEventListener("click", () => $("file").click());
    $("file").addEventListener("change", (event) => {
      addFiles(Array.from(event.target.files));
      event.target.value = "";
    });
    for (const type of ["dragenter", "dragover"]) {
      document.addEventListener(type, (event) => {
        if (!event.dataTransfer || !Array.from(event.dataTransfer.types).includes("Files")) return;
        event.preventDefault();
        composer.classList.add("dragging");
      });
    }
    for (const type of ["dragleave", "drop"]) {
      document.addEventListener(type, (event) => {
        if (type === "dragleave" && event.relatedTarget) return;
        composer.classList.remove("dragging");
      });
    }
    document.addEventListener("drop", (event) => {
      if (!event.dataTransfer || !event.dataTransfer.files.length) return;
      event.preventDefault();
      location.hash = "#/chat";
      addFiles(Array.from(event.dataTransfer.files));
    });
  }

  function renderChips() {
    $("chips").replaceChildren(
      ...EXAMPLES.map((example) =>
        h("button", { type: "button", class: "chip", onclick: () => send(example.text) }, example.label, h("small", { text: example.hint })),
      ),
    );
  }

  function newDialog() {
    if (state.busy) return;
    state.sessionId = newSessionId();
    state.pending = null;
    for (const item of state.attachments) URL.revokeObjectURL(item.url);
    state.attachments = [];
    renderAttachments();
    updateNote();
    setComposerError("");
    showEmpty();
    location.hash = "#/chat";
    input.focus();
  }

  // --- Лайтбокс ---------------------------------------------------------------

  function openLightbox(url) {
    const dialog = $("lightbox");
    dialog.querySelector("img").src = url;
    dialog.showModal();
  }

  function bindLightbox() {
    const dialog = $("lightbox");
    $("lightbox-close").addEventListener("click", () => dialog.close());
    dialog.addEventListener("click", (event) => {
      if (event.target === dialog) dialog.close();
    });
  }

  // --- Страницы: отчёты и блок-лист -------------------------------------------

  function loadingState(text) {
    return h("div", { class: "state", role: "status" }, h("div", { class: "spinner", "aria-hidden": "true" }), h("span", { text }));
  }

  function errorState(error, retry) {
    return h("div", { class: "state" }, h("div", { class: "error-box", role: "alert" }, h("span", { text: error.message }), h("button", { type: "button", class: "btn small", onclick: retry, text: "Повторить" })));
  }

  function pageShell(view, title, actions) {
    const inner = h("div", { class: "page-inner" }, h("div", { class: "page-head" }, h("h1", { text: title }), actions));
    view.replaceChildren(inner);
    return inner;
  }

  async function showReports() {
    const view = $("view-reports");
    const refresh = h("button", { type: "button", class: "btn small", text: "Обновить", onclick: showReports });
    const inner = pageShell(view, "Отчёты", refresh);
    const holder = h("div");
    inner.append(holder);
    holder.append(loadingState("Загружаю отчёты"));
    try {
      const reports = await getJson("/reports?limit=50");
      if (!reports.length) {
        holder.replaceChildren(h("div", { class: "state" }, h("p", { text: "Отчётов пока нет." }), h("p", { text: "Попросите агента проверить адрес и сохранить отчёт, он появится здесь." })));
        return;
      }
      holder.replaceChildren(
        h(
          "ul",
          { class: "list" },
          ...reports.map((r) =>
            h("li", {}, h("a", { class: "row", href: "#/reports/" + encodeURIComponent(r.report_id) }, verdictChip(r.verdict), h("span", { class: "host", text: r.host }), h("span", { class: "when", text: formatDate(r.created_at) }))),
          ),
        ),
      );
    } catch (error) {
      holder.replaceChildren(errorState(error, showReports));
    }
  }

  async function showReport(id) {
    const view = $("view-reports");
    const back = h("a", { class: "back", href: "#/reports", text: "К списку отчётов" });
    const inner = pageShell(view, "Отчёт", back);
    const holder = h("div");
    inner.append(holder);
    holder.append(loadingState("Загружаю отчёт"));
    try {
      const r = await getJson("/reports/" + encodeURIComponent(id));
      const panel = h("div", { class: "panel" });
      panel.append(
        h("div", { class: "meta" }, verdictChip(r.verdict), h("span", { text: "Уверенность: " + Math.round(r.confidence * 100) + "%" }), h("span", { text: formatDate(r.created_at) })),
        // Адрес — текстом, не ссылкой: открывать проверяемый сайт одним кликом незачем
        h("div", { class: "host", text: r.url }),
        h("div", { class: "answer" }, window.renderMarkdown(r.summary || "")),
      );
      if (r.has_screenshot) {
        const src = API + "/reports/" + encodeURIComponent(r.report_id) + "/screenshot.png";
        panel.append(h("img", { class: "report-shot", src, alt: "Скриншот страницы " + r.host, onclick: () => openLightbox(src) }));
      }
      if (Array.isArray(r.evidence) && r.evidence.length) {
        panel.append(
          h(
            "div",
            { class: "evidence" },
            h("h3", { text: "Доказательства" }),
            ...r.evidence.map((item) => h("details", {}, h("summary", { text: toolTitle(item.tool) }), h("pre", { text: JSON.stringify(item, null, 2) }))),
          ),
        );
      }
      holder.replaceChildren(panel);
    } catch (error) {
      holder.replaceChildren(
        error.status === 404
          ? h("div", { class: "state" }, h("p", { text: "Такого отчёта нет." }))
          : errorState(error, () => showReport(id)),
      );
    }
  }

  async function showBlocklist() {
    const view = $("view-blocklist");
    const refresh = h("button", { type: "button", class: "btn small", text: "Обновить", onclick: showBlocklist });
    const inner = pageShell(view, "Блок-лист", refresh);
    const holder = h("div");
    inner.append(holder);
    holder.append(loadingState("Загружаю блок-лист"));
    try {
      const entries = await getJson("/blocklist");
      if (!entries.length) {
        holder.replaceChildren(h("div", { class: "state" }, h("p", { text: "Блок-лист пуст." }), h("p", { text: "Попросите агента заблокировать хост: он покажет действие и дождётся вашего подтверждения." })));
        return;
      }
      const row = (e) =>
        h(
          "tr",
          {},
          h("td", { class: "host", "data-label": "Хост", text: e.host }),
          h("td", { "data-label": "Причина", text: e.reason }),
          h("td", { "data-label": "Добавил", text: e.added_by }),
          h("td", { "data-label": "Когда", text: formatDate(e.added_at) }),
        );
      holder.replaceChildren(
        h("table", { class: "data" }, h("thead", {}, h("tr", {}, ...["Хост", "Причина", "Добавил", "Когда"].map((t) => h("th", { scope: "col", text: t })))), h("tbody", {}, ...entries.map(row))),
      );
    } catch (error) {
      holder.replaceChildren(errorState(error, showBlocklist));
    }
  }

  // --- Навигация ----------------------------------------------------------------

  function route() {
    const parts = location.hash.replace(/^#\/?/, "").split("/");
    const section = ["reports", "blocklist"].includes(parts[0]) ? parts[0] : "chat";
    for (const name of ["chat", "reports", "blocklist"]) $("view-" + name).hidden = name !== section;
    for (const link of document.querySelectorAll("[data-nav]")) {
      if (link.dataset.nav === section) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
    if (section === "reports") {
      if (parts[1]) showReport(decodeURIComponent(parts[1]));
      else showReports();
    } else if (section === "blocklist") {
      showBlocklist();
    } else {
      input.focus({ preventScroll: true });
    }
  }

  // Расширение браузера открывает чат с #check=<URL>: расследование стартует само, один раз.
  // Фрагмент, а не query: он не уходит на сервер и не попадает в логи.
  function startCheckFromHash() {
    const match = /^#check=(.+)$/.exec(location.hash);
    if (!match) return;
    history.replaceState(null, "", location.pathname + location.search);
    let url;
    try {
      url = decodeURIComponent(match[1]);
    } catch (error) {
      return;
    }
    if (url.length > 2048 || !/^https?:\/\/\S+$/i.test(url)) return;
    send("Расширение заметило подозрительный сайт. Проверь ссылку: " + url);
  }

  renderChips();
  bindComposer();
  bindLightbox();
  syncComposer();
  $("new-chat").addEventListener("click", newDialog);
  window.addEventListener("hashchange", route);
  route();
  startCheckFromHash();
})();
