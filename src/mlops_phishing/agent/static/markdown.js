/* Безопасный Markdown: текст модели может содержать то, что подсунул атакующий сайт.
 *
 * Поэтому разметка строится DOM-узлами и textContent, а не склейкой HTML-строки: сырой
 * текст никогда не вставляется как HTML, экранировать нечего и обойти экранирование нельзя.
 * Ссылки — только http/https; голые URL в ссылки не превращаются (ссылка на фишинговый сайт
 * в один клик не нужна). Поддержано: заголовки, списки, таблицы, цитаты, блоки кода,
 * **жирный**, *курсив*, `код`, [текст](url).
 */
(function () {
  "use strict";

  const INLINE = /`([^`\n]+)`|\*\*([^*\n]+?)\*\*|\*([^*\s][^*\n]*?)\*|\[([^\]\n]+)\]\(([^)\s]+)\)/g;
  const TABLE_SEPARATOR = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;
  const BLOCK_START = /^(#{1,6}\s|```|>\s?|\s*[-*+]\s+|\s*\d+[.)]\s+|-{3,}\s*$)/;

  function safeHref(raw) {
    try {
      const url = new URL(raw);
      return url.protocol === "http:" || url.protocol === "https:" ? url.href : null;
    } catch {
      return null;
    }
  }

  function inline(text, parent) {
    let last = 0;
    // matchAll клонирует регулярку: у рекурсивных вызовов (жирный внутри ссылки) свой lastIndex
    for (const m of text.matchAll(INLINE)) {
      if (m.index > last) parent.append(text.slice(last, m.index));
      if (m[1] !== undefined) {
        const code = document.createElement("code");
        code.textContent = m[1];
        parent.append(code);
      } else if (m[2] !== undefined) {
        const strong = document.createElement("strong");
        inline(m[2], strong);
        parent.append(strong);
      } else if (m[3] !== undefined) {
        const em = document.createElement("em");
        inline(m[3], em);
        parent.append(em);
      } else {
        const href = safeHref(m[5]);
        if (href) {
          const a = document.createElement("a");
          a.href = href;
          a.target = "_blank";
          a.rel = "noopener noreferrer";
          inline(m[4], a);
          parent.append(a);
        } else {
          parent.append(m[0]); // небезопасная схема: остаётся текстом
        }
      }
      last = m.index + m[0].length;
    }
    if (last < text.length) parent.append(text.slice(last));
  }

  function splitRow(line) {
    return line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
  }

  function table(lines, start) {
    const wrap = document.createElement("div");
    wrap.className = "table-wrap";
    const tbl = document.createElement("table");
    const head = document.createElement("thead");
    const headRow = document.createElement("tr");
    for (const cell of splitRow(lines[start])) {
      const th = document.createElement("th");
      inline(cell, th);
      headRow.append(th);
    }
    head.append(headRow);
    const body = document.createElement("tbody");
    let i = start + 2;
    for (; i < lines.length && lines[i].includes("|") && lines[i].trim() !== ""; i++) {
      const tr = document.createElement("tr");
      for (const cell of splitRow(lines[i])) {
        const td = document.createElement("td");
        inline(cell, td);
        tr.append(td);
      }
      body.append(tr);
    }
    tbl.append(head, body);
    wrap.append(tbl);
    return [wrap, i];
  }

  function render(source) {
    const out = document.createDocumentFragment();
    const lines = String(source).replace(/\r\n?/g, "\n").split("\n");
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      let m;
      if (line.trim() === "") {
        i++;
      } else if (/^```/.test(line)) {
        const code = [];
        for (i++; i < lines.length && !/^```/.test(lines[i]); i++) code.push(lines[i]);
        i++; // закрывающий забор
        const pre = document.createElement("pre");
        const codeEl = document.createElement("code");
        codeEl.textContent = code.join("\n");
        pre.append(codeEl);
        out.append(pre);
      } else if ((m = /^(#{1,6})\s+(.*)$/.exec(line))) {
        // Заголовок ответа не должен перебивать заголовок страницы: # и ## → h3, ### → h4, глубже → h5
        const h = document.createElement("h" + (3 + Math.max(0, Math.min(m[1].length - 2, 2))));
        inline(m[2], h);
        out.append(h);
        i++;
      } else if (/^-{3,}\s*$/.test(line)) {
        out.append(document.createElement("hr"));
        i++;
      } else if (line.includes("|") && i + 1 < lines.length && TABLE_SEPARATOR.test(lines[i + 1])) {
        const [node, next] = table(lines, i);
        out.append(node);
        i = next;
      } else if (/^>\s?/.test(line)) {
        const quote = [];
        for (; i < lines.length && /^>\s?/.test(lines[i]); i++) quote.push(lines[i].replace(/^>\s?/, ""));
        const bq = document.createElement("blockquote");
        bq.append(render(quote.join("\n")));
        out.append(bq);
      } else if (/^\s*([-*+]|\d+[.)])\s+/.test(line)) {
        const ordered = /^\s*\d+[.)]\s+/.test(line);
        const list = document.createElement(ordered ? "ol" : "ul");
        const marker = ordered ? /^\s*\d+[.)]\s+(.*)$/ : /^\s*[-*+]\s+(.*)$/;
        for (; i < lines.length && marker.test(lines[i]); i++) {
          const li = document.createElement("li");
          inline(marker.exec(lines[i])[1], li);
          list.append(li);
        }
        out.append(list);
      } else {
        const para = [];
        for (; i < lines.length && lines[i].trim() !== "" && (para.length === 0 || !BLOCK_START.test(lines[i])); i++) {
          para.push(lines[i]);
        }
        const p = document.createElement("p");
        para.forEach((text, idx) => {
          if (idx) p.append(document.createElement("br"));
          inline(text, p);
        });
        out.append(p);
      }
    }
    return out;
  }

  window.renderMarkdown = render;
})();
