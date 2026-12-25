// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const KEPT =
  /^(?:p|h[1-6]|blockquote|ul|ol|li|table|thead|tbody|tr|th|td|code|strong|b|em|i|del|s|sup|sub)$/;
const AROUND = /^(?:ul|ol|table|thead|tbody|tr)$/;
const PIECES = ["data-reasoning-list-continuation", "data-table-continuation"];
const BLOCK_START = /^<(?:div|p|h[1-6r]|blockquote|[uo]l|table|pre)\b/;

const escape = (text: string) =>
  text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");

const letters = (text: string) => text.replace(/\s+/g, "");

const isCopied = (style: CSSStyleDeclaration) => style.visibility === "visible" && style.userSelect !== "none";

// Reasoning draws its code without a <pre>.
const isCodeBlock = (element: Element) =>
  element.tagName === "PRE" || /\baui-reasoning-code-lines\b/.test(element.getAttribute("class") ?? "");

/**
 * The selection as a small text/html without the styles that make the browser's own slow. Empty when
 * plain text loses nothing, or when the words are not those of `text`, the plain copy.
 */
export function selectionHtml(range: Range, text: string): string {
  const { startContainer, startOffset, endContainer, endOffset } = range;
  const ancestor = range.commonAncestorContainer;
  const top = ancestor.nodeType === 1 ? (ancestor as Element) : ancestor.parentElement;
  let around: Element | null = null;
  for (let element = top; element; element = element.parentElement) {
    if (isCodeBlock(element)) return "";
    if (element.tagName === "A") around = element;
  }
  if (!top) return "";
  const tag = top.tagName.toLowerCase();
  const outside = AROUND.test(tag) ? top.parentElement : top;
  let words = "";
  // Long reasoning is drawn in pieces, which would be pasted as separate blocks, steps and headers.
  let split = false;

  // Only where it changes, as the place it is pasted in reads left to right.
  const direction = (element: Element): string => {
    const parent = element.parentElement;
    const side = getComputedStyle(element).direction;
    const around = !parent || parent === outside ? "ltr" : getComputedStyle(parent).direction;
    return side === around ? "" : ` dir="${side}"`;
  };

  const link = (element: Element, inner: string): string => {
    const href = element.getAttribute("href") ?? "";
    return !/^(?:https?:|mailto:)/i.test(href) ? inner : `<a href="${escape(href)}">${inner}</a>`;
  };

  const codeBlock = (pre: Element, cut: boolean): string => {
    const frame = pre.parentElement;
    if (pre.tagName !== "PRE" && !/\baui-reasoning-code-first\b/.test(frame?.className ?? "")) split = true;
    // Each line is drawn as its own block, with no line break in the page.
    const lines = Array.from(pre.querySelectorAll("code > .block"));
    let code = "";
    for (const line of lines.length > 0 ? lines : [pre]) {
      let data = line.textContent ?? "";
      if (cut) {
        if (!range.intersectsNode(line)) continue;
        const part = range.cloneRange();
        if (!line.contains(startContainer)) part.setStart(line, 0);
        if (!line.contains(endContainer)) part.setEnd(line, line.childNodes.length);
        data = part.toString();
      }
      code += data.endsWith("\n") ? data : `${data}\n`;
    }
    // The selection only touches the block at its edge.
    if (cut && !code.trim()) return "";
    words += code;
    const language = /(?:^|\s)(language-[\w+#-]+)/.exec(
      `${pre.className} language-${frame?.getAttribute("data-language") ?? ""}`,
    )?.[1];
    return `<pre${direction(pre)}><code${language ? ` class="${language}"` : ""}>${escape(code.replace(/\n$/, ""))}</code></pre>`;
  };

  const spans = (element: Element): string =>
    ["colspan", "rowspan"]
      .map((span) => {
        const cells = element.getAttribute(span);
        return cells ? ` ${span}="${escape(cells)}"` : "";
      })
      .join("");

  // A cut says that the selection starts or ends inside this element.
  const children = (parent: Element, cutStart: boolean, cutEnd: boolean): string[] => {
    const nodes = Array.from(parent.childNodes);
    const style = getComputedStyle(parent);
    const startsHere = parent === startContainer;
    const endsHere = parent === endContainer;
    let first = 0;
    let last = nodes.length - 1;
    if (cutStart) {
      first = startsHere ? startOffset : nodes.findIndex((node) => node.contains(startContainer));
    }
    if (cutEnd) {
      last = endsHere ? endOffset - 1 : nodes.findIndex((node) => node.contains(endContainer));
    }
    return nodes.map((node, index) => {
      if (index < first && parent !== top && /^T[DH]$/.test(node.nodeName)) {
        // Cells before the selection keep the others under their own column.
        const cell = node.nodeName.toLowerCase();
        return `<${cell}${spans(node as Element)}></${cell}>`;
      }
      if (index < first || index > last) return "";
      const from = cutStart && !startsHere && index === first;
      const to = cutEnd && !endsHere && index === last;
      if (node.nodeType === 1) return write(node as Element, from, to);
      if (node.nodeType !== 3) return "";
      const data = (node as Text).data.slice(from ? startOffset : 0, to ? endOffset : undefined);
      if (data.trim() && !isCopied(style)) return "";
      words += data;
      const html = escape(data);
      if (!/^(?:pre|break)/.test(style.whiteSpace)) return html;
      const spaced =
        style.whiteSpace === "pre-line"
          ? html
          : html
              .replace(/ {2,}|(?<=\n) /g, (run) => "&nbsp;".repeat(run.length))
              .replace(/\t+/g, '<span style="white-space: pre">$&</span>');
      return spaced.replaceAll("\n", "<br>");
    });
  };

  const write = (element: Element, cutStart: boolean, cutEnd: boolean): string => {
    const tag = element.tagName.toLowerCase();
    const { display } = getComputedStyle(element);
    // A diagram brings its own style sheet.
    if (display === "none" || tag === "style") return "";
    if (tag === "br" || tag === "hr") return `<${tag}>`;
    if (PIECES.some((piece) => element.hasAttribute(piece))) split = true;
    if (isCodeBlock(element)) return codeBlock(element, cutStart || cutEnd);
    if (tag === "img") {
      const alt = isCopied(getComputedStyle(element)) ? (element.getAttribute("alt") ?? "") : "";
      words += alt;
      return escape(alt);
    }

    const parts = children(element, cutStart, cutEnd);
    const inner = parts.join("");
    // The selection only touches an empty item or cell at its edge; elsewhere they keep the count.
    const counts = tag === "li" ? !cutStart && !cutEnd : (tag === "td" || tag === "th") && !cutEnd;
    const inline = /^(?:inline|contents)/.test(display);
    // The space between two words can have an element of its own.
    if (!inner.trim() && !counts) return inline ? inner : "";
    if (tag === "a") return link(element, inner);
    const name = element.getAttribute("data-streamdown") === "strong" ? "strong" : tag;
    if (!KEPT.test(name)) {
      const turned = direction(element);
      if (!turned && (inline || BLOCK_START.test(inner))) return inner;
      return inline ? `<span${turned}>${inner}</span>` : `<div${turned}>${inner}</div>`;
    }

    let attributes = direction(element);
    if (tag === "ol" || tag === "ul") {
      const nodes = element.childNodes;
      const items = parts.filter((_, index) => nodes[index].nodeName === "LI");
      const first = items.findIndex(Boolean);
      // The words of one step are not a list.
      if (element === top && items.filter(Boolean).length === 1) return items[first].replace(/^<li[^>]*>|<\/li>$/g, "");
      const start = Number(element.getAttribute("start") ?? 1) + first;
      if (tag === "ol" && start !== 1) attributes += ` start="${start}"`;
    }
    attributes += spans(element);
    return `<${name}${attributes}>${inner}</${name}>`;
  };

  let html = AROUND.test(tag) ? write(top, true, true) : children(top, true, true).join("");
  if (/^t(?:head|body|r)$/.test(tag)) html = `<table${direction(top)}>${html}</table>`;
  if (/^t(?:able|head|body|r)$/.test(tag) && html.match(/<t[dh]\b[^>]*>(?!<\/t[dh]>)/g)?.length === 1) {
    html = html.replace(/<\/?t[a-z]+[^>]*>/g, "");
  }
  if (around) html = link(around, html);
  const structured = /<(?!\/?(?:p|div|br|span)\b)/.test(html);
  return structured && !split && letters(words) === letters(text) ? html : "";
}
