// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface PasteNode {
  nodeType: number;
  style?: { textDecorationLine?: string };
  nodeName: string;
  childNodes: ArrayLike<PasteNode>;
  textContent: string | null;
  getAttribute?: (name: string) => string | null;
}

type Ctx = {
  space: "collapse" | "line" | "pre"; bold: boolean; italic: boolean; strike?: boolean;
  buttons: "disclosure" | "all" | "none"; labels: boolean; scoped: boolean;
  table?: { needsPlainRows: boolean };
  math?: { converted: boolean };
  hidden?: boolean;
};

const STRUCTURE =
  /<a\s[^>]*\bhref|<(?:table|ul|ol|h[1-6]|blockquote|pre|strong|em|del|strike|s|b|i)[\s>]|font-weight:\s*(?:bold|[6-9]00)|font-style:\s*italic|text-decoration(?:-line)?\s*:[^:;"'<>]*\bline-through\b|<input\b(?=[^<>]*\bcheckbox\b)[^<>]*\bdisabled\b|<li\b(?=[^<>]*\brole\s*=\s*["']?checkbox\b)[^<>]*\baria-checked\s*=\s*["']?(?:true|false)\b/i;
const SKIP = new Set([
  "SCRIPT", "STYLE", "HEAD", "TITLE", "META", "LINK", "NOSCRIPT", "TEMPLATE",
  "SVG", "SELECT", "TEXTAREA", "IMG", "PICTURE", "VIDEO",
  "AUDIO", "IFRAME", "OBJECT", "CANVAS",
]);
const BLOCK = new Set([
  "P", "DIV", "SECTION", "ARTICLE", "MAIN", "ASIDE",
  "FIGURE", "FIGCAPTION", "DL", "DT", "DD", "BODY", "HTML", "CAPTION",
]);
const SCOPE = new Set(["ARTICLE", "ASIDE", "MAIN", "SECTION"]);
const INDENT = "\u0001";
const FENCE_OPEN = "\u0002";
const FENCE_CLOSE = "\u0003";
const CODE = "\u0004";
const CODE_BLOCK = "\u0005";
const STRIKE = "\u0006";
const BOLD = "\u0007";
const ITALIC = "\u000e";
const DONE = "\u000f";
const TODO = "\u0010";
const PAIRED: Record<string, string> = { [STRIKE]: "~~", [BOLD]: "**", [ITALIC]: "*" };
const PRIVATE = new RegExp(`[${INDENT}${FENCE_OPEN}${FENCE_CLOSE}${CODE}${CODE_BLOCK}${STRIKE}${BOLD}${ITALIC}${DONE}${TODO}]`, "g");
const text = (node: PasteNode) => (node.textContent ?? "").replace(PRIVATE, "");

function attr(node: PasteNode, name: string): string {
  return node.getAttribute?.(name) ?? "";
}

function wikiImage(node: PasteNode): boolean {
  return node.nodeName.toUpperCase() === "IMG" &&
    /(?:^|\s)mwe-math-fallback-image(?:-inline|-display|-block)?(?:\s|$)/.test(attr(node, "class"));
}

function wikiMath(node: PasteNode, tag: string, ctx: Ctx): string {
  if (tag !== "IMG" && !/(?:^|\s)mwe-math-element(?:\s|$)/.test(attr(node, "class"))) return "";
  const data = tag !== "IMG" && attr(node, "data-mw");
  let source: unknown;
  let display = attr(node, "display") === "block" || attr(node, "class").includes("mwe-math-element-block");
  if (data) {
    try {
      const math = JSON.parse(data);
      source = math?.body?.extsrc;
      display ||= math?.attrs?.display === "block";
    } catch {
      return "";
    }
  } else {
    const image = tag === "SPAN" ? elements(node).find(wikiImage) : node;
    if (!image || !wikiImage(image)) return "";
    display ||= /mwe-math-fallback-image-(?:display|block)\b/.test(attr(image, "class"));
    source = attr(image, "alt").trim().replace(/^\{\\(?:display|text)style\b((?:[^{}]|\{[^{}]*\})*)\}$/, "$1");
  }
  if (typeof source !== "string") return "";
  let tex = source.replace(PRIVATE, "").trim().replace(/^\\(?:display|text)style\b\s*/, "");
  if (!tex) return "";
  if (ctx.math) ctx.math.converted = true;
  if (!display && /[\r\n]/.test(tex)) {
    if (tex.includes("%")) display = true;
    else tex = tex.replace(/[\r\n]+/g, " ");
  }
  if (ctx.table && (display || tex.includes("|"))) ctx.table.needsPlainRows = true;
  if (display) return `\n\n${FENCE_OPEN}${CODE_BLOCK}$$\n${tex}\n$$${FENCE_CLOSE}\n\n`;
  let delimiter = "$";
  for (const [run] of tex.matchAll(/\$+/g)) {
    if (run.length >= delimiter.length) delimiter = `${run}$`;
  }
  const pad = tex.startsWith("$") || tex.endsWith("$") ? " " : "";
  return `${FENCE_OPEN}${CODE}${delimiter}${pad}${tex}${pad}${delimiter}${FENCE_CLOSE}`;
}

function elements(node: PasteNode): PasteNode[] {
  return Array.from(node.childNodes).filter((child) => child.nodeType === 1);
}

const FLEX = /display:\s*(?:inline-)?(?:flex|grid)/i;

const struck = (node: PasteNode, ctx: Ctx) =>
  !ctx.strike && /(?:^|\s)line-through(?:\s|$)/.test(node.style?.textDecorationLine ?? "");
const holdsBlocks = (node: PasteNode): boolean =>
  elements(node).some((child) => /^(?:UL|OL|TABLE|PRE|BLOCKQUOTE|H[1-6])$/i.test(child.nodeName) || holdsBlocks(child));

function children(node: PasteNode, ctx: Ctx): string {
  if (struck(node, ctx) && !holdsBlocks(node)) return wrap(STRIKE, children(node, { ...ctx, strike: true }));
  const parts = Array.from(node.childNodes);
  const flex = ctx.labels && FLEX.test(attr(node, "style"));
  if (!flex && node.nodeName.toUpperCase() !== "BUTTON") {
    let out = "";
    let afterLi = false;
    for (const part of parts) {
      const piece = convert(part, ctx);
      if (afterLi && piece.replace(MARKS, "").trim()) {
        if (!piece.startsWith("\n")) out += "\n";
        afterLi = false;
      }
      out += piece;
      if (part.nodeType === 1 && part.nodeName.toUpperCase() === "LI") afterLi = true;
    }
    return out;
  }
  // Button parts copy with no space, so add one where the parts are visibly apart.
  let said = "";
  const inner = parts.map((part, i) => {
    const words = convert(part, ctx);
    const next = words.trim() ? text(part) : words;
    const boxes = part.nodeType === 1 && parts[i - 1]?.nodeType === 1;
    const apart = (flex || boxes) && Boolean(said && next);
    const space = apart && !continues(said, next) ? " " : "";
    said = `${said}${apart ? "\n" : ""}${next}`.slice(-32);
    return space + words;
  });
  return inner.join("");
}

function named(node: PasteNode, ctx: Ctx): string {
  if (ctx.buttons !== "disclosure") return children(node, ctx);
  const all: Ctx = { ...ctx, buttons: "all" };
  const says = (words: string) => /[\p{L}\p{N}]/u.test(words);
  const buttons = (at: PasteNode): number =>
    at.nodeName.toUpperCase() === "BUTTON"
      ? Number(says(convert(at, all)))
      : elements(at).reduce((count, child) => count + buttons(child), 0);
  const inner = children(node, { ...ctx, buttons: "none" });
  return says(inner) || buttons(node) > 1 ? inner : children(node, all);
}

function continues(said: string, next: string): boolean {
  if (/\s$/.test(said) || /^[\s.,:;!?%)\]]/.test(next) || /[\p{Sc}#@([]$/u.test(said)) return true;
  if (/^\p{N}/u.test(next)) {
    if (/(?:\p{N}\n[.,:]|(?:^|\s)[-+−±])$/u.test(said)) return true;
    if (/(?:^|\n)\p{N}{1,2}:$/u.test(said)) return /^\p{N}{2}(?:$|:|\s*[ap]m\b)/iu.test(next);
    if (!/\p{N}[.,]$/u.test(said)) return false;
    // 1234. 56 is one amount; Step 1. 2 minutes and 2024, 25 people are not.
    const short = /(?:^|\P{N})\p{N}{1,3}[.,]$/u.test(said);
    const words = [/\p{L}[^\n]*$/u.test(said), /^[\p{N}.,]+\s*\p{L}/u.test(next)].filter(Boolean).length;
    return words < (short ? 2 : 1);
  }
  return /\p{N}$/u.test(said) && /^\/\p{L}/u.test(next);
}

const FENCED = new RegExp(`${FENCE_OPEN}[\\s\\S]*?${FENCE_CLOSE}`, "g");

function trimLineEnd(line: string): string {
  let end = line.length;
  while (end > 0 && " \t\u00a0".includes(line[end - 1])) end--;
  return line.slice(0, end);
}

const NOT_STYLE = new RegExp(`[^${STRIKE}${BOLD}${ITALIC}]`, "g");
const TASK_PREFIX = new RegExp(`(^|\\n)([ \\t\\u00a0${FENCE_OPEN}${FENCE_CLOSE}${STRIKE}${BOLD}${ITALIC}]*)([${DONE}${TODO}])`, "g");
const INLINE_GAP = new RegExp(`(?:[ \\t\\u00a0]|${FENCE_OPEN}[ \\t\\u00a0]*${FENCE_CLOSE})+`, "y");
const MULTI_GAP = new RegExp(`(?:\\s|${FENCE_OPEN}\\s*${FENCE_CLOSE})+`, "y");
const FENCE_SPACE = new RegExp(`${FENCE_OPEN}[ \\t\\u00a0]+`, "y");
const KEEP_BREAK = new RegExp(
  `${FENCE_OPEN}${CODE_BLOCK}|(?:[-|>]|#+|\\d+\\.) |(?:${FENCE_OPEN}\\s*${FENCE_CLOSE}|[${STRIKE}${BOLD}${ITALIC}])*[${DONE}${TODO}]`,
  "y",
);
const BLANK = `(?:\\s|${FENCE_OPEN}\\s*${FENCE_CLOSE})`;
const TASK_START = new RegExp(`^(?:${BLANK}|[${STRIKE}${BOLD}${ITALIC}])*[${DONE}${TODO}]`);
const BLANK_ENDS = new RegExp(`^${BLANK}+|${FENCE_OPEN}\\s+${FENCE_CLOSE}\\s*$`, "g");
const TRAILING_BLANK = new RegExp(`${FENCE_OPEN}\\s+${FENCE_CLOSE}\\s*$`);
const STRAY_BOX = new RegExp(`[${DONE}${TODO}]`, "g");
const EMPTY_FENCE = `${FENCE_OPEN}${FENCE_CLOSE}`;
const HIDDEN_STYLE = /(?:^|;)\s*(?:display:\s*none|visibility:\s*hidden)(?=$|[\s;!])/i;

const matchAt = (pattern: RegExp, value: string, index: number) => {
  pattern.lastIndex = index;
  return pattern.exec(value)?.[0] ?? "";
};

const isHidden = (node: PasteNode, parent: Ctx, style = attr(node, "style")) =>
  Boolean(parent.hidden || node.getAttribute?.("hidden") != null || HIDDEN_STYLE.test(style));

// Only at the start of a line. Tasks of a GitHub issue can arrive without their list.
function taskMarkers(item: string): string {
  if (!item.includes(DONE) && !item.includes(TODO)) return item;
  let out = "";
  let pos = 0;
  TASK_PREFIX.lastIndex = 0;
  for (let m = TASK_PREFIX.exec(item); m; m = TASK_PREFIX.exec(item)) {
    const [full, start, prefix, box] = m;
    out += item.slice(pos, m.index);
    const fences = prefix.replace(NOT_MARKS, "");
    let marks = prefix.replace(NOT_STYLE, "");
    let end = m.index + full.length;
    while (marks) {
      while (item.startsWith(EMPTY_FENCE, end)) end += EMPTY_FENCE.length;
      if (item[end] !== marks.at(-1)) break;
      marks = marks.slice(0, -1);
      end++;
    }
    const gap = matchAt(MULTI_GAP, item, end);
    const afterGap = end + gap.length;
    let open = "";
    let keepBreak = false;
    if (!gap.includes("\n") || afterGap === item.length || !matchAt(KEEP_BREAK, item, afterGap)) {
      end = afterGap;
      const lead = matchAt(FENCE_SPACE, item, end);
      if (lead) {
        open = FENCE_OPEN;
        end += lead.length;
      }
    } else {
      keepBreak = true;
      end += matchAt(INLINE_GAP, item, end).length;
      while (end < afterGap && item[end] === FENCE_OPEN) {
        const close = item.indexOf(FENCE_CLOSE, end);
        const nextNl = close < 0 ? -1 : item.indexOf("\n", close + 1);
        if (nextNl < 0 || nextNl >= afterGap) break;
        end = close + 1;
      }
    }
    const sep = !keepBreak && end < item.length && item[end] !== "\n" && !item.startsWith(`${FENCE_OPEN}\n`, end) ? " " : "";
    out += `${start}${fences}[${box === DONE ? "x" : " "}]${sep}${marks}${open}`;
    pos = end;
    TASK_PREFIX.lastIndex = end;
  }
  return (out + item.slice(pos)).replace(STRAY_BOX, "");
}

function clean(text: string): string {
  const fences: string[] = [];
  // Trim per line: a `[ \t\u00a0]+ ` regex is quadratic on long space runs.
  return taskMarkers(text)
    .replace(FENCED, (block) => `${FENCE_OPEN}${fences.push(block) - 1}${FENCE_CLOSE}`)
    .split("\n")
    .map(trimLineEnd)
    .join("\n")
    .replace(/\n[ \t]+/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim()
    .replace(new RegExp(`${FENCE_OPEN}(\\d+)${FENCE_CLOSE}`, "g"), (_, i: string) => fences[Number(i)]);
}

const EDGE = new RegExp(`[\\s${FENCE_OPEN}${FENCE_CLOSE}]`);
const MARKS = new RegExp(`[${FENCE_OPEN}${FENCE_CLOSE}]`, "g");
const NOT_MARKS = new RegExp(`[^${FENCE_OPEN}${FENCE_CLOSE}]`, "g");

// Move edge whitespace past fence marks, so `**bold **` never forms.
function edges(inner: string): [string, string, string] {
  // A backtracking edge regex is quadratic on long whitespace runs.
  let start = 0;
  let end = inner.length;
  while (start < end && EDGE.test(inner[start])) start++;
  while (end > start && EDGE.test(inner[end - 1])) end--;
  const [head, body, tail] = [inner.slice(0, start), inner.slice(start, end), inner.slice(end)];
  const marks = (s: string) => s.replace(NOT_MARKS, "");
  const space = (s: string, keep: boolean) => {
    const ws = s.replace(MARKS, "");
    return keep && ws && ws !== s ? `${FENCE_OPEN}${ws}${FENCE_CLOSE}` : ws;
  };
  return [space(head, true), `${marks(head)}${body}${marks(tail)}`, space(tail, tail.includes("\n"))];
}

const PARAGRAPH = new RegExp(`\\n[ \\t\\u00a0${FENCE_OPEN}${FENCE_CLOSE}]*\\n`, "g");
const CODE_RANGE = new RegExp(`${FENCE_OPEN}[${CODE}${CODE_BLOCK}][^${FENCE_CLOSE}]*${FENCE_CLOSE}`, "g");
const MATH_OR_BRACKET = new RegExp(`${FENCE_OPEN}[${CODE}${CODE_BLOCK}]\\$[^${FENCE_CLOSE}]*${FENCE_CLOSE}|[[\\]]`, "g");

function paragraphs(body: string): string[] {
  const code = [...body.matchAll(CODE_RANGE)].map((m) => [m.index, m.index + m[0].length]);
  const parts: string[] = [];
  let last = 0;
  let j = 0;
  for (const m of body.matchAll(PARAGRAPH)) {
    while (j < code.length && code[j][1] <= m.index) j++;
    if (j < code.length && code[j][0] <= m.index) continue;
    parts.push(body.slice(last, m.index), m[0]);
    last = m.index + m[0].length;
  }
  parts.push(body.slice(last));
  return parts;
}

// Emphasis and link text cannot span paragraphs, so each paragraph is built alone.
function perParagraph(inner: string, build: (body: string) => string): string {
  const [lead, body, trail] = edges(inner);
  const core = body.replaceAll(`${FENCE_OPEN}${FENCE_CLOSE}`, "");
  const block = core.startsWith(`${FENCE_OPEN}${CODE_BLOCK}`) && core.indexOf(FENCE_CLOSE) === core.length - 1;
  if (block || !body.replace(MARKS, "")) return inner;
  const parts = paragraphs(body);
  if (parts.length === 1) return `${lead}${build(body)}${trail}`;
  let open = false;
  const pieces = parts.map((part, i) => {
    const reopen = open ? FENCE_OPEN : "";
    const o = part.lastIndexOf(FENCE_OPEN);
    const c = part.lastIndexOf(FENCE_CLOSE);
    if (o !== c) open = o > c;
    const piece = `${reopen}${part}${open ? FENCE_CLOSE : ""}`;
    return i % 2 ? piece : perParagraph(piece, build);
  });
  return `${lead}${pieces.join("")}${trail}`;
}

const wrap = (marker: string, inner: string) => perParagraph(inner, (body) => `${marker}${body}${marker}`);

function safeHref(raw: string): string | null {
  const href = raw.trim();
  if (!/^(?:https?:|mailto:)/i.test(href)) return null;
  return href.replace(/ /g, "%20").replace(/\(/g, "%28").replace(/\)/g, "%29");
}

function codeSpan(text: string): string {
  const longest = Math.max(0, ...(text.match(/`+/g) ?? []).map((run) => run.length));
  const ticks = "`".repeat(longest + 1);
  const pad = text.startsWith("`") || text.endsWith("`") ? " " : "";
  return `${ticks}${pad}${text}${pad}${ticks}`;
}

function isLine(node: PasteNode): boolean {
  const classes = attr(node, "class").split(/\s+/);
  return (
    BLOCK.has(node.nodeName.toUpperCase()) ||
    /^(?:li|tr)$/i.test(node.nodeName) ||
    // Prism calls pieces of a line "token line" and "token block".
    (!classes.includes("token") && (classes.includes("block") || classes.includes("line"))) ||
    /(?:^|;)\s*display:\s*(?:block|flex|grid)/i.test(attr(node, "style"))
  );
}

// textContent drops <br> and block-drawn line ends.
function preText(node: PasteNode): string {
  if (node.nodeType === 3) return text(node);
  if (node.nodeName.toUpperCase() === "BR") return "\n";
  const parts: string[] = [];
  let ended = false;
  for (const child of Array.from(node.childNodes)) {
    const part = preText(child);
    if (!part) continue;
    const line = isLine(child);
    if ((line || (ended && !part.startsWith("\n"))) && parts.at(-1)?.endsWith("\n") === false) parts.push("\n");
    parts.push(part);
    ended = line;
  }
  return parts.join("");
}

function preBlock(node: PasteNode): string {
  const code = elements(node).find((child) => child.nodeName.toUpperCase() === "CODE");
  const cls = `${attr(node, "class")} ${code ? attr(code, "class") : ""}`;
  const lang = /(?:language|lang)-([\w+#-]+)/.exec(cls)?.[1] ?? "";
  const body = preText(node).replace(/\n$/, "");
  const fence = "`".repeat(Math.max(3, ...(body.match(/`{3,}/g) ?? []).map((run) => run.length + 1)));
  return `\n\n${FENCE_OPEN}${CODE_BLOCK}${fence}${lang}\n${body}\n${fence}${FENCE_CLOSE}\n\n`;
}

function list(node: PasteNode, ctx: Ctx, ordered: boolean): string {
  const start = Number.parseInt(attr(node, "start"), 10);
  let index = Number.isNaN(start) ? 1 : start;
  const lines: string[] = [];
  for (const item of elements(node)) {
    const tag = item.nodeName.toUpperCase();
    if (tag === "UL" || tag === "OL") {
      for (const line of list(item, ctx, tag === "OL").split("\n"))
        lines.push(`${INDENT.repeat(ordered ? 3 : 2)}${line}`);
      continue;
    }
    const marker = ordered ? `${index++}.` : "-";
    let fenced = false;
    const itemHidden = isHidden(item, ctx);
    const itemCtx = resolve(item, itemHidden && !ctx.hidden ? { ...ctx, hidden: true } : ctx);
    // Google Docs keeps the state on the item itself, and its box is a picture.
    const ticked = !itemHidden && attr(item, "role").toLowerCase() === "checkbox" ? attr(item, "aria-checked").toLowerCase() : "";
    const box = ticked === "true" ? DONE : ticked === "false" ? TODO : "";
    const inner = children(item, itemCtx);
    const marked = TASK_START.test(inner)
      ? inner.replace(BLANK_ENDS, "")
      : box
        ? box + inner.replace(TRAILING_BLANK, "")
        : inner;
    const body = clean(marked)
      .split("\n")
      .filter((line) => {
        const keep = fenced || line.trim() !== "";
        const open = line.lastIndexOf(FENCE_OPEN);
        const close = line.lastIndexOf(FENCE_CLOSE);
        if (open !== close) fenced = open > close;
        return keep;
      });
    const [first = "", ...rest] = body;
    lines.push(`${marker} ${first}`);
    for (const line of rest) lines.push(line ? `${INDENT.repeat(marker.length + 1)}${line}` : "");
  }
  return lines.join("\n");
}

function tableRows(node: PasteNode, ctx: Ctx): [PasteNode, Ctx][] {
  const rows: [PasteNode, Ctx][] = [];
  for (const child of elements(node)) {
    const tag = child.nodeName.toUpperCase();
    if (tag === "TR") rows.push([child, resolve(child, ctx)]);
    else if (tag === "THEAD" || tag === "TBODY" || tag === "TFOOT") rows.push(...tableRows(child, resolve(child, ctx)));
  }
  return rows;
}

// `/\s* \s*/` is quadratic on long whitespace runs.
const flatten = (text: string) =>
  text
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean)
    .join(" ");

function span(cell: PasteNode, name: string, max: number): number {
  const value = Number.parseInt(attr(cell, name), 10);
  return Number.isFinite(value) && value > 0 ? Math.min(value, max) : 1;
}

function table(node: PasteNode, ctx: Ctx): string {
  const layout = { needsPlainRows: false };
  const physical = tableRows(node, { ...ctx, table: layout });
  const rows: string[][] = physical.map(() => []);
  physical.forEach(([row, rowCtx], r) => {
    let c = 0;
    for (const cell of elements(row).filter((child) => /^T[DH]$/i.test(child.nodeName))) {
      while (rows[r][c] !== undefined) c++;
      const text = clean(named(cell, resolve(cell, rowCtx))).replaceAll(INDENT, "");
      const cols = span(cell, "colspan", 1000);
      const down = span(cell, "rowspan", physical.length - r);
      for (let dr = 0; dr < down; dr++)
        for (let dc = 0; dc < cols; dc++) rows[r + dr][c + dc] = dr === 0 && dc === 0 ? text : "";
      c += cols;
    }
  });
  const width = Math.max(0, ...rows.map((row) => row.length));
  if (rows.length === 0 || width === 0) return children(node, ctx);
  const line = (cells: string[]) =>
    `| ${Array.from({ length: width }, (_, i) => flatten(cells[i] ?? "").replace(/\|/g, "\\|")).join(" | ")} |`;
  const [head, ...body] = rows;
  const caption = elements(node).find((child) => child.nodeName.toUpperCase() === "CAPTION");
  const captionText = caption ? clean(children(caption, resolve(caption, ctx))) : "";
  const title = captionText.includes(CODE_BLOCK) ? captionText : flatten(captionText);
  if (layout.needsPlainRows) {
    if (ctx.table) ctx.table.needsPlainRows = true;
    const plain = rows.map((row) => row.join(row.some((cell) => cell.includes("\n")) ? "\n\n" : "\t").trim());
    return [title, ...plain].filter(Boolean).join("\n\n");
  }
  return [...(title ? [title, ""] : []), line(head), `| ${Array(width).fill("---").join(" | ")} |`, ...body.map(line)].join("\n");
}

function resolve(node: PasteNode, parent: Ctx): Ctx {
  const declared = [...attr(node, "style").toLowerCase().matchAll(/white-space:\s*([\w-]+)/g)].at(-1)?.[1];
  if (declared === undefined) return parent;
  const space = declared === "pre-line" ? "line" : /^(?:pre|break-spaces)/.test(declared) ? "pre" : "collapse";
  return space === parent.space ? parent : { ...parent, space };
}

const LETTERS: Record<string, string> = { bold: "mathbf", "double-struck": "mathbb", script: "mathcal", fraktur: "mathfrak" };

function mathText(node: PasteNode, asShown: boolean): string | null {
  const tag = node.nodeName.toUpperCase();
  const parts = elements(node);
  if (tag === "MSPACE") return Number.parseFloat(attr(node, "width")) > 0 ? (asShown ? " " : "\\;") : "";
  if (/^M(?:N|I|O|TEXT)$/.test(tag)) {
    if (parts.length) return null;
    const shown = text(node).replaceAll("\u2212", "-").replaceAll("\u2061", asShown ? " " : "");
    const variant = attr(node, "mathvariant");
    if (variant && variant !== "normal") {
      const letters = LETTERS[variant];
      return letters && !asShown && /^[A-Za-z0-9]+$/.test(shown) ? `\\${letters}{${shown}}` : null;
    }
    const operator = tag !== "MTEXT" && /^\p{L}{2}/u.test(shown);
    if (asShown) return operator ? null : shown;
    if (!shown.trim()) return shown;
    if (/[\\^~]/.test(shown)) return null;
    const tex = shown.replace(/[%#&_{}]/g, "\\$&").replaceAll("$", "\\textdollar ").replaceAll("|", tag === "MTEXT" ? "\\textbar{}" : "\\vert{}");
    if (tag === "MTEXT") return `\\text{${tex}}`;
    return operator ? `\\operatorname{${tex}}` : tex;
  }
  const inner = parts.map((part) => mathText(part, asShown));
  if (inner.includes(null)) return null;
  if (tag === "MROW" || tag === "MSTYLE") return inner.join("");
  if (asShown) return null;
  if (tag === "MSQRT") return `\\sqrt{${inner.join("")}}`;
  const [left, right, power] = inner as string[];
  if (!left || !right) return null;
  if (tag === "MFRAC" && Number.parseFloat(attr(node, "linethickness")) === 0) return `{${left} \\atop ${right}}`;
  if (tag === "MFRAC") return `\\frac{${left}}{${right}}`;
  const base = left.length === 1 ? left : `{${left}}`;
  if (tag === "MSUP") return `${base}^{${right}}`;
  if (tag === "MSUB") return `${base}_{${right}}`;
  return tag === "MSUBSUP" && power ? `${base}_{${right}}^{${power}}` : null;
}

function katex(node: PasteNode): string | null {
  if (!/(?:^|\s)katex(?:\s|$)/.test(attr(node, "class"))) return null;
  const [accessible, visual, extra] = elements(node);
  if (!accessible || !visual || extra) return null;
  if (attr(accessible, "class") !== "katex-mathml" || attr(visual, "class") !== "katex-html") return null;
  const [math] = elements(accessible);
  if (math?.nodeName.toUpperCase() !== "MATH") return null;
  const [semantics] = elements(math);
  if (semantics?.nodeName.toUpperCase() !== "SEMANTICS") return null;
  const [expression, annotation] = elements(semantics);
  if (!expression) return null;
  const tex = annotation?.nodeName.toUpperCase() === "ANNOTATION" && attr(annotation, "encoding") === "application/x-tex"
    ? text(annotation).trim()
    : "";
  const block = attr(math, "display") === "block";
  if (!block) {
    const shown = tex ? !/[\^_\\{*]/.test(tex) && tex.replaceAll("~", " ") : mathText(expression, true)?.trim();
    if (shown) return shown;
  }
  // Even an escaped dollar would end the formula.
  const value = tex ? tex.replaceAll("\\$", "\\textdollar ") : mathText(expression, false)?.trim();
  if (!value) return null;
  return block ? `\n\n$$\n${value}\n$$\n\n` : `$${value}$`;
}

function convert(node: PasteNode, parent: Ctx): string {
  if (node.nodeType === 3) {
    const value = text(node);
    if (parent.space === "pre") return `${FENCE_OPEN}${value.replaceAll("\u00a0", " ")}${FENCE_CLOSE}`;
    if (parent.space === "collapse") return value.replace(/[^\S\u00a0]+/g, " ");
    return value
      .replace(/[^\S\n\u00a0]+/g, " ")
      .replace(/ ?\n ?/g, "\n")
      .replace(/\n{3,}/g, (run) => `${FENCE_OPEN}${run}${FENCE_CLOSE}`);
  }
  if (node.nodeType !== 1) return "";
  const tag = node.nodeName.toUpperCase();
  if (tag === "MATH" || tag === "IMG" || tag === "SPAN") {
    const formula = wikiMath(node, tag, parent);
    if (formula) return formula;
  }
  if (SKIP.has(tag)) return "";
  const style = attr(node, "style").toLowerCase();
  const hidden = isHidden(node, parent, style);
  if (tag === "INPUT") {
    // An interactive checkbox's checked attribute can describe its initial state, not the current one.
    const isTask = !hidden && attr(node, "type").toLowerCase() === "checkbox" && node.getAttribute?.("disabled") != null;
    if (!isTask) return "";
    return node.getAttribute?.("checked") != null ? DONE : TODO;
  }
  const ctx = resolve(node, hidden && !parent.hidden ? { ...parent, hidden } : parent);
  switch (tag) {
    case "BR":
      return "\n";
    case "BUTTON": {
      const discloses = /^(?:true|false)$/.test(attr(node, "aria-expanded")) && /^(?:false)?$/.test(attr(node, "aria-haspopup"));
      if (ctx.buttons === "none" || (ctx.buttons === "disclosure" && !discloses)) return "";
      return ` ${children(node, { ...ctx, labels: true })} `;
    }
    case "NAV":
    case "HEADER":
    case "FOOTER":
      return `\n\n${children(node, tag !== "NAV" && ctx.scoped ? ctx : { ...ctx, buttons: "none" })}\n\n`;
    case "HR":
      return "\n\n---\n\n";
    case "A": {
      const raw = attr(node, "href").trim();
      const href = safeHref(raw);
      const inner = children(node, ctx);
      if (!href) return inner;
      const [lead, text, trail] = edges(inner);
      const plain = text.replace(MARKS, "");
      if (!plain || plain === raw || plain === href || `mailto:${plain}` === raw) return `${lead}${href}${trail}`;
      const linked = perParagraph(inner, (body) => {
        const label = body.replace(MATH_OR_BRACKET, (part) => part.length === 1 ? `\\${part}` : part);
        return `[${label}](${href})`;
      });
      // Link syntax cannot hold code blocks, so the URL goes after them.
      return linked === inner ? `${inner.trimEnd()}\n\n${href}\n\n` : linked;
    }
    case "STRONG":
    case "B":
      // Google Docs wraps every copy in <b style="font-weight:normal">.
      if (ctx.bold || /font-weight:\s*(?:normal|[1-4]00)/.test(style)) return children(node, ctx);
      return wrap(BOLD, children(node, { ...ctx, bold: true }));
    case "EM":
    case "I":
      if (ctx.italic) return children(node, ctx);
      return wrap(ITALIC, children(node, { ...ctx, italic: true }));
    case "DEL":
    case "S":
    case "STRIKE":
      return ctx.strike ? children(node, ctx) : wrap(STRIKE, children(node, { ...ctx, strike: true }));
    case "CODE":
      return `${FENCE_OPEN}${CODE}${codeSpan(text(node))}${FENCE_CLOSE}`;
    case "PRE":
      return preBlock(node);
    case "H1":
    case "H2":
    case "H3":
    case "H4":
    case "H5":
    case "H6": {
      const title = clean(named(node, { ...ctx, bold: true })).replace(/\n+/g, " ");
      return title ? `\n\n${"#".repeat(Number(tag[1]))} ${title}\n\n` : "\n\n";
    }
    case "BLOCKQUOTE":
      return `\n\n${clean(children(node, ctx))
        .split("\n")
        .map((line) => (line ? `> ${line}` : ">"))
        .join("\n")}\n\n`;
    case "UL":
    case "OL":
      return `\n\n${list(node, ctx, tag === "OL")}\n\n`;
    // Firefox copies items without their list when the selection starts inside one.
    case "LI":
      return `\n${list({ nodeType: 1, nodeName: "UL", childNodes: [node], textContent: null }, ctx, false)}`;
    case "TABLE":
      return `\n\n${table(node, ctx)}\n\n`;
    case "SPAN": {
      const strike = struck(node, ctx);
      const formula = katex(node);
      if (ctx.math && formula !== null) ctx.math.converted = true;
      let inner = formula ?? children(node, {
        ...ctx,
        strike: ctx.strike || strike,
        bold: ctx.bold || /font-weight:\s*(?:bold|[6-9]00)/.test(style),
        italic: ctx.italic || /font-style:\s*italic/.test(style),
      });
      if (!ctx.italic && /font-style:\s*italic/.test(style)) inner = wrap(ITALIC, inner);
      if (!ctx.bold && /font-weight:\s*(?:bold|[6-9]00)/.test(style)) inner = wrap(BOLD, inner);
      return strike ? wrap(STRIKE, inner) : inner;
    }
    default:
      if (!BLOCK.has(tag)) return children(node, ctx);
      return `\n\n${children(node, SCOPE.has(tag) ? { ...ctx, scoped: true } : ctx)}\n\n`;
  }
}

const TOUCHING = new RegExp(`([${STRIKE}${BOLD}${ITALIC}])\\1`, "g");
const ADJACENT_SPANS = new RegExp("([`$])" + FENCE_CLOSE + FENCE_OPEN + CODE + "\\1", "g");
// Outside fences non-breaking spaces are layout; in code they may be data.
const FINAL = new RegExp(`${FENCE_OPEN}([\\s\\S]*?)${FENCE_CLOSE}|[${STRIKE}${BOLD}${ITALIC}]|[${INDENT}\u00a0]|[${FENCE_OPEN}${FENCE_CLOSE}${CODE}${CODE_BLOCK}]`, "g");

// Runs that touch share one pair of marks: Markdown does not read ~~a~~~~b~~.
function joined(marked: string): string {
  const next = marked.replace(TOUCHING, "");
  return next === marked ? marked : joined(next);
}

export function htmlNodeToMarkdown(root: PasteNode, requireMath = false): string {
  const math = requireMath ? { converted: false } : undefined;
  const result = convert(root, { space: "collapse", bold: false, italic: false, buttons: "disclosure", labels: false, scoped: false, math });
  if (math && !math.converted) return "";
  return joined(clean(result)).replace(ADJACENT_SPANS, `$1${FENCE_CLOSE} ${FENCE_OPEN}${CODE}$1`).replace(
    FINAL,
    (mark, fenced?: string) =>
      PAIRED[mark] ?? (fenced !== undefined ? fenced.replaceAll(INDENT, " ").replaceAll(CODE, "").replaceAll(CODE_BLOCK, "") : mark === INDENT || mark === "\u00a0" ? " " : ""),
  );
}

const squash = (text: string) => text.replace(/\s+/g, " ").trim();

export function richPasteMarkdown(
  data: Pick<DataTransfer, "getData" | "types"> | null | undefined,
  parse: (html: string) => PasteNode | null = parseHtml,
): string | null {
  if (!data) return null;
  if (Array.from(data.types ?? []).includes("vscode-editor-data")) return null;
  const html = data.getData("text/html");
  if (!html) return null;
  const structured = STRUCTURE.test(html);
  if (!structured && !html.includes("katex-mathml") && !html.includes("mwe-math-")) return null;
  const root = parse(html);
  if (!root) return null;
  const markdown = htmlNodeToMarkdown(root, !structured).trim();
  const plain = data.getData("text/plain");
  if (!markdown || squash(markdown) === squash(plain)) return null;
  return `${plain.slice(0, plain.length - plain.trimStart().length)}${markdown}${plain.slice(plain.trimEnd().length)}`;
}

function parseHtml(html: string): PasteNode | null {
  if (typeof DOMParser === "undefined") return null;
  return new DOMParser().parseFromString(html, "text/html").body as unknown as PasteNode;
}

export function insertAtCaret(
  input: HTMLTextAreaElement,
  text: string,
  fallback: (next: string, caret: number) => void,
): void {
  input.focus();
  const { selectionStart, selectionEnd, value } = input;
  if (value && text.includes("$$\n")) {
    if (selectionStart && value[selectionStart - 1] !== "\n" && /^[ \t]*\$\$\n/.test(text)) {
      text = "\n\n" + text.trimStart();
    }
    if (selectionEnd < value.length && value[selectionEnd] !== "\n" && /\n\$\$[ \t]*$/.test(text)) {
      text = text.trimEnd() + "\n\n";
    }
  }
  // execCommand is the only insertion that joins the native undo stack.
  if (document.execCommand?.("insertText", false, text)) return;
  fallback(value.slice(0, selectionStart) + text + value.slice(selectionEnd), selectionStart + text.length);
}

interface MarkdownPasteEvent {
  clipboardData: (Pick<DataTransfer, "getData" | "types"> & { files?: ArrayLike<unknown> }) | null;
  currentTarget: HTMLTextAreaElement;
  preventDefault: () => void;
}

export function pasteAsMarkdown(
  event: MarkdownPasteEvent,
  setText: (next: string) => void,
  parse?: (html: string) => PasteNode | null,
): void {
  // Let the input handle files, so a copied image still attaches.
  if (event.clipboardData?.files?.length) return;
  const markdown = richPasteMarkdown(event.clipboardData, parse);
  if (markdown === null) return;
  event.preventDefault();
  const input = event.currentTarget;
  insertAtCaret(input, markdown, (next, caret) => {
    setText(next);
    requestAnimationFrame(() => input.setSelectionRange(caret, caret));
  });
}
