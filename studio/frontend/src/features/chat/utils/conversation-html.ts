// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import katex from "katex";
import {
  Marked,
  type MarkedExtension,
  Renderer,
  type Token,
  type TokenizerAndRendererExtension,
  type Tokens,
} from "marked";
import { cjkEmphasisForMarked } from "../../../lib/cjk-emphasis.ts";
import {
  LETTER,
  RTL_LETTER,
} from "../../../components/assistant-ui/rehype-auto-direction.ts";
import {
  type ConversationMarkdownMessage,
  roleLabel,
} from "./conversation-markdown.ts";
import { type Formula, findFormulas } from "./formulas.ts";

export {
  CONVERSATION_HTML_EXTENSION,
  CONVERSATION_HTML_FORMAT,
  CONVERSATION_HTML_LABEL,
  CONVERSATION_HTML_MIME_TYPE,
  CONVERSATION_PDF_EXTENSION,
  CONVERSATION_PDF_FORMAT,
  CONVERSATION_PDF_LABEL,
  CONVERSATION_PDF_MIME_TYPE,
} from "./conversation-html-format.ts";

export type ConversationHtmlMessage = ConversationMarkdownMessage & {
  readonly images?: readonly string[];
  readonly model?: string;
  readonly quant?: string;
};

export type NamedConversationHtml = {
  readonly title: string;
  readonly model?: string;
  readonly messages: readonly ConversationHtmlMessage[];
};

export function escapeHtml(text: string): string {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

// Only the details/summary raw tags are unescaped; other raw HTML shows as text.
const ALLOWED_RAW_TAG_PATTERN = /&lt;(\/?)(details|summary)&gt;/g;
const DATA_IMAGE_PATTERN =
  /^data:image\/(?:png|jpe?g|gif|webp);base64,[A-Za-z0-9+/=\s]+$/i;

export function isDataImage(src: string): boolean {
  return DATA_IMAGE_PATTERN.test(src);
}

function safeHref(raw: string): string | null {
  const value = raw.trim();
  if (value.startsWith("#")) return value;
  try {
    const url = new URL(value);
    return ["http:", "https:", "mailto:"].includes(url.protocol)
      ? url.href
      : null;
  } catch {
    return null;
  }
}

const MARKED_OPTIONS: MarkedExtension = {
  async: false,
  breaks: true,
  gfm: true,
  ...cjkEmphasisForMarked,
  renderer: {
    html({ text }: Tokens.HTML | Tokens.Tag): string {
      return escapeHtml(text).replace(ALLOWED_RAW_TAG_PATTERN, "<$1$2>");
    },
    link({ href, title, tokens }: Tokens.Link): string {
      const text = this.parser.parseInline(tokens);
      const url = safeHref(href);
      if (!url) return text;
      const titleAttr = title ? ` title="${escapeHtml(title)}"` : "";
      return `<a href="${escapeHtml(url)}"${titleAttr} rel="noopener noreferrer">${text}</a>`;
    },
    image({ href, text }: Tokens.Image): string {
      if (isDataImage(href)) {
        return `<img src="${escapeHtml(href)}" alt="${escapeHtml(text)}">`;
      }
      // A remote image would phone home when the file is opened, so keep it as a link.
      const url = safeHref(href);
      const label = escapeHtml(text || "image");
      return url
        ? `<a href="${escapeHtml(url)}" rel="noopener noreferrer">[${label}]</a>`
        : `[${label}]`;
    },
  },
};
const markdown = new Marked(MARKED_OPTIONS);

const autoDirection = (text: string) =>
  RTL_LETTER.test(text) ? ' dir="auto"' : "";

const NOT_PROSE = new Set(["checkbox", "code", "codespan", "def", "html", "image"]);

function firstLetter(tokens: readonly Token[]): string | undefined {
  for (const token of tokens) {
    if (NOT_PROSE.has(token.type)) continue;
    const inner =
      token.type === "list" ? token.items : "tokens" in token ? token.tokens : undefined;
    const letter = inner ? firstLetter(inner) : LETTER.exec(token.raw)?.[0];
    if (letter) return letter;
  }
  return undefined;
}

// dir="auto" skips children that have their own, so a list or quote needs an explicit side.
function withSide(html: string, tokens: readonly Token[]): string {
  const letter = firstLetter(tokens);
  if (!letter) return html;
  return html.replace(/^<\w+/, `$& dir="${RTL_LETTER.test(letter) ? "rtl" : "ltr"}"`);
}

// As rehype-auto-direction.ts does on the chat page, for replies with right-to-left text.
const RTL_OPTIONS: MarkedExtension = {
  renderer: {
    list(token) {
      return withSide(Renderer.prototype.list.call(this, token), token.items);
    },
    blockquote(token) {
      return withSide(Renderer.prototype.blockquote.call(this, token), token.tokens);
    },
    text(token) {
      const html = Renderer.prototype.text.call(this, token);
      return "tokens" in token && token.tokens
        ? `<span dir="${RTL_LETTER.test(token.raw) ? "auto" : "ltr"}">${html}</span>`
        : html;
    },
  },
  hooks: {
    postprocess: (html) =>
      html.replace(/<(?:p|h[1-6]|td|th)(?=[ >])/g, '$& dir="auto"'),
  },
};

// Marked must not read TeX as markdown; the mark's `<` ends a bare link before it.
const formulaMark = (index: number) => `<\uE000${index}\uE000>`;
const UNDRAWN_MARK_PATTERN = /&lt;\uE000(\d+)\uE000&gt;/g;
const LABEL_ENTITY_PATTERN = /&#(36|91|93);/g;

function formulaRule(drawn: readonly string[]): TokenizerAndRendererExtension {
  return {
    name: "formula",
    level: "inline",
    start: (src) => src.indexOf("<\uE000"),
    tokenizer(src) {
      const match = /^(<\uE000(\d+)\uE000>)(?:[ \t]*\n)?/.exec(src);
      if (!match) return undefined;
      const html = drawn[Number(match[2])];
      // A display formula fills its line, so a break after it would leave an empty one.
      const raw = /^<span class="[^"]*display/.test(html) ? match[0] : match[1];
      return { type: "formula", raw, html };
    },
    renderer: ({ html }) => html ?? "",
  };
}

function formulaHtml({ source, tex, display }: Formula, draw: boolean): string {
  if (draw && tex !== null) {
    try {
      return katex.renderToString(tex, {
        displayMode: display,
        strict: "ignore",
        // `false` would print a refused command's name and drop its arguments.
        trust: () => {
          throw new Error("untrusted");
        },
      });
    } catch {
      // KaTeX cannot draw it: show it as written.
    }
  }
  return `<span class="formula${display ? " formula-display" : ""}">${escapeHtml(source)}</span>`;
}

export function markdownToHtml(text: string, drawFormulas = false): string {
  const source = text.replace(/\r\n?/g, "\n");
  const formulas = findFormulas(source);

  let marked = "";
  let last = 0;
  for (const [index, { start, end, display }] of formulas.entries()) {
    const gap = display && (start === 0 || source[start - 1] === "\n") ? "\n" : "";
    marked += `${source.slice(last, start)}${gap}${formulaMark(index)}${gap}`;
    last = end;
  }
  marked += source.slice(last);
  const drawn = formulas.map((formula) => formulaHtml(formula, drawFormulas));
  const options: MarkedExtension[] = [];
  if (RTL_LETTER.test(source)) options.push(RTL_OPTIONS);
  if (drawn.length) options.push({ extensions: [formulaRule(drawn)] });
  const parser = options.length ? new Marked(MARKED_OPTIONS, ...options) : markdown;
  return (parser.parse(marked) as string)
    .replace(UNDRAWN_MARK_PATTERN, (_, index) =>
      escapeHtml(formulas[Number(index)]?.source ?? ""),
    )
    .replace(LABEL_ENTITY_PATTERN, (_, code) => String.fromCharCode(Number(code)));
}

function roleClass(role: string): string {
  return ["user", "assistant", "system", "tool"].includes(role)
    ? role
    : "other";
}

function renderMessages(
  messages: readonly ConversationHtmlMessage[],
  drawFormulas: boolean,
): string {
  return messages
    .map(({ role, content, images = [], model, quant }) => ({
      role,
      content,
      model,
      quant,
      pictures: images
        .filter(isDataImage)
        .map((src) => `<p><img src="${escapeHtml(src)}" alt=""></p>`)
        .join(""),
    }))
    .filter(({ content, pictures }) => content.trim() || pictures)
    .map(({ role, content, pictures, model, quant }) => {
      const html =
        role === "user" || role === "system"
          ? escapeHtml(content)
          : `\n${markdownToHtml(content, drawFormulas)}`;
      const heading = model
        ? `<h3 class="role model-name">${escapeHtml(model)}${quant ? ` <span class="quant">${escapeHtml(quant)}</span>` : ""}</h3>`
        : `<h3 class="role">${escapeHtml(roleLabel(role))}</h3>`;
      return `<section class="message ${roleClass(role)}">\n${heading}\n<div class="content"${role === "user" || role === "system" ? autoDirection(content) : ""}>${pictures}${html}</div>\n</section>`;
    })
    .join("\n");
}

export function buildConversationHtmlBody(
  conversations: readonly NamedConversationHtml[],
  drawFormulas = false,
): string {
  const rendered = conversations
    .map(({ title, model, messages }) => ({ title, model, body: renderMessages(messages, drawFormulas) }))
    .filter(({ body }) => body);
  return rendered
    .map(({ title, model, body }) => {
      const heading = rendered.length > 1
        ? `<h2 class="conversation-title"${autoDirection(title)}>${escapeHtml(title)}</h2>\n`
        : "";
      const metadata = rendered.length > 1 && model ? `<p class="model">Model: ${escapeHtml(model)}</p>\n` : "";
      return `<article class="conversation">\n${heading}${metadata}${body}\n</article>`;
    })
    .join("\n<hr>\n");
}

export const CONVERSATION_EXPORT_CSS = `
body { font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; font-size: 11pt; line-height: 1.5; color: #1f2328; overflow-wrap: break-word; }
h1 { font-size: 18pt; margin: 0 0 4pt 0; }
.meta { color: #6e7781; font-size: 9pt; margin: 0 0 16pt 0; }
.conversation-title { font-size: 14pt; margin: 18pt 0 8pt 0; }
.message { margin: 0 0 14pt 0; padding: 8pt 12pt; border-left: 3pt solid #d0d7de; }
.message.user { background-color: #f6f8fa; border-left-color: #8c959f; }
.message.user .content, .message.system .content { white-space: pre-wrap; }
.message.system { border-left-color: #bf8700; }
.message.tool { border-left-color: #8250df; }
.role { font-size: 9pt; text-transform: uppercase; letter-spacing: 0.04em; color: #57606a; margin: 0 0 4pt 0; }
.model-name { text-transform: none; letter-spacing: normal; }
.quant { font-weight: normal; }
.content h1, .content h2, .content h3, .content h4 { font-size: 12pt; margin: 10pt 0 4pt 0; }
p { margin: 0 0 6pt 0; }
li > :is(p, h1, h2, h3, h4, h5, h6) { text-align: -webkit-match-parent; text-align: match-parent; }
pre { background-color: #f6f8fa; padding: 6pt 8pt; font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 9pt; white-space: pre-wrap; word-wrap: break-word; }
code { font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 9.5pt; }
blockquote { margin: 0 0 6pt 0; padding-inline-start: 10pt; border-inline-start: 2pt solid #d0d7de; color: #57606a; }
table { direction: ltr; border-collapse: collapse; margin: 0 0 6pt 0; }
th, td { border: 1px solid #d0d7de; padding: 3pt 6pt; text-align: start; }
details { margin: 0 0 6pt 0; color: #57606a; }
summary { font-style: italic; }
img { max-width: 100%; }
a { color: #0969da; }
hr { border: 0; border-top: 1px solid #d0d7de; margin: 18pt 0; }
.formula { font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 9.5pt; white-space: pre-wrap; }
.formula-display { display: block; }
.katex-display { overflow-x: auto; overflow-y: hidden; }
pre, code, .formula, .katex { direction: ltr; unicode-bidi: isolate; }
`;

export function hasDrawnFormulas(body: string): boolean {
  return body.includes('<span class="katex');
}

/** A standalone file: inline styles only, and a CSP so nothing in the chat can run or load. */
export function buildConversationHtmlDocument(
  title: string,
  body: string,
  formulaCss = "",
  exportedAt: Date = new Date(),
): string {
  const safeTitle = escapeHtml(
    title.replace(/\s+/g, " ").trim() || "Conversation",
  );
  return `<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'${formulaCss && "; font-src data:"}">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="generator" content="Unsloth">
<title>${safeTitle}</title>
<style>${formulaCss}${CONVERSATION_EXPORT_CSS}
body { max-width: 820px; margin: 32px auto; padding: 0 20px; }
@media print { body { margin: 0 auto; } .message { break-inside: avoid-page; } }
</style>
</head>
<body>
<header>
<h1${autoDirection(safeTitle)}>${safeTitle}</h1>
<p class="meta">Exported from Unsloth on ${escapeHtml(exportedAt.toLocaleString())}</p>
</header>
${body}
</body>
</html>
`;
}
