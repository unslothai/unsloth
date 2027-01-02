// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { decodeNamedCharacterReference } from "decode-named-character-reference";
import emojiRegex from "emoji-regex";
import type { Nodes, Root, RootContent } from "mdast";
import { fromMarkdown } from "mdast-util-from-markdown";
import { gfmFromMarkdown } from "mdast-util-gfm";
import { mathFromMarkdown } from "mdast-util-math";
import { gfm } from "micromark-extension-gfm";
import { math } from "micromark-extension-math";
import { defaultRehypePlugins } from "streamdown";
import { restoreApproximatePrices } from "../../../lib/approximate-prices.ts";
import { cjkEmphasis } from "../../../lib/cjk-emphasis.ts";
import { normalizeEscapedInlineMath } from "../../../lib/escaped-inline-math.ts";
import { preprocessLaTeX } from "../../../lib/latex.ts";
import { withoutSourceMarks } from "../../../components/assistant-ui/citation-refs.ts";
import { stripAudioPlayerTags } from "./audio-player-tag.ts";

// Tags the chat renders; any other `<tag>` (`Vec<T>`, `<script>`) stays on the page as text.
const SCHEMA_TAGS = new Set(
  (defaultRehypePlugins.sanitize as [unknown, { tagNames?: string[] }])[1]
    .tagNames,
);
// Elements that start a new line on the page; other schema tags join their text (`H<sub>2</sub>O`).
const LINE_TAGS = new Set(
  "br p div li ul ol dl dt dd tr table thead tbody tfoot blockquote pre hr section details summary h1 h2 h3 h4 h5 h6".split(
    " ",
  ),
);
function removeTtsEmojis(text: string): string {
  let removed = false;
  const cleaned = text.replace(emojiRegex(), (emoji, offset, source) => {
    if (emoji === "\u{1F51F}") return "10";
    const keycap = /^([\d#*])\uFE0F?\u20E3$/.exec(emoji);
    if (keycap) return keycap[1];
    if (
      source[offset + emoji.length] === "\uFE0E" ||
      ([...emoji].length === 1 &&
        /\p{Emoji}/u.test(emoji) &&
        !/\p{Emoji_Presentation}/u.test(emoji))
    ) {
      return emoji;
    }
    removed = true;
    return " ";
  });
  return removed
    ? cleaned
        .replace(/[ \t]+([,.;:!?])/g, "$1")
        .replace(/[ \t]{2,}/g, " ")
        .trim()
    : cleaned;
}

/** Voices speak raw markup, so only the shown words are read (#12547). */
export function markdownToSpeechText(markdown: string): string {
  const reply = withoutSourceMarks(stripAudioPlayerTags(markdown));
  let root: Root;
  try {
    // Matches the chat renderer's preprocessing, else "$5 and $10" parses as math.
    const source = preprocessLaTeX(normalizeEscapedInlineMath(reply));
    root = fromMarkdown(source, {
      extensions: [
        gfm(),
        math({ singleDollarTextMath: true }),
        cjkEmphasis,
      ],
      mdastExtensions: [gfmFromMarkdown(), mathFromMarkdown()],
    });
    restoreApproximatePrices(root, source);
  } catch {
    return removeTtsEmojis(reply);
  }
  const out: string[] = [];
  const notes: string[] = [];
  for (const node of root.children) {
    // Footnotes render after the reply, so they are read there too.
    collectBlocks(
      node,
      node.type === "footnoteDefinition" ? notes : out,
      false,
    );
  }
  return removeTtsEmojis(
    [...out, ...notes].filter((block) => block.length > 0).join("\n"),
  );
}

function collectBlocks(
  node: RootContent,
  out: string[],
  inList: boolean,
): void {
  switch (node.type) {
    case "paragraph":
      out.push(inList ? sentence(inline(node)) : inline(node).trim());
      return;
    // The full stop adds a pause, else lines run together when spoken.
    case "heading":
      out.push(sentence(inline(node)));
      return;
    case "code":
      out.push(node.value);
      return;
    case "math":
      out.push(mathToSpeech(node.value));
      return;
    case "table":
      for (const row of node.children) {
        const cells = row.children.map((cell) => removeTtsEmojis(inline(cell)));
        if (cells.some((cell) => cell.trim())) {
          out.push(sentence(cells.join(", ")));
        }
      }
      return;
    // The sanitizer unwraps raw HTML, so its text shows on the page.
    case "html":
      out.push(
        htmlText(node.value)
          .split("\n")
          .map((line) => line.replace(/\s+/g, " ").trim())
          .filter(Boolean)
          .join("\n"),
      );
      return;
    case "thematicBreak":
    case "definition":
    case "yaml":
      return;
    case "listItem":
      for (const child of node.children) collectBlocks(child, out, true);
      return;
    default:
      if ("children" in node) {
        for (const child of node.children) {
          collectBlocks(child as RootContent, out, inList);
        }
      }
  }
}

function inline(node: Nodes): string {
  switch (node.type) {
    case "text":
    case "inlineCode":
      return node.value;
    case "inlineMath":
      return mathToSpeech(node.value);
    case "break":
      return "\n";
    case "image":
    case "imageReference":
      return node.alt ?? "";
    case "html":
      return htmlText(node.value);
    case "footnoteReference":
      return "";
    default:
      return "children" in node ? node.children.map(inline).join("") : "";
  }
}

function htmlText(html: string): string {
  return html
    .replace(/<!--[\s\S]*?-->/g, "")
    .replace(
      /<\/?([a-z][^\s/<>]*)(?:[^<>"']|"[^"]*"|'[^']*')*>/gi,
      (tag, name: string) => {
        const lower = name.toLowerCase();
        if (!SCHEMA_TAGS.has(lower)) return tag;
        if (lower === "td" || lower === "th") return " ";
        return LINE_TAGS.has(lower) ? "\n" : "";
      },
    )
    .replace(/&(#x[\da-f]+|#\d+|[a-z][a-z\d]*);/gi, (ref, body: string) => {
      if (body[0] !== "#") return decodeNamedCharacterReference(body) || ref;
      const hex = body[1] === "x" || body[1] === "X";
      const code = Number.parseInt(body.slice(hex ? 2 : 1), hex ? 16 : 10);
      return code > 0 && code <= 0x10ffff ? String.fromCodePoint(code) : ref;
    });
}

function sentence(text: string): string {
  const trimmed = removeTtsEmojis(text).trim();
  if (!trimmed || /[.!?:;,…]$/.test(trimmed)) return trimmed;
  return `${trimmed}.`;
}

const MATH_SYMBOLS: Record<string, string> = {
  "=": "equals",
  "+": "plus",
  "-": "minus",
  "<": "less than",
  ">": "greater than",
  "*": "times",
  "/": "over",
  "'": "prime",
  "&": "",
  "~": "",
};
const MATH_COMMANDS: Record<string, string> = {
  pm: "plus or minus",
  mp: "minus or plus",
  times: "times",
  cdot: "times",
  div: "divided by",
  le: "less than or equal to",
  leq: "less than or equal to",
  ge: "greater than or equal to",
  geq: "greater than or equal to",
  ne: "not equal to",
  neq: "not equal to",
  approx: "approximately",
  equiv: "is equivalent to",
  propto: "is proportional to",
  infty: "infinity",
  to: "to",
  rightarrow: "to",
  Rightarrow: "implies",
  implies: "implies",
  iff: "if and only if",
  in: "in",
  notin: "not in",
  forall: "for all",
  exists: "there exists",
  cup: "union",
  cap: "intersection",
  subset: "subset of",
  subseteq: "subset of",
  cdots: "dots",
  ldots: "dots",
  dots: "dots",
  "%": "percent",
  "&": "and",
  "|": "norm",
  Vert: "norm",
  lVert: "norm",
  rVert: "norm",
};
const MATH_LIMITS: Record<string, [string, string]> = {
  sum: ["sum", "from"],
  prod: ["product", "from"],
  int: ["integral", "from"],
  lim: ["limit", "as"],
};
const MATH_TEXT = new Set("text textrm textbf textit mbox".split(" "));
const MATH_ACCENTS: Record<string, string> = {
  hat: "hat",
  widehat: "hat",
  bar: "bar",
  overline: "bar",
  tilde: "tilde",
  widetilde: "tilde",
  dot: "dot",
  ddot: "double dot",
};
const MATH_SILENT = new Set(
  "left right big Big bigg Bigg displaystyle textstyle quad qquad mathbf mathit mathsf mathtt mathrm mathcal mathbb mathfrak boldsymbol bm boxed underline limits nolimits".split(
    " ",
  ),
);
const MATH_ENV_ARGS = new Set(
  "array darray subarray alignat alignat* alignedat".split(" "),
);
const MATH_ROW_SPACE_RE = /\s*\[\s*-?[\d.]+\s*[a-z]{2}\s*\]/y;
const MATH_NAME_RE = /[A-Za-z]+/y;
const MATH_LETTER_RE = /^[A-Za-z]/;
const MATH_SPACE_RE = /\s/;

function mathToSpeech(tex: string): string {
  let at = 0;
  const skipSpace = () => {
    while (MATH_SPACE_RE.test(tex[at] ?? "")) at++;
  };
  const group = (): string => {
    skipSpace();
    if (tex[at] !== "{") return token();
    at++;
    let spoken = "";
    while (at < tex.length && tex[at] !== "}") spoken += token();
    at++;
    return ` ${spoken} `;
  };
  const rawGroup = (): string => {
    skipSpace();
    if (tex[at] !== "{") return token();
    const start = at + 1;
    let depth = 0;
    do {
      if (tex[at] === "{") depth++;
      else if (tex[at] === "}") depth--;
      at++;
    } while (depth > 0 && at < tex.length);
    return ` ${tex.slice(start, depth ? at : at - 1).replace(/[{}]/g, "")} `;
  };
  const command = (name: string): string => {
    switch (name) {
      case "frac":
      case "dfrac":
      case "tfrac":
      case "cfrac":
        return ` ${group()} over ${group()} `;
      case "binom":
        return ` ${group()} choose ${group()} `;
      case "sqrt": {
        skipSpace();
        const end = tex[at] === "[" ? tex.indexOf("]", at) : -1;
        const index = end > 0 ? mathToSpeech(tex.slice(at + 1, end)) : "";
        if (end > 0) at = end + 1;
        const root = !index
          ? "square root"
          : index === "3"
            ? "cube root"
            : `${index}th root`;
        return ` ${root} of ${group()} `;
      }
      case "vec":
        return ` vector ${group()} `;
      case "$":
        return "$";
      case "\\": {
        MATH_ROW_SPACE_RE.lastIndex = at;
        if (MATH_ROW_SPACE_RE.test(tex)) at = MATH_ROW_SPACE_RE.lastIndex;
        return " , ";
      }
      case "operatorname":
        if (tex[at] === "*") at++;
        return " ";
      case "begin":
        if (MATH_ENV_ARGS.has(rawGroup().trim())) rawGroup();
        return " ";
      case "end":
        rawGroup();
        return " ";
    }
    if (MATH_TEXT.has(name)) return rawGroup();
    const accent = MATH_ACCENTS[name];
    if (accent) return ` ${group()} ${accent} `;
    const limits = MATH_LIMITS[name];
    if (limits) {
      let spoken = ` ${limits[0]} `;
      const placement = /\\(?:no)?limits(?![A-Za-z])/y;
      const skip = () => {
        skipSpace();
        placement.lastIndex = at;
        if (placement.test(tex)) at = placement.lastIndex;
        skipSpace();
      };
      for (skip(); tex[at] === "_" || tex[at] === "^"; skip()) {
        const word = tex[at++] === "_" ? limits[1] : "to";
        spoken += ` ${word} ${group()} `;
      }
      return spoken;
    }
    if (MATH_SILENT.has(name)) return " ";
    return ` ${MATH_COMMANDS[name] ?? (MATH_LETTER_RE.test(name) ? name : "")} `;
  };
  const token = (): string => {
    if (at >= tex.length) return "";
    const char = tex[at++];
    if (char === "\\") {
      MATH_NAME_RE.lastIndex = at;
      const name = MATH_NAME_RE.exec(tex)?.[0] ?? tex[at] ?? "";
      at += name.length;
      return command(name);
    }
    if (char === "{") {
      at--;
      return group();
    }
    if (char === "}") return " ";
    if (char === "^") {
      const power = group().trim();
      if (power === "2") return " squared ";
      if (power === "3") return " cubed ";
      if (power === "circ") return " degrees ";
      if (/^(prime\s*)+$|^(plus|minus)$/.test(power)) return ` ${power} `;
      return ` to the power of ${power} `;
    }
    if (char === "_") return ` sub ${group()} `;
    const word = MATH_SYMBOLS[char];
    return word === undefined ? char : ` ${word} `;
  };
  let spoken = "";
  while (at < tex.length) spoken += token();
  return spoken
    .replace(/\s+/g, " ")
    .replace(/ ([,.;:!?)])/g, "$1")
    .replace(/\( /g, "(")
    .trim();
}
