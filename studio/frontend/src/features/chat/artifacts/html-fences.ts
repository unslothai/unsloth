// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { approvalOutcomeOf } from "../../../components/assistant-ui/tool-arg-text.ts";

export type CodeFence = {
  language: string | null;
  source: string;
};

export const CODE_FENCE_RE =
  /^```([^\r\n`]*)\r?\n(?:([\s\S]*?)\r?\n`{3,}|`{3,})$/;

export type ToolCallPartLike = {
  type?: string;
  toolName?: string;
  args?: unknown;
  result?: unknown;
  toolApprovalId?: string;
  provenance?: unknown;
};

// Check for a result, not its text: low-context runs shorten it.
export function isHeldRenderHtmlToolPart(part: unknown): boolean {
  const toolPart = part as ToolCallPartLike;
  if (approvalOutcomeOf(toolPart) !== null) return true;
  return !!toolPart.toolApprovalId && toolPart.result == null;
}

export function isRenderableRenderHtmlToolPart(part: unknown): boolean {
  const toolPart = part as ToolCallPartLike;
  if (toolPart.type !== "tool-call" || toolPart.toolName !== "render_html") {
    return false;
  }
  if (isHeldRenderHtmlToolPart(toolPart)) return false;
  if (
    typeof toolPart.result === "string" &&
    toolPart.result.startsWith("Error:")
  ) {
    return false;
  }
  if (
    typeof toolPart.result === "string" &&
    toolPart.result.startsWith("Rendered HTML canvas")
  ) {
    return true;
  }
  const args = toolPart.args as { code?: unknown } | undefined;
  return typeof args?.code === "string" && args.code.trim().length > 0;
}

export function getCodeFence(blockContent: string): CodeFence | null {
  const match = blockContent.trimEnd().match(CODE_FENCE_RE);
  if (!match) {
    return null;
  }
  // A bare fence line in the body means the match overran.
  if (/^ {0,3}`{3,}[\t ]*\r?$/m.test(match[2])) {
    return null;
  }

  return {
    language: match[1]?.trim() || null,
    source: match[2] ?? "",
  };
}

export function isSvgFence(codeFence: CodeFence): boolean {
  const lang = codeFence.language?.toLowerCase() ?? "";
  if (lang === "svg") return true;
  if (lang === "xml" || lang === "html") {
    const trimmed = codeFence.source.trimStart();
    if (trimmed.startsWith("<svg")) return true;
    if (trimmed.startsWith("<?xml") && trimmed.includes("<svg")) return true;
  }
  return false;
}

export function isHtmlFence(codeFence: CodeFence): boolean {
  const lang = codeFence.language?.toLowerCase() ?? "";
  return lang === "html" && !isSvgFence(codeFence);
}

export function isFullHtmlDocument(source: string): boolean {
  const trimmed = source.trimStart();
  return /^<!doctype\s+html\b/i.test(trimmed) || /^<html[\s>]/i.test(trimmed);
}

export interface HtmlFence {
  source: string;
  isFullDocument: boolean;
  isPlainFence: boolean;
  index: number;
}

const FENCE_OPEN_RE = /^( {0,3})(`{3,})([^`\r\n]*)$/;

// Line-based, so backticks in a <script> never split a block.
export function extractHtmlFences(text: string): HtmlFence[] {
  const lines = text.split(/\r?\n/);
  const fences: HtmlFence[] = [];
  let i = 0;
  let index = 0;

  while (i < lines.length) {
    const open = lines[i].match(FENCE_OPEN_RE);
    if (!open) {
      i++;
      continue;
    }
    const indent = open[1].length;
    const ticks = open[2].length;
    const lang = open[3].trim().split(/\s+/)[0]?.toLowerCase() ?? "";

    const closeRe = new RegExp(`^ {0,3}\`{${ticks},}\\s*$`);
    const indentRe = indent > 0 ? new RegExp(`^ {0,${indent}}`) : null;
    let j = i + 1;
    const body: string[] = [];
    let closed = false;
    while (j < lines.length) {
      if (closeRe.test(lines[j])) {
        closed = true;
        break;
      }
      body.push(indentRe ? lines[j].replace(indentRe, "") : lines[j]);
      j++;
    }

    if (!closed) {
      break;
    }

    if (lang === "html") {
      const source = body.join("\n");
      if (!isSvgFence({ language: "html", source })) {
        fences.push({
          source,
          isFullDocument: isFullHtmlDocument(source),
          isPlainFence: indent === 0 && ticks === 3,
          index: index++,
        });
      }
    }

    i = j + 1;
  }

  return fences;
}

export type ReactFenceLang = "jsx" | "tsx";

export interface ReactFence {
  source: string;
  lang: ReactFenceLang;
  index: number;
}

const IMPORTS_REACT_RE = /\bfrom\s*["'](?:react|react-dom)(?:\/[^"']*)?["']/;
const RENDERABLE_ENTRY_RE =
  /\bexport\s+default\b|\bas\s+default\s*[,}]|\b(?:function|const|let|var|class)\s+App\b/;

// Require a default export or App, else TS snippets get failing cards.
export function reactFenceLang(language: string | null, source: string): ReactFenceLang | null {
  const lang = language?.trim().split(/\s+/)[0]?.toLowerCase() ?? "";
  if (!RENDERABLE_ENTRY_RE.test(source)) return null;
  if (lang === "jsx" || lang === "tsx") return lang;
  if (!IMPORTS_REACT_RE.test(source)) return null;
  if (lang === "js" || lang === "javascript" || lang === "mjs") return "jsx";
  if (lang === "ts" || lang === "typescript") return "tsx";
  return null;
}

export function extractReactFences(text: string): ReactFence[] {
  const lines = text.split(/\r?\n/);
  const fences: ReactFence[] = [];
  let i = 0;
  let index = 0;

  while (i < lines.length) {
    const open = lines[i].match(FENCE_OPEN_RE);
    if (!open) {
      i++;
      continue;
    }
    const indent = open[1].length;
    const ticks = open[2].length;
    const closeRe = new RegExp(`^ {0,3}\`{${ticks},}\\s*$`);
    const indentRe = indent > 0 ? new RegExp(`^ {0,${indent}}`) : null;
    let j = i + 1;
    const body: string[] = [];
    let closed = false;
    while (j < lines.length) {
      if (closeRe.test(lines[j])) {
        closed = true;
        break;
      }
      body.push(indentRe ? lines[j].replace(indentRe, "") : lines[j]);
      j++;
    }

    if (!closed) {
      break;
    }

    const source = body.join("\n");
    const lang = reactFenceLang(open[3], source);
    if (lang) fences.push({ source, lang, index: index++ });

    i = j + 1;
  }

  return fences;
}

const COMPONENT_NAME_RES = [
  /\bexport\s+default\s+(?:async\s+)?function\s+([A-Za-z_$][\w$]*)/,
  /\bexport\s+default\s+class\s+([A-Za-z_$][\w$]*)/,
  // `\s*;?\s*` would backtrack quadratically on a long whitespace run.
  /\bexport\s+default\s+([A-Za-z_$][\w$]*)[ \t]*(?:;[ \t]*)?\r?$/m,
  /\bexport\s*\{[^{}]*?\b([A-Za-z_$][\w$]*)\s+as\s+default\b/,
];

export function reactComponentName(source: string): string | null {
  for (const re of COMPONENT_NAME_RES) {
    const name = re.exec(source)?.[1];
    if (name && name !== "function" && name !== "class") return name;
  }
  return /\b(?:function|const|let|var|class)\s+App\b/.test(source) ? "App" : null;
}
