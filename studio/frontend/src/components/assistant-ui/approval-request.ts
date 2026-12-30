// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  COMPUTER_USE_TOOL,
  computerCallFullySaid,
  describeComputerCall,
} from "../../features/computer-use/summary.ts";
import { fitsInline, isLookalikeHost } from "../../lib/review-text.ts";

export type ApprovalRequest = {
  kind: "terminal" | "python" | "edit" | "search" | "open" | "computer" | "tool";
  /** Foreign text the title names. */
  subject: string;
  /** What will run, in full. */
  details: string;
  /** Arguments `details` leaves out. */
  rest: string;
  /** What `details` is written in; `rest` is always JSON. */
  language?: string;
  diff?: boolean;
  lookalike?: boolean;
};

type Args = Record<string, unknown>;

const isText = (value: unknown): value is string => typeof value === "string";
const isRecord = (value: unknown): value is Args =>
  typeof value === "object" && value !== null && !Array.isArray(value);

function json(value: unknown): string {
  try {
    return JSON.stringify(value, null, 2) ?? "";
  } catch {
    return String(value);
  }
}

function without(args: Args, ...shown: string[]): string {
  const left = Object.entries(args).filter(([key]) => !shown.includes(key));
  return left.length > 0 ? json(Object.fromEntries(left)) : "";
}

/** The server reads CRLF in an edit as a plain line end. */
const prefixed = (sign: string, text: string) =>
  text === "" ? [] : text.replace(/\r\n/g, "\n").split("\n").map((line) => `${sign} ${line}`);

/** Null when an edit holds anything a diff would not show. */
function editDiff(edits: unknown): string | null {
  if (!Array.isArray(edits) || edits.length === 0) return null;
  const blocks: string[] = [];
  for (const edit of edits) {
    if (!isRecord(edit) || !isText(edit.old_string) || !isText(edit.new_string)) return null;
    if (without(edit, "old_string", "new_string")) return null;
    if (edit.old_string === "" && edit.new_string === "") return null;
    blocks.push([...prefixed("-", edit.old_string), ...prefixed("+", edit.new_string)].join("\n"));
  }
  return blocks.join("\n\n");
}

/** The host the server will fetch: a bare host is read as https. */
function hostOf(url: string): string {
  const value = url.trim();
  const bare = value.startsWith("//") ? value.slice(2) : value;
  try {
    const parsed = new URL(/^[a-z][a-z0-9+.-]*:\/\//i.test(bare) ? bare : `https://${bare}`);
    return parsed.host;
  } catch {
    return "";
  }
}

/** As the server's `workspace_path_of` reads a target without a scheme: these are never sites. */
const FILE_NAME = /\.(html?|svg|png|jpe?g|gif|webp|pdf|txt|json|csv|jsx?|tsx?|css|xml|mjs|ya?ml|toml|log|jsonl|tsv)$/i;

function namesFile(target: string): boolean {
  const [first, ...rest] = target.trim().split(/[?#]/)[0].split(/[/\\]/);
  return FILE_NAME.test(first) || (rest.join("") !== "" && !/[.:]/.test(first));
}

/** Parsing rounds long numbers; the text the server runs does not. An unclosed string runs to the end, or each quote in it rescans the rest. */
function roundsNumbers(argsText: string): boolean {
  const numbers = argsText.replace(/"(?:[^"\\]|\\[\s\S])*(?:"|\\?$)/g, '""').match(/-?\d[\d.eE+-]*/g) ?? [];
  return numbers.some((number) => String(Number(number)) !== number);
}

/** Every argument has its own place or lands in `rest`. */
export function approvalRequest(
  toolName: string,
  toolLabel: string,
  args: unknown,
  argsText = "",
): ApprovalRequest {
  const request = describeRequest(toolName, toolLabel, args);
  if (!roundsNumbers(argsText)) return request;
  return request.kind === "tool" ? { ...request, details: argsText, rest: "", language: "json" } : { ...request, rest: argsText };
}

function describeRequest(toolName: string, toolLabel: string, args: unknown): ApprovalRequest {
  const generic: ApprovalRequest = {
    kind: "tool",
    subject: toolLabel,
    details: isRecord(args) ? without(args) : args == null ? "" : json(args),
    rest: "",
    language: "json",
  };
  if (!isRecord(args)) return generic;
  if (toolName === "terminal" && isText(args.command)) {
    return { kind: "terminal", subject: "", details: args.command, rest: without(args, "command"), language: "bash" };
  }
  if (toolName === "python" && isText(args.code)) {
    return { kind: "python", subject: "", details: args.code, rest: without(args, "code"), language: "python" };
  }
  if (toolName === "render_html" && isText(args.code)) {
    return { ...generic, details: args.code, rest: without(args, "code"), language: "html" };
  }
  if (toolName === "edit_file" && isText(args.path)) {
    const diff = editDiff(args.edits);
    return diff === null
      ? { ...generic, kind: "edit", subject: args.path }
      : { kind: "edit", subject: args.path, details: diff, rest: without(args, "edits", ...(fitsInline(args.path) ? ["path"] : [])), diff: true };
  }
  // Without a scheme, browser_navigate may open a workspace file instead of a site.
  if (toolName === "browser_navigate" && isText(args.url) && !/^\s*(https?:)?\/\//i.test(args.url)) {
    return { ...generic, lookalike: !namesFile(args.url) && isLookalikeHost(hostOf(args.url)) };
  }
  if (toolName === "web_search" || toolName === "browser_navigate") {
    if (isText(args.url) && args.url.trim()) {
      const host = hostOf(args.url);
      return {
        kind: "open",
        subject: host || args.url,
        details: args.url,
        rest: without(args, "url"),
        lookalike: isLookalikeHost(host),
      };
    }
    if (isText(args.query) && args.query.trim()) {
      return { kind: "search", subject: args.query, details: fitsInline(args.query) ? "" : args.query, rest: without(args, "query") };
    }
  }
  if (toolName === COMPUTER_USE_TOOL) {
    const text = json(args);
    const steps = describeComputerCall(text);
    if (steps.length > 0) {
      return {
        kind: "computer",
        subject: "",
        details: steps.join("\n"),
        rest: computerCallFullySaid(text) ? "" : text,
      };
    }
    return { ...generic, kind: "computer" };
  }
  return generic;
}
