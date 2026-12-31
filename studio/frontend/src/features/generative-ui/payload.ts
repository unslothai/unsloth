// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { MAX_OPENUI_CHARS } from "./types.ts";

const FENCE =
  /^\s*```(?:openui|openui-lang)?[ \t]*\r?\n([\s\S]*?)\r?\n```\s*$/i;
const COMMENTS_AND_LITERALS =
  /("(?:\\[\s\S]|[^"\\])*"?|'(?:\\[\s\S]|[^'\\])*'?)|(?:\/\/|#)[^\r\n]*/g;

/** Models sometimes wrap a tool argument in a fence even when asked not to. */
export function stripOpenUiFence(value: string): string {
  const trimmed = value.trim();
  const match = FENCE.exec(trimmed);
  return match?.[1]?.trim() ?? trimmed;
}

export interface OpenUiPayload {
  ui: string;
  error: string | null;
}

/**
 * Reads the program from a tool-call argument. `ui` is the documented key;
 * `code` and `openui` are accepted so a model's near miss still renders.
 */
export function readOpenUiPayload(args: unknown): OpenUiPayload {
  if (typeof args !== "object" || args === null || Array.isArray(args)) {
    return { ui: "", error: "The interface payload is not an object." };
  }
  const record = args as Record<string, unknown>;
  const candidates = [record.ui, record.code, record.openui];
  const raw = candidates.find(
    (value): value is string => typeof value === "string" && value.trim().length > 0,
  );
  if (raw === undefined) {
    return {
      ui: "",
      error: candidates.some((value) => typeof value === "string")
        ? "The interface payload is empty."
        : "The interface payload has no ui string.",
    };
  }
  if (raw.length > MAX_OPENUI_CHARS) {
    return {
      ui: "",
      error: `The interface payload is too large (${raw.length} > ${MAX_OPENUI_CHARS} characters).`,
    };
  }
  const ui = stripOpenUiFence(raw);
  if (ui.length === 0) {
    return { ui: "", error: "The interface payload is empty." };
  }
  if (ui.includes("\u0000")) {
    return {
      ui: "",
      error: "The interface payload contains an invalid character.",
    };
  }
  // Apply before the library parses live or saved tool arguments. Studio
  // accepts only plain programs with no data sources or unbounded iteration.
  const code = ui.replace(COMMENTS_AND_LITERALS, (_match, literal) => literal ? '""' : "");
  if (/\*\*|\^/.test(code)) {
    return { ui: "", error: "The interface uses an unsupported exponent operator. Regenerate it using @Pow." };
  }
  if (
    /^\]\]>openui:/m.test(ui) ||
    /(?:\b(?:Query|Mutation)|@(?:Each|Run))\s*\(/.test(code)
  ) {
    return { ui: "", error: "The interface uses an unsupported data source or iteration." };
  }
  let depth = 0;
  let syntaxTokens = 0;
  for (const token of code.matchAll(/""|[\w$]+|[()[\]{}=+*/%?:<>!,-]/g)) {
    if ("([{".includes(token[0])) depth += 1;
    if (")]}".includes(token[0])) depth = Math.max(0, depth - 1);
    syntaxTokens += 1;
    if (depth > 32 || syntaxTokens > 4_000) {
      return { ui: "", error: "The interface is too complex to display safely." };
    }
  }
  // References can duplicate a subtree without increasing bracket depth.
  // Estimate reachable expansion from source names before OpenUI builds it.
  const declarations = [...code.matchAll(/^\s*(\$?[a-zA-Z_]\w*)\s*=(?!=)/gm)];
  if (declarations.length > 128) {
    return { ui: "", error: "The interface declares too many values to display safely." };
  }
  const dependencies = new Map(
    declarations.map((match, index) => [
      match[1]!,
      code.slice(match.index + match[0].length, declarations[index + 1]?.index)
        .match(/\$?[a-zA-Z_]\w*(?![\w(])/g) ?? [],
    ]),
  );
  let references = 0;
  const active = new Set<string>();
  function withinBudget(name: string): boolean {
    const next = dependencies.get(name);
    if (!next) return true;
    if (++references > 2_000 || active.has(name)) return false;
    active.add(name);
    const valid = next.every(withinBudget);
    active.delete(name);
    return valid;
  }
  const entry = dependencies.has("root") ? "root" : declarations[0]?.[1];
  const stateDefaults = [...dependencies.keys()].filter((name) => name.startsWith("$"));
  if ((entry && !withinBudget(entry)) || !stateDefaults.every(withinBudget)) {
    return { ui: "", error: "The interface contains cyclic or excessively repeated values." };
  }
  return { ui, error: null };
}
