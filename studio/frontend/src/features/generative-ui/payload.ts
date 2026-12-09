// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { MAX_OPENUI_CHARS } from "./types.ts";

const FENCE =
  /^\s*```(?:openui|openui-lang)?[ \t]*\r?\n([\s\S]*?)\r?\n```\s*$/i;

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
  const raw = [record.ui, record.code, record.openui].find(
    (value): value is string => typeof value === "string",
  );
  if (raw === undefined) {
    return { ui: "", error: "The interface payload has no ui string." };
  }
  const ui = stripOpenUiFence(raw);
  if (ui.length === 0) {
    return { ui: "", error: "The interface payload is empty." };
  }
  if (ui.length > MAX_OPENUI_CHARS) {
    return {
      ui: "",
      error: `The interface payload is too large (${ui.length} > ${MAX_OPENUI_CHARS} characters).`,
    };
  }
  if (ui.includes("\u0000")) {
    return {
      ui: "",
      error: "The interface payload contains an invalid character.",
    };
  }
  return { ui, error: null };
}
