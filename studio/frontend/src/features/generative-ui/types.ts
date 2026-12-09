// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const GENERATIVE_UI_TOOL_NAME = "render_openui";

/** Payloads above this are rejected before parsing: a model loop must not freeze the chat. */
export const MAX_OPENUI_CHARS = 120_000;

export type GenerativeUiMode = "off" | "on_demand" | "auto";

export const DEFAULT_GENERATIVE_UI_MODE: GenerativeUiMode = "off";

export function normaliseGenerativeUiMode(value: unknown): GenerativeUiMode {
  return value === "on_demand" || value === "auto" ? value : "off";
}

export function generativeUiEnabled(mode: GenerativeUiMode): boolean {
  return mode !== "off";
}

/** Pure so the wording can be tested without hydrating the settings store. */
export function generativeUiModeInstructionFor(mode: GenerativeUiMode): string {
  switch (mode) {
    case "on_demand":
      return (
        "Generative UI is enabled. Call render_openui only when the user explicitly asks " +
        "for a chart, table, calculator, dashboard, form, or other interactive interface. " +
        "Answer ordinary explanations in Markdown without calling it."
      );
    case "auto":
      return (
        "Generative UI is enabled. Call render_openui when an interactive chart, table, " +
        "calculator, dashboard, or form would communicate the answer better than Markdown. " +
        "Answer ordinary explanations in Markdown without calling it."
      );
    default:
      return "";
  }
}
