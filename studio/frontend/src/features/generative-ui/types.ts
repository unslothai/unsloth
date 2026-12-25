// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const GENERATIVE_UI_TOOL_NAME = "render_openui";

/** First sentence of the receipt `_render_openui_result` (studio/backend/core/inference/tools.py)
 * returns once a program passes every server check; the chart evidence check replaces it with an
 * error. The server writes a tool call's result, never the model. */
export const OPENUI_ACCEPTED_RESULT =
  "OpenUI program passed the server's initial checks and was sent to the browser.";

/** Only an accepted call renders interactively: errors, skipped, unexecuted (tool budget,
 * tool_choice "none") and missing results are all "not accepted", whatever their wording. */
export function isOpenUiAccepted(result: unknown): boolean {
  return typeof result === "string" && result.startsWith(OPENUI_ACCEPTED_RESULT);
}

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
        "Generative UI is enabled. Call render_openui whenever the user asks to compare " +
        "values, visualize data or a trend, explore data, calculate something they can " +
        "adjust, configure an option set, fill in a questionnaire, track progress, or see a " +
        "visual explanation. Treat those as visual requests even when the user does not " +
        "mention a chart, tool or interface. Never answer one with ASCII art, box drawing, a " +
        "fenced code block or a plain Markdown table when render_openui is available. If the " +
        "user asks for a chart, calculator, dashboard or form, call render_openui instead of " +
        "describing it in prose. Answer definitions, ordinary explanations, code and " +
        "conversation in Markdown without calling it, even when the topic involves numbers."
      );
    default:
      return "";
  }
}
