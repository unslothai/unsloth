// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ReasoningStyle } from "../stores/chat-runtime-store";

export const REASONING_REPROCESS_NOTICE_TOKENS = 8000;

export type ReasoningChoice = {
  /** "off", "on" for a plain switch, or the effort level. */
  option: string;
  preserve: boolean | null;
  /** The request fields that produced it. */
  fields: {
    enable_thinking: boolean | null;
    reasoning_effort: string | null;
    preserve_thinking: boolean | null;
  };
};

/** Read back a contextUsageReasoningKey: [enabled, effort, preserveThinking]. */
export function reasoningChoice(
  key: unknown,
  style: ReasoningStyle,
  defaultEffort: string | null,
): ReasoningChoice | null {
  if (typeof key !== "string") return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(key);
  } catch {
    return null;
  }
  if (!Array.isArray(parsed) || parsed.length !== 3) return null;
  const [enabled, effort, preserve] = parsed;
  // An effort-only request can omit the level and run the launch default.
  const option =
    enabled === false
      ? "off"
      : style === "enable_thinking"
        ? enabled && "on"
        : (effort ?? defaultEffort);
  if (typeof option !== "string") return null;
  return {
    option,
    preserve,
    fields: {
      enable_thinking: enabled,
      reasoning_effort: effort,
      preserve_thinking: preserve,
    },
  };
}

/** The Preserve thinking switch to set, if any. A request sends null when an untouched "on" is left to the server. */
export function preserveToRestore(
  sent: boolean | null,
  current: boolean,
): boolean | undefined {
  const wanted = sent ?? true;
  return wanted === current ? undefined : wanted;
}
