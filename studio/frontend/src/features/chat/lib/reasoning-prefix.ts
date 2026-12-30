// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ReasoningStyle } from "../stores/chat-runtime-store";

export const REASONING_REPROCESS_NOTICE_TOKENS = 8000;

export type ReasoningChoice = {
  option: string;
  preserve: boolean | null;
  fields: {
    enable_thinking: boolean | null;
    reasoning_effort: string | null;
    preserve_thinking: boolean | null;
  };
};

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

/** Preserve thinking to set, or undefined if it already matches; a null sent counts as on. */
export function preserveToRestore(
  sent: boolean | null,
  current: boolean,
): boolean | undefined {
  const wanted = sent ?? true;
  return wanted === current ? undefined : wanted;
}
