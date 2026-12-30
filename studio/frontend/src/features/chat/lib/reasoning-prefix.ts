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

/** `ran` is the server's choice for a reply sent without the switch. Null leaves the switch unset. */
export function preserveToRestore(
  from: ReasoningChoice,
  to: ReasoningChoice,
  ran: boolean | null,
): boolean | null {
  if (from.preserve !== null) return from.preserve;
  if (ran !== false) return true;
  // With thinking off the switch always reads false, so it may never have been touched.
  return to.preserve === null || to.option === "off" || to.option === "none" ? null : false;
}
