// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { LIVE_PAGES_ENABLED } from "../../../components/assistant-ui/thread-feature-flags.ts";

export type LiveMark = "drawings" | "pages";

export const LIVE_BLOCKS_EXCEPTION: Readonly<Record<LiveMark, string>> = {
  drawings:
    "This does not apply to ```svg live blocks. Studio draws them itself, so use them when they help.",
  pages:
    "This does not apply to ```svg live and ```html live blocks. Studio shows them itself, so use them when they help.",
};

export type LiveRepliesState = "ready" | "needs_prompt" | "unsupported" | "needs_context";

export function liveRepliesNote(
  state: LiveRepliesState | null,
  hasSystemPrompt: boolean,
): "needsPrompt" | "unsupported" | "needsContext" | null {
  if (state === "needs_context") return "needsContext";
  if (hasSystemPrompt) return null;
  if (state === "unsupported") return "unsupported";
  return state === "needs_prompt" ? "needsPrompt" : null;
}

export function liveMarkOf(metadata: unknown): LiveMark | null {
  const top = metadata as { liveReplies?: unknown; custom?: { liveReplies?: unknown } } | null | undefined;
  const mark = top?.liveReplies ?? top?.custom?.liveReplies;
  return mark === "drawings" || mark === "pages" ? mark : null;
}

export function liveRepliesForRun(
  run: {
    on: boolean;
    characterRun: { assistant: boolean } | null;
    deepResearchArmed: boolean;
    hasAudio: boolean;
    continued?: { liveReplies?: LiveMark } | null;
  },
  pages: boolean = LIVE_PAGES_ENABLED,
): LiveMark | null {
  const mark = pages ? "pages" : "drawings";
  if (run.continued) {
    // Pages from a backup must not start by themselves because their reply went on.
    return run.continued.liveReplies === "pages" ? mark : (run.continued.liveReplies ?? null);
  }
  if (!run.on || run.deepResearchArmed || run.hasAudio) return null;
  if (run.characterRun && !run.characterRun.assistant) return null;
  return mark;
}

export function liveRequestFieldsFor(
  mark: LiveMark | null,
  networkAllowed: boolean,
): { live_replies?: true; live_pages?: "offline" | "network" } {
  if (!mark) return {};
  if (mark === "drawings") return { live_replies: true };
  return { live_replies: true, live_pages: networkAllowed ? "network" : "offline" };
}
