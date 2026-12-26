// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Live replies: what a run asks for while they are on, and the mark on each reply written that way.

import { LIVE_PAGES_ENABLED } from "../../../components/assistant-ui/thread-feature-flags.ts";

/** What a reply may show: drawings, or pages with their own code as well. */
export type LiveMark = "drawings" | "pages";

/** For a model that is told it can't run code. The guide would contradict that. */
export const LIVE_BLOCKS_EXCEPTION: Readonly<Record<LiveMark, string>> = {
  drawings:
    "This does not apply to ```svg live blocks. Studio draws them itself, so use them when they help.",
  pages:
    "This does not apply to ```svg live and ```html live blocks. Studio shows them itself, so use them when they help.",
};

/** What the server says about a model whose chat has no system prompt. */
export type LiveRepliesState = "ready" | "needs_prompt" | "unsupported";

/** Why live replies don't work here while they are on. */
export function liveRepliesNote(
  state: LiveRepliesState | null,
  hasSystemPrompt: boolean,
): "needsPrompt" | "unsupported" | null {
  if (state === "unsupported") return "unsupported";
  return state === "needs_prompt" && !hasSystemPrompt ? "needsPrompt" : null;
}

export function liveMarkOf(metadata: unknown): LiveMark | null {
  const top = metadata as { liveReplies?: unknown; custom?: { liveReplies?: unknown } } | null | undefined;
  const mark = top?.liveReplies ?? top?.custom?.liveReplies;
  return mark === "drawings" || mark === "pages" ? mark : null;
}

/** The mark a new reply gets, or null when it is written without live replies. */
export function liveRepliesForRun(
  run: {
    on: boolean;
    /** A chat with one of the user's assistants is an ordinary chat. */
    characterRun: { assistant: boolean } | null;
    deepResearchArmed: boolean;
    hasAudio: boolean;
    /** On Continue: the mark of the reply that goes on, which decides alone. */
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

/** How a chat or count request says it. The server writes the guide from these. */
export function liveRequestFieldsFor(
  mark: LiveMark | null,
  networkAllowed: boolean,
): { live_replies?: true; live_pages?: "offline" | "network" } {
  if (!mark) return {};
  if (mark === "drawings") return { live_replies: true };
  return { live_replies: true, live_pages: networkAllowed ? "network" : "offline" };
}
