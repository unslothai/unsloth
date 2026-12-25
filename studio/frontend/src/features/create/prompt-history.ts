// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type KeyboardEvent, useRef } from "react";

import { useLibraryStore } from "@/features/library/store";

import { type WallMedia, pastPrompts } from "./wall-items";

/** Up in an empty prompt brings back the last one, and again the one before, as a shell does. */
export function usePromptHistory(
  kind: WallMedia,
  setPrompt: (prompt: string) => void,
): (event: KeyboardEvent<HTMLTextAreaElement>) => boolean {
  const recalled = useRef<{ at: number; text: string } | null>(null);
  return (event) => {
    if (
      (event.key !== "ArrowUp" && event.key !== "ArrowDown") ||
      event.shiftKey ||
      event.altKey ||
      event.metaKey ||
      event.ctrlKey ||
      event.nativeEvent.isComposing
    )
      return false;
    const { value } = event.currentTarget;
    // Edited since: the arrows move through the text again.
    if (value !== "" && value !== recalled.current?.text) return false;
    const past = pastPrompts(useLibraryStore.getState().items, kind);
    const from = value === "" ? -1 : (recalled.current?.at ?? -1);
    const at = from + (event.key === "ArrowUp" ? 1 : -1);
    if (at >= past.length || at < -1 || (at === -1 && from === -1))
      return false;
    event.preventDefault();
    const text = at === -1 ? "" : past[at];
    recalled.current = at === -1 ? null : { at, text };
    setPrompt(text);
    return true;
  };
}
