// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type KeyboardEvent, useRef } from "react";

import { fullPrompt } from "@/features/library/api";
import { useLibraryStore } from "@/features/library/store";

import { type WallMedia, pastPromptItems, wallPrompt } from "./wall-items";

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
    const box = event.currentTarget;
    const { value } = box;
    if (value !== "" && value !== recalled.current?.text) return false;
    const past = pastPromptItems(useLibraryStore.getState().items, kind);
    const from = value === "" ? -1 : (recalled.current?.at ?? -1);
    const at = from + (event.key === "ArrowUp" ? 1 : -1);
    if (at >= past.length || at < -1 || (at === -1 && from === -1))
      return false;
    event.preventDefault();
    const item = past[at];
    const text = item ? wallPrompt(item).trim() : "";
    recalled.current = item ? { at, text } : null;
    setPrompt(text);
    if (item?.media?.promptCut)
      void fullPrompt(item).then(
        (whole) => {
          if (recalled.current?.at !== at || box.value !== text) return;
          recalled.current = { at, text: whole };
          setPrompt(whole);
        },
        () => undefined,
      );
    return true;
  };
}
