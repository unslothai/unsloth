// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type RecalledMessage, recallMessage, sentMessageTexts } from "@/features/chat/utils/message-recall";
import { noteSentMessage } from "@/features/chat/utils/typed-sites";
import { useAui } from "@assistant-ui/react";
import { flushResourcesSync } from "@assistant-ui/tap";
import { type KeyboardEvent, useCallback, useRef } from "react";

export function useMessageRecall(enabled: boolean): (event: KeyboardEvent<HTMLTextAreaElement>) => void {
  const aui = useAui();
  const shown = useRef<RecalledMessage | null>(null);
  return useCallback(
    (event) => {
      if (!enabled || (event.key !== "ArrowUp" && event.key !== "ArrowDown")) return;
      if (event.shiftKey || event.altKey || event.ctrlKey || event.metaKey) return;
      const input = event.currentTarget;
      const { value, selectionStart, selectionEnd } = input;
      if (selectionStart !== selectionEnd || (selectionEnd !== value.length && selectionEnd !== 0)) return;
      const { messages } = aui.thread().getState();
      const next = recallMessage(event.key, value, shown.current, sentMessageTexts(messages));
      if (!next) return;
      messages.forEach(noteSentMessage);
      event.preventDefault();
      shown.current = next.text ? next : null;
      flushResourcesSync(() => aui.composer().setText(next.text));
      input.setSelectionRange(next.text.length, next.text.length);
    },
    [aui, enabled],
  );
}
