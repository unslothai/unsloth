// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type RecalledMessage, recallMessage } from "@/features/chat/utils/message-recall";
import { wasAttachmentAddCancelled } from "@/features/chat/draft-attachment-adapter";
import { translate } from "@/i18n";
import { toast } from "@/lib/toast";
import { useAui } from "@assistant-ui/react";
import { flushResourcesSync } from "@assistant-ui/tap";
import { type KeyboardEvent, useCallback, useRef } from "react";

export function useMessageRecall(enabled: boolean): (event: KeyboardEvent<HTMLTextAreaElement>) => void {
  const aui = useAui();
  const shown = useRef<{ thread: string; message: RecalledMessage } | null>(null);
  const attaching = useRef(false);
  return useCallback(
    async (event) => {
      if (!enabled || (event.key !== "ArrowUp" && event.key !== "ArrowDown")) return;
      if (event.shiftKey || event.altKey || event.ctrlKey || event.metaKey) return;
      const input = event.currentTarget;
      const { value, selectionStart, selectionEnd } = input;
      if (selectionStart !== selectionEnd || (selectionEnd !== value.length && selectionEnd !== 0)) return;
      const composer = aui.composer();
      const { attachments, quote } = composer.getState();
      if (attaching.current || quote) return;
      const thread = aui.threadListItem().getState().id;
      const next = recallMessage(
        event.key, value, shown.current?.thread === thread ? shown.current.message : null,
        aui.thread().getState().messages, attachments.map(({ file }) => file),
      );
      if (!next) return;
      event.preventDefault();
      shown.current = next.at < 0 ? null : { thread, message: next };
      flushResourcesSync(() => {
        // recallMessage matched every existing file by identity before allowing the move.
        if (attachments.length) void composer.clearAttachments();
        composer.setText(next.text);
      });
      input.setSelectionRange(next.text.length, next.text.length);
      if (next.files.length) {
        attaching.current = true;
        try {
          // Restore in order even when reading an annotation takes longer than a paste.
          for (const file of next.files) {
            await composer.addAttachment(file);
            if (wasAttachmentAddCancelled(file) || aui.threadListItem().getState().id !== thread) break;
          }
        } catch {
          toast.error(translate("chatComposer.toast.pastedTextAttachFailed"));
        } finally {
          attaching.current = false;
        }
      }
    },
    [aui, enabled],
  );
}
