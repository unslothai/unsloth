// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { toast } from "@/lib/toast";

export function replaceText(
  ...fields: readonly {
    before: string;
    text: string;
    put: (text: string) => void;
    onUndo?: () => void;
    lostVoice?: boolean;
  }[]
): void {
  for (const { text, put } of fields) put(text);
  const lost = fields.some(
    ({ before, text }) => before.trim() && before.trim() !== text.trim(),
  );
  if (!lost && !fields.some(({ lostVoice }) => lostVoice)) return;
  toast(lost ? "Your text was replaced" : "The voice was replaced", {
    action: {
      label: "Undo",
      onClick: () => {
        for (const { before, text, put, onUndo } of fields) {
          if (before !== text) put(before);
          onUndo?.();
        }
      },
    },
  });
}
