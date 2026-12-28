// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { toast } from "@/lib/toast";

/** Puts text where other text may be written; what was there comes back with Undo. */
export function replaceText(
  ...fields: readonly {
    before: string;
    text: string;
    put: (text: string) => void;
  }[]
): void {
  for (const { text, put } of fields) put(text);
  const lost = fields.filter(
    ({ before, text }) => before.trim() && before.trim() !== text.trim(),
  );
  if (lost.length === 0) return;
  toast("Your text was replaced", {
    action: {
      label: "Undo",
      onClick: () => {
        for (const { before, put } of fields) put(before);
      },
    },
  });
}
