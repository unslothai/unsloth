// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { translate } from "@/i18n";
import { toast } from "@/lib/toast";
import type { Undo } from "./translate-store";

export function offerUndo(undo: Undo | null): void {
  if (!undo) return;
  toast(translate("translate.textReplaced"), {
    duration: 8000,
    action: {
      label: translate("shell.sections.undo"),
      onClick: () => offerUndo(undo()),
    },
  });
}
