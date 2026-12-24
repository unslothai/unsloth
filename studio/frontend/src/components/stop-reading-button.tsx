// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { stopActiveSpeech } from "@/features/chat/voice/active-speech";
import { useT } from "@/i18n";
import { VolumeMute02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

export default function StopReadingButton() {
  const t = useT();
  return (
    <button
      type="button"
      onClick={stopActiveSpeech}
      className="menu-soft-surface menu-soft-edgeless glass-card pointer-events-auto relative flex h-9 shrink-0 items-center gap-1.5 rounded-full pl-2.5 pr-3 font-heading text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
    >
      <HugeiconsIcon
        icon={VolumeMute02Icon}
        strokeWidth={1.75}
        className="size-[calc(15px*var(--ui-space-scale,1))] text-destructive"
      />
      <span className="text-ui-12p5 font-medium">
        {t("messageActions.stopReading")}
      </span>
    </button>
  );
}
