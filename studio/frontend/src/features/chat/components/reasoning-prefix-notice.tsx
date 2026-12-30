// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { UndoIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

import { localizedEffortLabel } from "@/components/assistant-ui/composer-model-picker/picker-model";
import { Action } from "@/features/token-limit/limit-banner";
import "@/i18n/en/surfaces";
import { useT } from "@/i18n";
import { useReasoningPrefixNotice } from "../hooks/use-reasoning-prefix-notice";
import { formatTokenCount } from "../lib/context-usage-bar-state";

export function ReasoningPrefixNotice({
  onRestoreFocus,
}: { onRestoreFocus: () => void }) {
  const t = useT();
  const { changed, notice } = useReasoningPrefixNotice();
  if (!changed) return null;

  // Keep the live region mounted: the notice is announced without taking focus.
  return (
    <div role="status" aria-atomic="true">
      {notice && (
        <div className="mb-2 flex flex-wrap items-center gap-x-4 gap-y-1 rounded-lg bg-muted px-3 py-2 text-xs leading-relaxed text-muted-foreground">
          <span className="min-w-0 grow basis-60 text-pretty">
            {t("chatPage.reasoningPrefix.message", {
              tokens: formatTokenCount(notice.tokens),
            })}
          </span>
          <Action
            className="inline-flex items-center gap-1.5 no-underline"
            onClick={() => {
              notice.restore();
              onRestoreFocus();
            }}
          >
            <HugeiconsIcon
              icon={UndoIcon}
              aria-hidden="true"
              strokeWidth={2}
              className="size-3.5 shrink-0"
            />
            {notice.to === notice.from
              ? t("chatPage.reasoningPrefix.restorePreserve")
              : notice.from === "off"
                ? t("chatPage.reasoningPrefix.restoreOff")
                : notice.from === "on"
                  ? t("chatPage.reasoningPrefix.restoreOn")
                  : t("chatPage.reasoningPrefix.restore", {
                      effort: localizedEffortLabel(t, notice.from),
                    })}
          </Action>
        </div>
      )}
    </div>
  );
}
