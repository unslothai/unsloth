// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ArrowTurnBackwardIcon, Clock01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

import { localizedEffortLabel } from "@/components/assistant-ui/composer-model-picker/picker-model";
import { Button } from "@/components/ui/button";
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
        <div className="mb-2 flex items-center gap-2 rounded-lg border border-[#f0d9b2] bg-[#fffaf0] py-1 pr-1.5 pl-3 text-ui-14 text-[#56370e] dark:border-amber-400/25 dark:bg-[#30281d] dark:text-amber-100">
          <HugeiconsIcon
            icon={Clock01Icon}
            aria-hidden="true"
            strokeWidth={2}
            className="size-4 shrink-0 text-[#a66111] dark:text-amber-400"
          />
          <p className="min-w-0 flex-1 break-words">
            {t("chatPage.reasoningPrefix.message", {
              tokens: formatTokenCount(notice.tokens),
            })}
          </p>
          <Button
            type="button"
            size="sm"
            variant="ghost"
            className="h-auto min-h-7 max-w-1/2 shrink-0 gap-1.5 py-0.5 text-ui-14 whitespace-normal hover:bg-amber-100 hover:text-inherit focus-visible:ring-2 focus-visible:ring-amber-600 dark:hover:bg-amber-400/15"
            onClick={() => {
              notice.restore();
              onRestoreFocus();
            }}
          >
            <HugeiconsIcon
              icon={ArrowTurnBackwardIcon}
              aria-hidden="true"
              strokeWidth={2}
              className="size-3.5 rtl:scale-x-[-1]"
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
          </Button>
        </div>
      )}
    </div>
  );
}
