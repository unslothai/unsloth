// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useChatPreferencesStore } from "@/features/chat";
import { useLocale } from "@/i18n";
import { formatFullMessageDate } from "@/lib/format-message-date";
import { replyFinishedTimestamp } from "@/lib/message-timestamp";
import { displayDay, useTimeFormat, withTimeFormat } from "@/lib/time-format";
import { useAuiState } from "@assistant-ui/react";
import { type FC, useState } from "react";

/** Gated so assistant-ui selectors don't run per keystroke when reply times are off. */
export const AssistantMessageTime: FC = () => {
  const showReplyTimes = useChatPreferencesStore((state) => state.showReplyTimes);
  return showReplyTimes ? <ReplyTime /> : null;
};

const ReplyTime: FC = () => {
  const locale = useLocale();
  useTimeFormat();
  const finishedAt = useAuiState(({ message }) => replyFinishedTimestamp(message));
  const [mountedAt] = useState(() => Date.now());
  if (finishedAt === undefined) {
    return null;
  }
  const date = new Date(finishedAt);
  return (
    <time
      dateTime={date.toISOString()}
      title={formatFullMessageDate(finishedAt, locale, { seconds: true })}
      className="aui-assistant-message-time ml-[var(--icon-btn-inset)] mr-2 shrink-0 select-none text-ui-11p5 text-muted-foreground tabular-nums"
    >
      {date.toLocaleString(
        locale,
        withTimeFormat(
          {
            month: "short",
            day: "numeric",
            ...(displayDay(finishedAt).getFullYear() !==
              displayDay(mountedAt).getFullYear() && { year: "numeric" }),
            hour: "numeric",
            minute: "2-digit",
          },
          locale,
        ),
      )}
    </time>
  );
};
