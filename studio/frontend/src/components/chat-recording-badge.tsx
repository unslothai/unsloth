// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import {
  recordingChats,
  subscribeRecordingChats,
} from "@/features/chat/utils/composer-dictation";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { useSyncExternalStore } from "react";

const BAR_HEIGHTS = [
  { id: "a", px: 4 },
  { id: "b", px: 7 },
  { id: "c", px: 10 },
  { id: "d", px: 6 },
  { id: "e", px: 8 },
  { id: "f", px: 4 },
];

export function ChatRecordingBadge({
  chatId,
  className,
}: {
  chatId: string;
  className?: string;
}) {
  const t = useT();
  const mark = useSyncExternalStore(
    subscribeRecordingChats,
    recordingChats,
  ).get(chatId);
  if (!mark) return null;
  const label = t(
    mark === "recording"
      ? "shell.navigation.chatRecording"
      : "settings.voice.dictation.pausedAway",
  );
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <span
          role="img"
          aria-label={label}
          data-testid="chat-recording"
          data-state-recording={mark}
          className={cn(
            "ml-auto flex h-[calc(18px*var(--ui-space-scale,1))] shrink-0 items-center gap-[2px] rounded-[6px] px-[calc(5px*var(--ui-space-scale,1))]",
            mark === "recording"
              ? "bg-primary/15 text-primary"
              : "bg-muted text-muted-foreground",
            className,
          )}
        >
          {BAR_HEIGHTS.map(({ id, px }) => (
            <span
              key={id}
              style={{ height: `calc(${px}px * var(--ui-space-scale, 1))` }}
              className="w-[2px] rounded-full bg-current"
            />
          ))}
        </span>
      </TooltipTrigger>
      <TooltipContent side="bottom" sideOffset={6} className="tooltip-compact">
        {label}
      </TooltipContent>
    </Tooltip>
  );
}
