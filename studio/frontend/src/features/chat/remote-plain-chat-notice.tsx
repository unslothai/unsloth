// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { HugeiconsIcon } from "@hugeicons/react";
import { ShieldCheckIcon } from "@/lib/hugeicons-derived";
import type { ReactElement } from "react";

import { Button } from "@/components/ui/button";

export const REMOTE_PLAIN_CHAT_TITLE = "Plain chat on this hub";
export const REMOTE_PLAIN_CHAT_DETAIL =
  "The hub runs the model chat. Tools, files, MCP, web search, and computer use stay on this computer and are disabled here until the executor ships.";
export const REMOTE_PLAIN_CHAT_LOCAL_ACTION = "Use this computer";

/**
 * Visible explanation for the interim plain-chat boundary. Rendered by both the
 * single-chat and compare composers whenever the active target is a remote hub.
 */
export function RemotePlainChatNotice({
  remotePlainChat,
  onUseLocal,
}: {
  remotePlainChat: boolean;
  onUseLocal?: () => void;
}): ReactElement | null {
  if (!remotePlainChat) return null;
  return (
    <div
      role="note"
      data-remote-plain-chat="true"
      className="mx-1 mb-2 flex flex-wrap items-center gap-x-3 gap-y-2 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-800 dark:text-amber-300"
    >
      <HugeiconsIcon
        icon={ShieldCheckIcon}
        strokeWidth={2}
        className="size-4 shrink-0"
      />
      <div className="min-w-0 flex-1">
        <p className="font-medium">{REMOTE_PLAIN_CHAT_TITLE}</p>
        <p className="text-amber-700/90 dark:text-amber-300/80">
          {REMOTE_PLAIN_CHAT_DETAIL}
        </p>
      </div>
      {onUseLocal ? (
        <Button
          type="button"
          variant="muted"
          size="sm"
          onClick={onUseLocal}
          className="shrink-0"
        >
          {REMOTE_PLAIN_CHAT_LOCAL_ACTION}
        </Button>
      ) : null}
    </div>
  );
}
