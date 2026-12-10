// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ReactElement } from "react";

import { usePlatformStore } from "@/config/env";
import { useIsAccountOwner } from "@/features/auth";
import { useSettingsDialogStore } from "@/features/settings";
import { selectedToolsRunInStudio } from "./runtime-provider";
import { useChatRuntimeStore } from "./stores/chat-runtime-store";

export function ToolCallsPausedNotice(): ReactElement | null {
  const paused = usePlatformStore((s) => s.toolCallsPaused);
  const toolsOn = useChatRuntimeStore(
    (s) => paused && selectedToolsRunInStudio(s),
  );
  const isOwner = useIsAccountOwner();
  if (!(paused && toolsOn)) {
    return null;
  }
  return (
    <p
      role="status"
      data-tool-calls-paused-notice=""
      className="mb-2 px-3 text-pretty text-muted-foreground text-xs leading-relaxed"
    >
      Tool calls are paused while Cloudflare HTTPS is on, so web search and code
      tools will not run.{" "}
      {isOwner && (
        <button
          type="button"
          className="cursor-pointer text-foreground underline underline-offset-2"
          onClick={() =>
            useSettingsDialogStore.getState().openDialog("remote-lan")
          }
        >
          Allow tool calls
        </button>
      )}
    </p>
  );
}
