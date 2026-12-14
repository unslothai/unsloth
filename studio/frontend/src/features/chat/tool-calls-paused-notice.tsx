// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ReactElement, useEffect } from "react";

import { refreshToolCallsPaused, usePlatformStore } from "@/config/env";
import { useIsAccountOwner } from "@/features/auth";
import { useSettingsDialogStore } from "@/features/settings";
import { useT } from "@/i18n";
import { selectedToolsRunInStudio } from "./runtime-provider";
import { codeToolsOn, useChatRuntimeStore } from "./stores/chat-runtime-store";
import { useEnabledMcpServersStore } from "./stores/mcp-servers-dialog-store";

export function ToolCallsPausedNotice({
  checkpoints = [],
}: { checkpoints?: readonly string[] } = {}): ReactElement | null {
  const paused = usePlatformStore((s) => s.toolCallsPaused);
  const enabledMcpServers = useEnabledMcpServersStore((s) => s.count);
  const toolsOn = useChatRuntimeStore(
    (s) =>
      paused &&
      (checkpoints.length > 0
        ? checkpoints.some((checkpoint) =>
            selectedToolsRunInStudio({ ...s, enabledMcpServers, params: { ...s.params, checkpoint } }),
          )
        : selectedToolsRunInStudio({ ...s, enabledMcpServers })),
  );
  const anyToolOn = useChatRuntimeStore(
    (s) => s.toolsEnabled || codeToolsOn(s) || s.deepResearchEnabled || s.mcpEnabledForChat,
  );
  useEffect(() => {
    if (!anyToolOn) return;
    const refresh = () => {
      if (document.visibilityState === "visible") void refreshToolCallsPaused();
    };
    refresh();
    const timer = window.setInterval(refresh, 15_000);
    window.addEventListener("focus", refresh);
    document.addEventListener("visibilitychange", refresh);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener("focus", refresh);
      document.removeEventListener("visibilitychange", refresh);
    };
  }, [anyToolOn]);
  return toolsOn ? <RemoteToolsPausedNotice /> : null;
}

export function RemoteToolsPausedNotice(): ReactElement | null {
  const paused = usePlatformStore((s) => s.toolCallsPaused);
  const isOwner = useIsAccountOwner();
  const t = useT();
  if (!paused) return null;
  return (
    <p
      role="status"
      data-tool-calls-paused-notice=""
      className="mb-2 rounded-lg bg-amber-500/10 px-3 py-2 text-pretty text-xs leading-relaxed text-amber-900 dark:text-amber-200"
    >
      {t("settings.remoteLan.toolsPaused")}{" "}
      {isOwner && (
        <button
          type="button"
          className="cursor-pointer text-foreground underline underline-offset-2"
          onClick={() =>
            useSettingsDialogStore.getState().openDialog("remote-lan")
          }
        >
          {t("settings.remoteLan.allowToolCalls")}
        </button>
      )}
    </p>
  );
}
