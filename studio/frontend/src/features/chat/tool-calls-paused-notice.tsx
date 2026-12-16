// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ReactElement, useEffect } from "react";

import { refreshToolCallsPaused, usePlatformStore } from "@/config/env";
import { useIsAccountOwner } from "@/features/auth";
import { useSettingsDialogStore } from "@/features/settings";
import { selectedToolsRunInStudio } from "./runtime-provider";
import { codeToolsOn, useChatRuntimeStore } from "./stores/chat-runtime-store";
import { useCreateImageStore } from "./stores/create-image-store";

export function ToolCallsPausedNotice({
  checkpoints = [],
}: { checkpoints?: readonly string[] } = {}): ReactElement | null {
  const paused = usePlatformStore((s) => s.toolCallsPaused);
  const toolsOn = useChatRuntimeStore(
    (s) =>
      paused &&
      (checkpoints.length > 0
        ? checkpoints.some((checkpoint) =>
            selectedToolsRunInStudio({ ...s, params: { ...s.params, checkpoint } }),
          )
        : selectedToolsRunInStudio(s)),
  );
  // Create image runs as a tool call too, so a paused server answers it in text. A hosted
  // image model renders with its own image_generation instead.
  const createImageOn = useCreateImageStore((s) => s.enabled);
  const createImageBlocked = useChatRuntimeStore(
    (s) =>
      paused &&
      createImageOn &&
      !s.supportsBuiltinImageGeneration &&
      selectedToolsRunInStudio({ ...s, toolsEnabled: true }),
  );
  const anyToolOn = useChatRuntimeStore(
    (s) => s.toolsEnabled || codeToolsOn(s) || s.deepResearchEnabled || createImageOn,
  );
  const isOwner = useIsAccountOwner();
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
  if (!(paused && (toolsOn || createImageBlocked))) {
    return null;
  }
  return (
    <p
      role="status"
      data-tool-calls-paused-notice=""
      className="mb-2 px-3 text-pretty text-muted-foreground text-xs leading-relaxed"
    >
      Tool calls are paused while Global HTTPS is on, so web search
      {createImageBlocked ? ", code tools and Create image" : " and code tools"} will
      not run.{" "}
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
