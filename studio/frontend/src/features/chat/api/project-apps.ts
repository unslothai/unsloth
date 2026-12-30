// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { CHAT_PROJECTS_UPDATED_EVENT, getChatProject } from "./chat-api";

const WAIT_MS = 3000;
let latest = 0;
let reading: Promise<void> = Promise.resolve();

function read(): void {
  const mine = ++latest;
  const { activeProjectId, activeThreadId, mcpChatEpoch, setProjectMcpServers } = useChatRuntimeStore.getState();
  if (!activeProjectId) {
    reading = Promise.resolve();
    return;
  }
  reading = getChatProject(activeProjectId).then(
    (project) => {
      if (mine !== latest) return;
      setProjectMcpServers(activeProjectId, project?.mcpServerIds ?? null, activeThreadId === null ? mcpChatEpoch : null);
    },
    () => undefined,
  );
}

/** A send waits for this, or a quick first message goes out without the project's apps. */
export function settleProjectApps(): Promise<void> {
  return Promise.race([reading, new Promise<void>((resolve) => setTimeout(resolve, WAIT_MS))]);
}

/** The chat page runs this while it is mounted; returns the cleanup. */
export function watchProjectApps(): () => void {
  const stop = useChatRuntimeStore.subscribe((state, previous) => {
    if (
      state.activeProjectId !== previous.activeProjectId ||
      (state.activeProjectId && state.activeThreadId === null && state.mcpChatEpoch !== previous.mcpChatEpoch)
    ) {
      read();
    }
  });
  window.addEventListener(CHAT_PROJECTS_UPDATED_EVENT, read);
  read();
  return () => {
    stop();
    window.removeEventListener(CHAT_PROJECTS_UPDATED_EVENT, read);
  };
}
