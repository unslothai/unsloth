// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { registerSurface } from "@/features/browser";
import { FolderLibraryIcon, Telescope02Icon } from "@hugeicons/core-free-icons";
import { ChatFilesPanel, useChatHasFiles } from "./components/chat-files-menu";
import { ResearchActivityPanel } from "./components/research-activity-panel";
import { useChatRuntimeStore } from "./stores/chat-runtime-store";
import { useResearchRunStore } from "./stores/research-run-store";

const FILES = { surface: "files" } as const;

registerSurface("files", {
  icon: FolderLibraryIcon,
  title: "browser.surfaces.files",
  description: "browser.surfaces.filesDescription",
  empty: "browser.surfaces.filesEmpty",
  useTarget: () => (useChatHasFiles() ? FILES : null),
  component: ChatFilesPanel,
});

registerSurface("research", {
  icon: Telescope02Icon,
  title: "browser.surfaces.research",
  description: "browser.surfaces.researchDescription",
  empty: "browser.surfaces.researchEmpty",
  useTarget: () => {
    const threadId = useChatRuntimeStore((state) => state.activeThreadId);
    const runId = useResearchRunStore((state) =>
      threadId ? state.latestRunByThreadId[threadId] : undefined,
    );
    return runId ? { surface: "research", runId } : null;
  },
  component: ({ entry }) =>
    entry.surface === "research" ? (
      <ResearchActivityPanel
        key={entry.runId}
        runId={entry.runId}
        variant="tab"
      />
    ) : null,
});
