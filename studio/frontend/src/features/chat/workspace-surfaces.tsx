// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { registerSurface } from "@/features/browser";
import {
  Activity01Icon,
  BubbleChatIcon,
  CheckListIcon,
  FolderLibraryIcon,
  Telescope02Icon,
} from "@hugeicons/core-free-icons";
import {
  ActivityBridge,
  ActivityPanel,
  useHasToolActivity,
} from "./components/activity";
import { ChatFilesPanel, useChatHasFiles } from "./components/chat-files-menu";
import { ResearchActivityPanel } from "./components/research-activity-panel";
import {
  MainThreadBridge,
  SideChatPanel,
  useSideChatAvailable,
} from "./components/side-chat";
import {
  TaskListBridge,
  TaskListPanel,
  useTaskList,
} from "./components/task-list";
import { useChatRuntimeStore } from "./stores/chat-runtime-store";
import { useResearchRunStore } from "./stores/research-run-store";

const FILES = { surface: "files" } as const;
const PLAN = { surface: "plan" } as const;

registerSurface("plan", {
  icon: CheckListIcon,
  title: "browser.surfaces.plan",
  description: "browser.surfaces.planDescription",
  empty: "browser.surfaces.planEmpty",
  useTarget: () => (useTaskList() ? PLAN : null),
  component: TaskListPanel,
});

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

const SIDE = { surface: "side" } as const;

registerSurface("side", {
  icon: BubbleChatIcon,
  title: "browser.surfaces.side",
  description: "browser.surfaces.sideDescription",
  empty: "browser.surfaces.sideEmpty",
  useTarget: () => (useSideChatAvailable() ? SIDE : null),
  component: SideChatPanel,
});

const ACTIVITY = { surface: "activity" } as const;

registerSurface("activity", {
  icon: Activity01Icon,
  title: "browser.surfaces.activity",
  description: "browser.surfaces.activityDescription",
  empty: "browser.surfaces.activityEmpty",
  useTarget: () => {
    const tools = useHasToolActivity();
    const threadId = useChatRuntimeStore((state) => state.activeThreadId);
    const research = useResearchRunStore((state) =>
      Boolean(threadId && state.latestRunByThreadId[threadId]),
    );
    return tools || research ? ACTIVITY : null;
  },
  component: ActivityPanel,
});

/** Feeds the side panel's views from the chat's runtime; mounted beside the thread. */
export function WorkspaceBridges() {
  return (
    <>
      <TaskListBridge />
      <MainThreadBridge />
      <ActivityBridge />
    </>
  );
}
