// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type SurfaceTarget,
  browserPanelAvailable,
  registerSurface,
  useBrowserStore,
} from "@/features/browser";
import { usePanelRunSettings, usePanelRunning } from "@/features/browser/surfaces";
import { useShortcut } from "@/features/settings";
import {
  Activity01Icon,
  CheckListIcon,
  FolderLibraryIcon,
  MessageCirclePlusIcon,
  Telescope02Icon,
} from "@hugeicons/core-free-icons";
import { useEffect } from "react";
import {
  ActivityBridge,
  ActivityPanel,
  useHasToolActivity,
  useToolsRunning,
} from "./components/activity";
import {
  ChatFilesPanel,
  FilesProjectBridge,
  useChatHasFiles,
} from "./components/chat-files-menu";
import { ResearchActivityPanel } from "./components/research-activity-panel";
import { SummaryBridge } from "./components/chat-summary";
import {
  MainThreadBridge,
  SideChatPanel,
  useSideChatRunning,
} from "./components/side-chat";
import {
  TaskListBridge,
  TaskListPanel,
  useTaskList,
} from "./components/task-list";
import { useChatRuntimeStore } from "./stores/chat-runtime-store";
import {
  terminalResearchStatuses,
  useResearchRunStore,
} from "./stores/research-run-store";

const FILES = { surface: "files" } as const;
const PLAN = { surface: "plan" } as const;

usePanelRunSettings.setState({
  open: () => {
    useResearchRunStore.getState().closePanel();
    useChatRuntimeStore.getState().setSettingsPanelOpen(true);
  },
});

registerSurface("plan", {
  icon: CheckListIcon,
  title: "browser.surfaces.plan",
  description: "browser.surfaces.planDescription",
  empty: "browser.surfaces.planEmpty",
  shortcut: "openSidePanelPlan",
  useTarget: () => (useTaskList() ? PLAN : null),
  component: TaskListPanel,
});

registerSurface("files", {
  icon: FolderLibraryIcon,
  title: "browser.surfaces.files",
  description: "browser.surfaces.filesDescription",
  empty: "browser.surfaces.filesEmpty",
  shortcut: "openSidePanelFiles",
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
  icon: MessageCirclePlusIcon,
  title: "browser.surfaces.side",
  description: "browser.surfaces.sideDescription",
  empty: "browser.surfaces.sideDescription",
  shortcut: "openSidePanelSideChat",
  // The side chat brings its own composer, which picks and loads models like the main one.
  useTarget: () => SIDE,
  component: SideChatPanel,
});

const ACTIVITY = { surface: "activity" } as const;

registerSurface("activity", {
  icon: Activity01Icon,
  title: "browser.surfaces.activity",
  description: "browser.surfaces.activityDescription",
  empty: "browser.surfaces.activityEmpty",
  shortcut: "openSidePanelActivity",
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

const openView = (target: SurfaceTarget) => () =>
  useBrowserStore.getState().openSurface(target);
// Unclaimed off Chat, where the panel is not on screen, so the chord reaches the page.
const viewShortcut = (available: boolean) => ({
  enabled: available,
  claims: browserPanelAvailable,
});

function WorkspaceShortcuts() {
  const threadId = useChatRuntimeStore((state) => state.activeThreadId);
  const research = useResearchRunStore((state) =>
    Boolean(threadId && state.latestRunByThreadId[threadId]),
  );
  const activity = useHasToolActivity() || research;
  useShortcut(
    "openSidePanelPlan",
    openView(PLAN),
    viewShortcut(Boolean(useTaskList())),
  );
  useShortcut(
    "openSidePanelActivity",
    openView(ACTIVITY),
    viewShortcut(activity),
  );
  useShortcut(
    "openSidePanelFiles",
    openView(FILES),
    viewShortcut(useChatHasFiles()),
  );
  useShortcut("openSidePanelSideChat", openView(SIDE), viewShortcut(true));
  return null;
}

function PanelRunningBridge() {
  const chat = useBrowserStore((state) => state.chat);
  const tools = useToolsRunning();
  const side = useSideChatRunning(chat);
  const threadId = useChatRuntimeStore((state) => state.activeThreadId);
  const research = useResearchRunStore((state) => {
    const runId = threadId ? state.latestRunByThreadId[threadId] : undefined;
    const status = runId ? state.sessions[runId]?.run.status : undefined;
    return status !== undefined && !terminalResearchStatuses.has(status);
  });
  const running = tools || side || research;
  useEffect(() => {
    usePanelRunning.setState({ running });
  }, [running]);
  useEffect(() => () => usePanelRunning.setState({ running: false }), []);
  return null;
}

/** Feeds the side panel's views from the chat's runtime; mounted beside the thread. */
export function WorkspaceBridges() {
  return (
    <>
      <TaskListBridge />
      <MainThreadBridge />
      <ActivityBridge />
      <WorkspaceShortcuts />
      <PanelRunningBridge />
      <FilesProjectBridge />
      <SummaryBridge />
    </>
  );
}
