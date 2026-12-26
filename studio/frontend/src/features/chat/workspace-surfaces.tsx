// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type SurfaceTarget,
  panelViewsAvailable,
  registerSurface,
  useBrowserStore,
} from "@/features/browser";
import {
  type SurfaceHost,
  type SurfaceId,
  setSurfaceHost,
  usePanelRunSettings,
  usePanelRunning,
  useSurfaceHost,
} from "@/features/browser/surfaces";
import { useShortcut } from "@/features/settings";
import {
  ActivityIcon,
  CheckListIcon,
  FolderLibraryIcon,
  Layers01Icon,
  MessageCirclePlusIcon,
  PlusMinusSquare01Icon,
  Telescope02Icon,
} from "@hugeicons/core-free-icons";
import { Suspense, lazy, useEffect } from "react";
import {
  ActivityBridge,
  ActivityPanel,
  useHasToolActivity,
  useToolsRunning,
} from "./components/activity";
import { useActivityDocked } from "./components/activity-sidebar";
import {
  ChatFilesPanel,
  FilesProjectBridge,
  useFilesProjectId,
} from "./components/chat-files-menu";
import { SummaryBridge } from "./components/chat-summary";
import { CreatePullDialog } from "./components/create-pull-dialog";
import { EditsBridge } from "./components/edits";
import { EditsPanel } from "./components/edits-panel";
import { useChatProjects } from "./hooks/use-chat-projects";
import { useHasChatEdits } from "./stores/chat-edits-store";
import { ResearchActivityPanel } from "./components/research-activity-panel";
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

const chatHost: SurfaceHost = {
  useHasCalls: useHasToolActivity,
  useHasSteps: () => Boolean(useTaskList()),
  useHasEdits: () => {
    const edited = useHasChatEdits();
    const projectId = useFilesProjectId();
    const { projects } = useChatProjects();
    return (
      projects.some(({ id, workingFolderBranch }) => id === projectId && Boolean(workingFolderBranch)) || edited
    );
  },
  useResearchRunId: () => {
    const threadId = useChatRuntimeStore((state) => state.activeThreadId);
    return useResearchRunStore((state) =>
      threadId ? state.latestRunByThreadId[threadId] : undefined,
    );
  },
};
setSurfaceHost(chatHost);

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
  useTarget: (given) => (useSurfaceHost(given).useHasSteps() ? PLAN : null),
  component: TaskListPanel,
});

registerSurface("files", {
  icon: FolderLibraryIcon,
  title: "browser.surfaces.files",
  description: "browser.surfaces.filesDescription",
  empty: "browser.surfaces.filesEmpty",
  shortcut: "openSidePanelFiles",
  useTarget: () => FILES,
  component: ChatFilesPanel,
});

registerSurface("research", {
  icon: Telescope02Icon,
  title: "browser.surfaces.research",
  description: "browser.surfaces.researchDescription",
  empty: "browser.surfaces.researchEmpty",
  useTarget: (given) => {
    const runId = useSurfaceHost(given).useResearchRunId();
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
  useTarget: () => SIDE,
  component: SideChatPanel,
});

const EDITS = { surface: "edits" } as const;

registerSurface("edits", {
  icon: PlusMinusSquare01Icon,
  title: "browser.file.changes",
  description: "browser.surfaces.editsDescription",
  empty: "browser.surfaces.editsEmpty",
  shortcut: "openSidePanelChanges",
  useTarget: (given) => (useSurfaceHost(given).useHasEdits() ? EDITS : null),
  component: EditsPanel,
});

const ACTIVITY = { surface: "activity" } as const;

registerSurface("activity", {
  icon: Layers01Icon,
  title: "browser.surfaces.activity",
  description: "browser.surfaces.activityDescription",
  empty: "browser.surfaces.activityEmpty",
  shortcut: "openSidePanelActivity",
  useTarget: (given) => {
    const host = useSurfaceHost(given);
    const tools = host.useHasCalls();
    const plan = host.useHasSteps();
    const research = Boolean(host.useResearchRunId());
    return tools || plan || research ? ACTIVITY : null;
  },
  component: ActivityPanel,
});

const MONITOR = { surface: "monitor" } as const;
const MonitorPanel = lazy(() => import("@/features/monitor").then((module) => ({ default: module.MonitorPanel })));

registerSurface("monitor", {
  icon: ActivityIcon,
  title: "settings.resources.liveMonitor.title",
  description: "settings.resources.description",
  empty: "settings.resources.description",
  useTarget: () => MONITOR,
  component: ({ active }) => (
    <Suspense fallback={null}>
      <MonitorPanel active={active} />
    </Suspense>
  ),
});

const openView = (target: SurfaceTarget) => () =>
  useBrowserStore.getState().openSurface(target);
const viewShortcut = (available: boolean) => ({
  enabled: available,
  claims: panelViewsAvailable,
});

function WorkspaceShortcuts() {
  const host = chatHost;
  const research = Boolean(host.useResearchRunId());
  const plan = host.useHasSteps();
  const activity = host.useHasCalls() || plan || research;
  useShortcut("openSidePanelPlan", openView(ACTIVITY), viewShortcut(plan));
  useShortcut(
    "openSidePanelActivity",
    openView(ACTIVITY),
    viewShortcut(activity),
  );
  useShortcut("openSidePanelFiles", openView(FILES), viewShortcut(true));
  useShortcut(
    "openSidePanelChanges",
    openView(EDITS),
    viewShortcut(host.useHasEdits()),
  );
  useShortcut("openSidePanelSideChat", openView(SIDE), viewShortcut(true));
  useShortcut(
    "toggleSidePanel",
    () => useBrowserStore.getState().togglePanel(),
    viewShortcut(true),
  );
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
  const beside = useActivityDocked();
  useEffect(() => {
    const running: SurfaceId[] = [];
    if (tools || side || research) running.push("activity");
    if (side) running.push("side");
    if (research) running.push("research");
    usePanelRunning.setState({ running, beside });
  }, [tools, side, research, beside]);
  useEffect(() => () => usePanelRunning.setState({ running: [], beside: false }), []);
  return null;
}

export function WorkspaceBridges() {
  return (
    <>
      <TaskListBridge />
      <MainThreadBridge />
      <ActivityBridge />
      <EditsBridge />
      <WorkspaceShortcuts />
      <PanelRunningBridge />
      <FilesProjectBridge />
      <SummaryBridge />
      <CreatePullDialog />
    </>
  );
}
