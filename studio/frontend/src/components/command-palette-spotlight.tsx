// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  CommandGroup,
  CommandItem,
  CommandSeparator,
  CommandShortcut,
} from "@/components/ui/command";
// eslint-disable-next-line no-restricted-imports
import { ChatProjectScopeContext } from "@/features/chat/chat-project-scope";
import { useSkillsSwitch } from "@/features/chat/skills-composer-button";
// eslint-disable-next-line no-restricted-imports
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { useChatSplitStore } from "@/features/chat/stores/chat-split-store";
// eslint-disable-next-line no-restricted-imports
import { openAppsPage } from "@/features/connectors";
// eslint-disable-next-line no-restricted-imports
import {
  type LoadedModelEntry,
  type LoadedModelKind,
  formatResidentMib,
  loadedModelKindLabel,
  loadedModelLabel,
} from "@/features/loaded-models/loaded-models-sources";
// eslint-disable-next-line no-restricted-imports
import { ejectLoadedModel } from "@/features/loaded-models/loaded-models-api";
// eslint-disable-next-line no-restricted-imports
import { useLoadedModels } from "@/features/loaded-models/use-loaded-models";
// eslint-disable-next-line no-restricted-imports
import type { ScheduledTask } from "@/features/scheduled-tasks/api";
// eslint-disable-next-line no-restricted-imports
import { useScheduledTasksStore } from "@/features/scheduled-tasks/store";
import { useUnseenScheduledRuns } from "@/features/scheduled-tasks";
// eslint-disable-next-line no-restricted-imports
import {
  triggerShortcut,
  useShortcutAvailable,
  useShortcutLabel,
} from "@/features/settings/hooks/use-shortcut";
import { type TranslationKey, useT } from "@/i18n";
import {
  HandIcon,
  MessageCircleIcon,
  ShieldCheckIcon,
} from "@/lib/hugeicons-derived";
import { MicIcon } from "@/lib/mic-icon";
import { MenuTickIcon } from "@/lib/tick-icon";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { Volume02Icon } from "@/lib/volume-icons";
import {
  Clock01Icon,
  DatabaseIcon,
  FlimSlateIcon,
  ImageIcon,
  McpServerIcon,
  RemoveCircleIcon,
  Scroll01Icon,
  SparklesIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate, useRouterState } from "@tanstack/react-router";
import { PlayIcon } from "@/lib/play-icon";
import { type ComponentProps, useEffect, useMemo } from "react";
import {
  type DirectPermissionMode,
  PALETTE_PERMISSION_MODES,
  ejectableLoadedModels,
  isDirectPermissionMode,
  isScheduledTaskActive,
  loadedModelSubtitle,
  retryShortcutUntilHandled,
  runPaletteUnload,
  scheduledTaskKeywords,
  sortRunnableScheduledTasks,
  unloadAllLoadedModels,
  usePaletteUnloadStore,
} from "./command-palette-helpers";

const ROW_CLASS =
  "gap-3 rounded-xl px-3 py-2.5 text-ui-14 data-selected:bg-muted data-selected:text-foreground *:[svg]:text-muted-foreground data-selected:*:[svg]:text-muted-foreground";

function SpotlightItem({
  className,
  ...props
}: ComponentProps<typeof CommandItem>) {
  return <CommandItem className={cn(ROW_CLASS, className)} {...props} />;
}

function StatusPill({
  active,
  children,
}: {
  active?: boolean;
  children: React.ReactNode;
}) {
  return (
    <span
      // Hides CommandItem's trailing ml-auto tick, which would otherwise centre the pill.
      data-slot="command-shortcut"
      className={cn(
        "ml-auto inline-flex shrink-0 items-center gap-1 rounded-full px-2 py-0.5 text-ui-11 font-normal",
        active
          ? "bg-primary/12 text-primary"
          : "bg-muted/80 text-muted-foreground",
      )}
    >
      {children}
    </span>
  );
}

const KIND_ICONS: Record<
  Exclude<LoadedModelKind, "stt">,
  typeof MessageCircleIcon
> = {
  text: MessageCircleIcon,
  tts: Volume02Icon,
  image: ImageIcon,
  video: FlimSlateIcon,
  embedding: DatabaseIcon,
};

function LoadedModelIcon({ kind }: { kind: LoadedModelKind }) {
  if (kind === "stt") {
    return <MicIcon className="size-4 shrink-0" />;
  }
  return <HugeiconsIcon icon={KIND_ICONS[kind]} strokeWidth={1.75} />;
}

const PERMISSION_META: Record<
  DirectPermissionMode,
  {
    labelKey: TranslationKey;
    icon: typeof HandIcon;
    keywords: string[];
  }
> = {
  ask: {
    labelKey: "shell.commandPalette.permissionAsk",
    icon: HandIcon,
    keywords: ["permission", "permissions", "approval", "ask", "confirm", "sandbox"],
  },
  auto: {
    labelKey: "shell.commandPalette.permissionAuto",
    icon: ShieldCheckIcon,
    keywords: ["permission", "permissions", "approve", "auto", "risky", "sandbox"],
  },
  off: {
    labelKey: "shell.commandPalette.permissionOff",
    icon: SparklesIcon,
    keywords: ["permission", "permissions", "automatic", "auto", "run", "off"],
  },
};

export interface CommandPaletteSpotlightProps {
  isOpen: boolean;
  runAndClose: (action: () => void) => () => void;
  runAfterClose: (action: () => void) => () => void;
}

export function CommandPaletteSpotlight(props: CommandPaletteSpotlightProps) {
  const mainProject = useChatRuntimeStore((s) => s.activeProjectId);
  const project = useChatSplitStore((s) =>
    s.returnTo !== undefined && s.split ? s.split.projectId : mainProject,
  );
  return (
    <ChatProjectScopeContext.Provider value={project}>
      <SpotlightActions {...props} />
    </ChatProjectScopeContext.Provider>
  );
}

function SpotlightActions({
  isOpen,
  runAndClose,
  runAfterClose,
}: CommandPaletteSpotlightProps) {
  const t = useT();
  const navigate = useNavigate();
  const location = useRouterState({ select: (s) => s.location });
  const pathname = location.pathname;
  const inCompareMode =
    pathname === "/chat" &&
    Boolean((location.search as Record<string, unknown> | undefined)?.compare);

  const { entries, ejecting, eject, refresh: refreshLoadedModels } = useLoadedModels(
    isOpen,
  );
  const unloadRunning = usePaletteUnloadStore((s) => s.running);
  const ejectable = useMemo(() => ejectableLoadedModels(entries), [entries]);

  const tasks = useScheduledTasksStore((s) => s.tasks);
  useEffect(() => {
    if (!isOpen) return;
    void useScheduledTasksStore.getState().refresh();
  }, [isOpen]);
  const sortedTasks = useMemo(() => sortRunnableScheduledTasks(tasks), [tasks]);

  const mcpEnabledForChat = useChatRuntimeStore((s) => s.mcpEnabledForChat);
  const permissionMode = useChatRuntimeStore((s) => s.permissionMode);
  const setPermissionMode = useChatRuntimeStore((s) => s.setPermissionMode);
  const [skillsOn, setSkillsOn] = useSkillsSwitch();

  const modelPickerLabel = useShortcutLabel("openModelPicker");
  const mcpServersLabel = useShortcutLabel("openMcpServers");

  const subtitleLabels = useMemo(
    () => ({
      loading: t("floatingPanels.loadedModels.loading"),
      stillInMemory: t("floatingPanels.loadedModels.stillInMemory"),
      alsoServing: t("floatingPanels.loadedModels.alsoServing"),
    }),
    [t],
  );

  const handleUnloadModel = (entry: LoadedModelEntry) =>
    runAndClose(() => {
      void runPaletteUnload(() => eject(entry));
    });

  const handleUnloadAll = runAndClose(() => {
    void unloadAllLoadedModels(entries, ejectLoadedModel).then((result) => {
      refreshLoadedModels();
      if (result.attempted === 0) return;
      if (result.failed === 0) {
        toast.success(
          t("shell.commandPalette.unloadAllSuccess", {
            count: String(result.succeeded),
          }),
        );
      } else if (result.succeeded > 0) {
        toast.warning(
          t("shell.commandPalette.unloadAllPartial", {
            succeeded: String(result.succeeded),
            attempted: String(result.attempted),
          }),
        );
      } else {
        toast.error(t("shell.commandPalette.unloadAllFailed"));
      }
    });
  });

  const handleManageApps = runAndClose(() => openAppsPage());

  const handleSwitchModel = runAfterClose(() => {
    const dispatch = () => {
      retryShortcutUntilHandled(
        () => triggerShortcut("openModelPicker"),
        () =>
          window.location.pathname === "/chat" &&
          !new URLSearchParams(window.location.search).has("compare"),
      );
    };
    if (pathname === "/chat") {
      dispatch();
    } else {
      void navigate({ to: "/chat" }).then(() => {
        dispatch();
      });
    }
  });

  const handleToggleMcp = runAndClose(async () => {
    const state = useChatRuntimeStore.getState();
    const next = !state.mcpEnabledForChat;
    const { setMcpEnabledForChat } = await import("@/features/chat/mcp-chat-selection");
    const current = useChatRuntimeStore.getState();
    if (current.mcpChatEpoch !== state.mcpChatEpoch ||
        current.activeProjectId !== state.activeProjectId ||
        current.mcpChatServerIds !== state.mcpChatServerIds ||
        !(await setMcpEnabledForChat(next))) return;
    toast.success(
      t(
        next
          ? "shell.commandPalette.mcpEnabledToast"
          : "shell.commandPalette.mcpDisabledToast",
      ),
    );
  });

  const handleToggleSkills = runAndClose(() => {
    const next = !skillsOn;
    setSkillsOn(next);
    toast.success(
      t(
        next
          ? "shell.commandPalette.skillsEnabledToast"
          : "shell.commandPalette.skillsDisabledToast",
      ),
    );
  });

  const handlePermissionSelect = (mode: DirectPermissionMode) =>
    runAndClose(() => {
      if (!isDirectPermissionMode(mode)) return;
      setPermissionMode(mode);
      toast.success(
        t("shell.commandPalette.permissionSwitched", {
          mode: t(PERMISSION_META[mode].labelKey),
        }),
      );
    });

  const handleRunScheduledTask = (task: ScheduledTask) =>
    runAndClose(() => {
      useUnseenScheduledRuns.getState().clearTask(task.id);
      void useScheduledTasksStore
        .getState()
        .runNow(task.id)
        .then(
          () => {
            toast.success(
              t("shell.commandPalette.taskTriggered", { name: task.title }),
            );
          },
          (error: unknown) => {
            toast.error(t("scheduledTasks.errors.runFailed"), {
              description:
                error instanceof Error ? error.message : String(error),
            });
          },
        );
    });

  return (
    <>
      {entries.length > 0 && (
        <>
          <CommandSeparator />
          <CommandGroup
            heading={t("shell.commandPalette.loadedModels")}
            className="p-0"
          >
            {ejectable.length >= 2 && (
              <SpotlightItem
                keywords={[
                  "unload",
                  "eject",
                  "free",
                  "vram",
                  "memory",
                  "ram",
                  "clear",
                  "models",
                ]}
                disabled={unloadRunning}
                onSelect={handleUnloadAll}
              >
                <HugeiconsIcon icon={RemoveCircleIcon} strokeWidth={1.75} />
                <span>
                  {t("shell.commandPalette.unloadAllModels", {
                    count: String(ejectable.length),
                  })}
                </span>
              </SpotlightItem>
            )}
            {entries.map((entry) => {
              const label = loadedModelLabel(entry);
              const subtitle = loadedModelSubtitle(
                entry,
                loadedModelKindLabel(entry),
                formatResidentMib,
                subtitleLabels,
              );
              const isEjecting = ejecting.has(entry.id);
              const disabled =
                Boolean(entry.loading) || isEjecting || unloadRunning;
              return (
                <SpotlightItem
                  key={entry.id}
                  value={`${label} ${entry.id}`}
                  disabled={disabled}
                  keywords={[
                    "unload",
                    "eject",
                    "free",
                    "vram",
                    "memory",
                    "model",
                    t("shell.commandPalette.unloadModel"),
                    entry.kind,
                    entry.name,
                    label,
                  ]}
                  onSelect={handleUnloadModel(entry)}
                >
                  <LoadedModelIcon kind={entry.kind} />
                  <span className="min-w-0 flex-1 truncate">
                    <span className="truncate">{label}</span>
                    {subtitle && (
                      <span className="ml-2 text-ui-11 font-normal text-muted-foreground">
                        {subtitle}
                      </span>
                    )}
                  </span>
                  <StatusPill>
                    {isEjecting
                      ? t("shell.commandPalette.unloadingModel")
                      : t("shell.commandPalette.unloadModel")}
                  </StatusPill>
                </SpotlightItem>
              );
            })}
          </CommandGroup>
        </>
      )}

      <CommandSeparator />
      <CommandGroup
        heading={t("shell.commandPalette.quickControls")}
        className="p-0"
      >
        {!inCompareMode && (
          <SpotlightItem
            keywords={["model", "switch", "swap", "picker", "chat", "load"]}
            onSelect={handleSwitchModel}
          >
            <HugeiconsIcon icon={MessageCircleIcon} strokeWidth={1.75} />
            <span>{t("shell.commandPalette.switchChatModel")}</span>
            {modelPickerLabel && (
              <CommandShortcut className="inline-flex h-6 items-center rounded-full bg-muted px-2 text-ui-12 font-normal tracking-normal group-data-selected/command-item:bg-background">
                {modelPickerLabel}
              </CommandShortcut>
            )}
          </SpotlightItem>
        )}
        <SpotlightItem
          keywords={["mcp", "tools", "servers", "toggle", "enable", "disable"]}
          onSelect={handleToggleMcp}
        >
          <HugeiconsIcon icon={McpServerIcon} strokeWidth={1.75} />
          <span>{t("shell.commandPalette.toggleMcp")}</span>
          <StatusPill active={mcpEnabledForChat}>
            {mcpEnabledForChat
              ? t("shell.commandPalette.statusOn")
              : t("shell.commandPalette.statusOff")}
          </StatusPill>
        </SpotlightItem>
        <SpotlightItem
          keywords={["mcp", "servers", "configure", "tools", "connections", "skills", "apps", "connectors", "import"]}
          onSelect={handleManageApps}
        >
          <HugeiconsIcon icon={McpServerIcon} strokeWidth={1.75} />
          <span>{t("settings.connectors.manageApps")}</span>
          {mcpServersLabel && (
            <CommandShortcut className="inline-flex h-6 items-center rounded-full bg-muted px-2 text-ui-12 font-normal tracking-normal group-data-selected/command-item:bg-background">
              {mcpServersLabel}
            </CommandShortcut>
          )}
        </SpotlightItem>
        <SpotlightItem
          keywords={["skills", "agent", "toggle", "enable", "disable"]}
          onSelect={handleToggleSkills}
        >
          <HugeiconsIcon icon={Scroll01Icon} strokeWidth={1.75} />
          <span>{t("shell.commandPalette.toggleSkills")}</span>
          <StatusPill active={skillsOn}>
            {skillsOn
              ? t("shell.commandPalette.statusOn")
              : t("shell.commandPalette.statusOff")}
          </StatusPill>
        </SpotlightItem>
        {PALETTE_PERMISSION_MODES.map((mode) => {
          const meta = PERMISSION_META[mode];
          const active = permissionMode === mode;
          return (
            <SpotlightItem
              key={mode}
              keywords={meta.keywords}
              onSelect={handlePermissionSelect(mode)}
            >
              <HugeiconsIcon icon={meta.icon} strokeWidth={1.75} />
              <span className="text-muted-foreground">
                {t("shell.commandPalette.permissionModePrefix")}
              </span>
              <span>{t(meta.labelKey)}</span>
              {active && (
                <StatusPill active>
                  <HugeiconsIcon
                    icon={MenuTickIcon}
                    className="size-3"
                    strokeWidth={2}
                  />
                  {t("shell.commandPalette.statusActive")}
                </StatusPill>
              )}
            </SpotlightItem>
          );
        })}
      </CommandGroup>

      {sortedTasks.length > 0 && (
        <>
          <CommandSeparator />
          <CommandGroup
            heading={t("shell.commandPalette.scheduledTasks")}
            className="p-0"
          >
            {sortedTasks.map((task) => {
              const running = isScheduledTaskActive(task);
              return (
                <SpotlightItem
                  key={task.id}
                  value={`${task.title} ${task.id}`}
                  disabled={running}
                  keywords={scheduledTaskKeywords(task, [
                    t("shell.commandPalette.runTaskNow"),
                    ...(!task.enabled
                      ? [t("shell.commandPalette.taskPaused")]
                      : []),
                  ])}
                  onSelect={handleRunScheduledTask(task)}
                >
                  <HugeiconsIcon icon={Clock01Icon} strokeWidth={1.75} />
                  <span className="min-w-0 flex-1 truncate">{task.title}</span>
                  <StatusPill active={running}>
                    {running ? (
                      t("shell.commandPalette.taskRunning")
                    ) : (
                      <>
                        {!task.enabled && (
                          <span>{t("shell.commandPalette.taskPaused")} ·</span>
                        )}
                        <PlayIcon className="size-2.5 fill-current" />
                        <span>{t("shell.commandPalette.runTaskNow")}</span>
                      </>
                    )}
                  </StatusPill>
                </SpotlightItem>
              );
            })}
          </CommandGroup>
        </>
      )}
    </>
  );
}
