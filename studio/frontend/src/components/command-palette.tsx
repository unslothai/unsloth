// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { LazyImportBoundary } from "@/components/lazy-import-boundary";
import { useAnimatedThemeToggle } from "@/components/ui/animated-theme-toggler";
import {
  Command,
  CommandDialog,
  CommandEmpty,
  CommandGroup,
  CommandItem,
  CommandList,
  CommandSeparator,
  CommandShortcut,
} from "@/components/ui/command";
import { useIsAccountOwner } from "@/features/auth";
import { useChatSearchStore } from "@/features/chat/stores/chat-search-store";
import { requestFind } from "@/features/find-in-page";
import { DIALOG_SETTINGS_SEARCH_INDEX } from "@/features/settings/dialog-search-index";
import {
  SETTINGS_TABS,
  type SettingsTab,
  useSettingsDialogStore,
} from "@/features/settings/stores/settings-dialog-store";
import type { ShortcutId } from "@/features/settings/lib/keyboard-shortcuts";
import { settingsTabVisible } from "@/features/settings/settings-tab-visibility";
import {
  triggerShortcut,
  useShortcut,
  useShortcutAvailable,
  useShortcutLabel,
} from "@/features/settings/hooks/use-shortcut";
import { useT, type TranslationKey } from "@/i18n";
import { paletteFilter } from "@/lib/palette-filter";
import { cn } from "@/lib/utils";
import { useCommandPaletteStore } from "@/stores/command-palette";
import {
  ActivityIcon,
  Cancel01Icon,
  ChefHatIcon,
  DashboardCircleIcon,
  FlimSlateIcon,
  ImageIcon,
  LibrariesIcon,
  Message01Icon,
  Moon02Icon,
  PencilEdit02Icon,
  Search01Icon,
  Sun03Icon,
  TestTube01Icon,
  ApiIcon,
  Clock01Icon,
  MaskTheater02Icon,
  Download01Icon,
  AiTranslateIcon,
} from "@hugeicons/core-free-icons";
import { AiSpeechIcon, Settings01Icon, AssistantIcon, UsageIcon } from "@/lib/hugeicons-derived";
import { openUsage } from "@/features/usage/usage-dialog-store";
import { HugeiconsIcon } from "@hugeicons/react";
import { ProjectIcon } from "@/lib/project-icon";
import { useNavigate, useRouterState } from "@tanstack/react-router";
import { Command as CommandPrimitive } from "cmdk";
import { type ComponentProps, Suspense, lazy, memo, useEffect, useState } from "react";
import { scheduleAfterModalClose } from "./command-palette-helpers";

const CommandPaletteSpotlight = lazy(() =>
  import("./command-palette-spotlight").then((m) => ({
    default: m.CommandPaletteSpotlight,
  })),
);

// Surface, header and rows follow chat search (chat-search-dialog.tsx).
const ROW_CLASS =
  "gap-3 rounded-xl px-3 py-2.5 text-ui-14 data-selected:bg-muted data-selected:text-foreground *:[svg]:text-muted-foreground data-selected:*:[svg]:text-muted-foreground";

function PaletteItem({
  className,
  ...props
}: ComponentProps<typeof CommandItem>) {
  return <CommandItem className={cn(ROW_CLASS, className)} {...props} />;
}

function PaletteShortcut({
  className,
  ...props
}: ComponentProps<typeof CommandShortcut>) {
  return (
    <CommandShortcut
      className={cn(
        "inline-flex h-6 items-center rounded-full bg-muted px-2 text-ui-12 font-normal tracking-normal group-data-selected/command-item:bg-background",
        className,
      )}
      {...props}
    />
  );
}

const TestTubeOutlineIcon = TestTube01Icon.slice(0, 3) as typeof TestTube01Icon;

// Through the root's workspace shortcuts: gated (Train, Video) and landing (Chat keeps its thread) as the chords do.
const WORKSPACES: {
  id: ShortcutId;
  icon: typeof Message01Icon;
  labelKey: TranslationKey;
  aliases?: string[];
}[] = [
  {
    id: "switchToChat",
    icon: Message01Icon,
    labelKey: "shell.commandPalette.chat",
  },
  {
    id: "switchToProjects",
    icon: ProjectIcon,
    labelKey: "shell.navigation.projects",
  },
  {
    id: "switchToHub",
    icon: DashboardCircleIcon,
    labelKey: "shell.navigation.hub",
    aliases: ["models"],
  },
  {
    id: "switchToTrain",
    icon: TestTubeOutlineIcon,
    labelKey: "shell.navigation.train",
    aliases: ["fine-tune", "training"],
  },
  {
    id: "switchToRecipes",
    icon: ChefHatIcon,
    labelKey: "shell.navigation.recipes",
    aliases: ["data", "datasets"],
  },
  {
    id: "switchToImages",
    icon: ImageIcon,
    labelKey: "shell.navigation.images",
    aliases: ["generate"],
  },
  {
    id: "switchToVideo",
    icon: FlimSlateIcon,
    labelKey: "shell.navigation.video",
    aliases: ["generate"],
  },
  {
    id: "switchToAudio",
    icon: AiSpeechIcon,
    labelKey: "shell.navigation.audio",
    aliases: ["speech", "tts", "voice", "music", "transcribe"],
  },
  {
    id: "switchToExport",
    icon: Download01Icon,
    labelKey: "shell.navigation.export",
    aliases: ["gguf", "checkpoint"],
  },
];

const SETTINGS_TAB_LABELS: Record<SettingsTab, TranslationKey> = {
  general: "settings.tabs.general",
  profile: "settings.tabs.profile",
  accounts: "settings.tabs.accounts",
  appearance: "settings.tabs.appearance",
  resources: "settings.tabs.resources",
  chat: "settings.tabs.chat",
  personalization: "settings.tabs.personalization",
  voice: "settings.tabs.voice",
  connections: "settings.tabs.connections",
  connectors: "settings.tabs.connectors",
  library: "shell.navigation.library",
  data: "settings.tabs.data",
  "import-export": "settings.tabs.importExport",
  knowledge: "settings.tabs.knowledge",
  characters: "settings.tabs.characters",
  assistants: "settings.tabs.assistants",
  sandbox: "settings.tabs.sandbox",
  "api-keys": "settings.tabs.apiKeys",
  "remote-lan": "settings.tabs.remoteLan",
  agent: "shell.navigation.claw",
  agents: "settings.tabs.agents",
  "keyboard-shortcuts": "settings.tabs.keyboardShortcuts",
  browser: "browser.settingsTitle",
  "computer-use": "computerUse.settings.title",
  debugging: "settings.tabs.debugging",
  about: "settings.tabs.about",
};

export function CommandPalette() {
  const isOpen = useCommandPaletteStore((s) => s.isOpen);
  const setOpen = useCommandPaletteStore((s) => s.setOpen);

  useShortcut("openCommandPalette", () =>
    useCommandPaletteStore.getState().toggle(),
  );

  // Auth routes unmount the palette; close it so it does not come back open.
  useEffect(() => () => useCommandPaletteStore.getState().setOpen(false), []);

  // A chord pressed over the palette (⌘, / ⌘K, a workspace or new chat) acts behind it; it gives way.
  const settingsOpen = useSettingsDialogStore((s) => s.open);
  const chatSearchOpen = useChatSearchStore((s) => s.isOpen);
  const href = useRouterState({ select: (s) => s.location.href });
  // biome-ignore lint/correctness/useExhaustiveDependencies: href is the trigger, not an input.
  useEffect(() => {
    useCommandPaletteStore.getState().close();
  }, [href]);
  useEffect(() => {
    if (settingsOpen || chatSearchOpen) {
      useCommandPaletteStore.getState().close();
    }
  }, [settingsOpen, chatSearchOpen]);

  return (
    <CommandDialog
      open={isOpen}
      onOpenChange={setOpen}
      className="chat-search-surface rounded-3xl! max-sm:rounded-none! top-[calc(50%+var(--studio-window-chrome-top,0px)/2)] -translate-y-1/2 w-[calc(680px*var(--ui-space-scale,1))] max-w-[calc(100%-2rem)] gap-0 p-0 ring-0 duration-[180ms] ease-[cubic-bezier(0.16,1,0.3,1)] sm:max-w-[calc(680px*var(--ui-space-scale,1))]"
      overlayClassName="bg-transparent supports-backdrop-filter:backdrop-blur-none"
    >
      <PaletteContent />
    </CommandDialog>
  );
}

function WorkspaceItem({
  workspace,
  onSelect,
}: {
  workspace: (typeof WORKSPACES)[number];
  onSelect: () => void;
}) {
  const t = useT();
  const available = useShortcutAvailable(workspace.id, false);
  const label = useShortcutLabel(workspace.id);
  if (!available) return null;
  return (
    <PaletteItem onSelect={onSelect} keywords={workspace.aliases}>
      <HugeiconsIcon icon={workspace.icon} strokeWidth={1.75} />
      <span>{t(workspace.labelKey)}</span>
      {label && <PaletteShortcut>{label}</PaletteShortcut>}
    </PaletteItem>
  );
}

function PaletteContent() {
  const t = useT();
  const close = useCommandPaletteStore((s) => s.close);
  const [query, setQuery] = useState("");
  // Content stays mounted through the exit animation, so a quick reopen would keep the old filter.
  const isOpen = useCommandPaletteStore((s) => s.isOpen);
  const [wasOpen, setWasOpen] = useState(isOpen);
  const [hasOpened, setHasOpened] = useState(isOpen);
  if (isOpen !== wasOpen) {
    setWasOpen(isOpen);
    if (isOpen) setQuery("");
    if (isOpen && !hasOpened) setHasOpened(true);
  }
  const hasQuery = query.trim().length > 0;
  return (
    <Command className="rounded-3xl p-0" filter={paletteFilter}>
      <div className="flex items-center gap-3 border-b border-border/40 py-3 pr-4 pl-6">
        <CommandPrimitive.Input
          placeholder={t("shell.commandPalette.placeholder")}
          value={query}
          onValueChange={setQuery}
          className="h-9 flex-1 bg-transparent text-ui-16 outline-none placeholder:text-muted-foreground"
        />
        {/* cmdk runs the selected row on an Enter from anywhere inside it, so keep this one on the button. */}
        <button
          type="button"
          onClick={close}
          onKeyDown={(e) => {
            if (e.key === "Enter") e.stopPropagation();
          }}
          className="flex size-8 items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
          aria-label={t("common.close")}
        >
          <HugeiconsIcon
            icon={Cancel01Icon}
            strokeWidth={1.75}
            className="size-[calc(18px*var(--ui-space-scale,1))]"
          />
        </button>
      </div>
      <PaletteResults hasQuery={hasQuery} isOpen={isOpen} hasOpened={hasOpened} />
    </Command>
  );
}

const PaletteResults = memo(function PaletteResults({
  hasQuery,
  isOpen,
  hasOpened,
}: {
  hasQuery: boolean;
  isOpen: boolean;
  hasOpened: boolean;
}) {
  const t = useT();
  const navigate = useNavigate();
  const close = useCommandPaletteStore((s) => s.close);
  const isOwner = useIsAccountOwner();
  const { isDark, toggleTheme, anchorRef } = useAnimatedThemeToggle();
  const newChatAvailable = useShortcutAvailable("newChat", false);
  const newChatLabel = useShortcutLabel("newChat");
  const newTempChatAvailable = useShortcutAvailable("newTemporaryChat", false);
  const newTempChatLabel = useShortcutLabel("newTemporaryChat");
  const toggleSidebarLabel = useShortcutLabel("toggleSidebar");
  const findInPageLabel = useShortcutLabel("findInPage");
  const searchLabel = useShortcutLabel("searchChats");
  const settingsLabel = useShortcutLabel("openSettings");
  const shortcutsLabel = useShortcutLabel("openKeyboardShortcuts");

  const runAndClose = (action: () => void) => () => {
    close();
    action();
  };

  // Shortcut predicates refuse while a dialog is open; defer until it unmounts.
  const runAfterClose = (action: () => void) => () => {
    close();
    scheduleAfterModalClose(
      action,
      () =>
        typeof document !== "undefined" &&
        document.querySelector('[data-slot="dialog-content"]') !== null,
    );
  };

  const openSettings = (tab?: SettingsTab) =>
    runAndClose(() => {
      useSettingsDialogStore.getState().openDialog(tab, {
        opener: useCommandPaletteStore.getState().opener,
      });
    });

  return (
      <CommandList className="cmd-native-scrollbar hover-scrollbar h-[calc(420px*var(--ui-space-scale,1))] max-h-[60dvh] px-2 py-1.5">
        <CommandEmpty className="py-6 text-center text-xs text-muted-foreground">
          {t("shell.commandPalette.noResults")}
        </CommandEmpty>
        <CommandGroup
          heading={t("shell.commandPalette.navigation")}
          className="p-0"
        >
          {WORKSPACES.map((workspace) => (
            <WorkspaceItem
              key={workspace.id}
              workspace={workspace}
              onSelect={runAndClose(() => void triggerShortcut(workspace.id))}
            />
          ))}
          <PaletteItem
            onSelect={runAndClose(() => void navigate({ to: "/library" }))}
          >
            <HugeiconsIcon icon={LibrariesIcon} strokeWidth={1.75} />
            <span>{t("shell.navigation.library")}</span>
          </PaletteItem>
          <PaletteItem
            onSelect={runAndClose(() => void navigate({ to: "/tasks" }))}
            keywords={["scheduled", "schedule", "tasks", "reminders"]}
          >
            <HugeiconsIcon icon={Clock01Icon} strokeWidth={1.75} />
            <span>{t("shell.navigation.tasks")}</span>
          </PaletteItem>
          <PaletteItem
            onSelect={runAndClose(() => void navigate({ to: "/translate" }))}
            keywords={["translate", "translation", "language"]}
          >
            <HugeiconsIcon icon={AiTranslateIcon} strokeWidth={1.75} />
            <span>{t("shell.navigation.translate")}</span>
          </PaletteItem>
          <PaletteItem
            onSelect={runAndClose(() => void navigate({ to: "/characters" }))}
            keywords={["characters", "roleplay", "persona", "card", "group chat"]}
          >
            <HugeiconsIcon icon={MaskTheater02Icon} strokeWidth={1.75} />
            <span>{t("shell.navigation.characters")}</span>
          </PaletteItem>
          <PaletteItem
            onSelect={runAndClose(() => void navigate({ to: "/assistants" }))}
            keywords={["assistants", "agents", "teacher", "advisor", "tutor", "coach", "templates"]}
          >
            <HugeiconsIcon icon={AssistantIcon} strokeWidth={1.75} />
            <span>{t("shell.navigation.assistants")}</span>
          </PaletteItem>
          <PaletteItem
            onSelect={runAndClose(() => void navigate({ to: "/monitor" }))}
            keywords={["monitor", "gpu", "cpu", "memory", "vram", "tokens per second"]}
          >
            <HugeiconsIcon icon={ActivityIcon} strokeWidth={1.75} />
            <span>{t("shell.navigation.monitor")}</span>
          </PaletteItem>
          <PaletteItem
            onSelect={runAndClose(() => openUsage())}
            keywords={["usage", "tokens", "cost", "limits", "spending", "providers"]}
          >
            <HugeiconsIcon icon={UsageIcon} strokeWidth={1.75} />
            <span>{t("shell.navigation.usage")}</span>
          </PaletteItem>
          <PaletteItem
            onSelect={runAndClose(() => void navigate({ to: "/api-monitor" }))}
            keywords={["api", "monitor", "requests"]}
          >
            <HugeiconsIcon icon={ApiIcon} strokeWidth={1.75} />
            <span>{t("shell.navigation.api")}</span>
          </PaletteItem>
          <PaletteItem onSelect={openSettings()} keywords={["preferences"]}>
            <HugeiconsIcon icon={Settings01Icon} strokeWidth={1.75} />
            <span>{t("shell.navigation.settings")}</span>
            {settingsLabel && (
              <PaletteShortcut>{settingsLabel}</PaletteShortcut>
            )}
          </PaletteItem>
        </CommandGroup>
        <CommandSeparator />
        <CommandGroup
          heading={t("shell.commandPalette.actions")}
          className="p-0"
        >
          {newChatAvailable && (
            <PaletteItem
              onSelect={runAndClose(() => void triggerShortcut("newChat"))}
            >
              <HugeiconsIcon icon={PencilEdit02Icon} strokeWidth={1.75} />
              <span>{t("shell.navigation.newChat")}</span>
              {newChatLabel && (
                <PaletteShortcut>{newChatLabel}</PaletteShortcut>
              )}
            </PaletteItem>
          )}
          {newTempChatAvailable && (
            <PaletteItem
              onSelect={runAndClose(
                () => void triggerShortcut("newTemporaryChat"),
              )}
              keywords={["temporary", "incognito", "private", "chat"]}
            >
              <HugeiconsIcon icon={PencilEdit02Icon} strokeWidth={1.75} />
              <span>{t("shell.commandPalette.newTemporaryChat")}</span>
              {newTempChatLabel && (
                <PaletteShortcut>{newTempChatLabel}</PaletteShortcut>
              )}
            </PaletteItem>
          )}
          <PaletteItem
            onSelect={runAndClose(() =>
              useChatSearchStore.getState().open({
                opener: useCommandPaletteStore.getState().opener,
              }),
            )}
          >
            <HugeiconsIcon icon={Search01Icon} strokeWidth={1.75} />
            <span>{t("shell.commandPalette.searchChats")}</span>
            {searchLabel && <PaletteShortcut>{searchLabel}</PaletteShortcut>}
          </PaletteItem>
          <PaletteItem
            onSelect={runAfterClose(() => requestFind(null))}
            keywords={["find", "search", "page"]}
          >
            <HugeiconsIcon icon={Search01Icon} strokeWidth={1.75} />
            <span>{t("shell.commandPalette.findInPage")}</span>
            {findInPageLabel && (
              <PaletteShortcut>{findInPageLabel}</PaletteShortcut>
            )}
          </PaletteItem>
          <PaletteItem
            onSelect={runAfterClose(() => void triggerShortcut("toggleSidebar"))}
            keywords={["sidebar", "collapse", "expand", "panel"]}
          >
            <HugeiconsIcon icon={DashboardCircleIcon} strokeWidth={1.75} />
            <span>{t("shell.commandPalette.toggleSidebar")}</span>
            {toggleSidebarLabel && (
              <PaletteShortcut>{toggleSidebarLabel}</PaletteShortcut>
            )}
          </PaletteItem>
          <PaletteItem
            onSelect={openSettings("keyboard-shortcuts")}
            keywords={["shortcuts", "hotkeys", "keybindings", "keyboard"]}
          >
            <HugeiconsIcon icon={Settings01Icon} strokeWidth={1.75} />
            <span>{t("shell.commandPalette.keyboardShortcuts")}</span>
            {shortcutsLabel && (
              <PaletteShortcut>{shortcutsLabel}</PaletteShortcut>
            )}
          </PaletteItem>
          <PaletteItem
            ref={anchorRef as React.Ref<HTMLDivElement>}
            onSelect={runAndClose(() => void toggleTheme())}
            keywords={["theme"]}
          >
            {isDark ? (
              <HugeiconsIcon icon={Sun03Icon} strokeWidth={1.75} />
            ) : (
              <HugeiconsIcon
                icon={Moon02Icon}
                strokeWidth={1.75}
                className="size-4"
              />
            )}
            <span>
              {isDark
                ? t("shell.navigation.lightMode")
                : t("shell.navigation.darkMode")}
            </span>
          </PaletteItem>
        </CommandGroup>
        {hasOpened && (
          <LazyImportBoundary fallback={null}>
            <Suspense fallback={null}>
              <CommandPaletteSpotlight
                isOpen={isOpen}
                runAndClose={runAndClose}
                runAfterClose={runAfterClose}
              />
            </Suspense>
          </LazyImportBoundary>
        )}
        {hasQuery && (
          <>
            <CommandSeparator />
            <CommandGroup
              heading={t("shell.navigation.settings")}
              className="p-0"
            >
              {SETTINGS_TABS.filter((tab) =>
                settingsTabVisible(tab, isOwner),
              ).map((tab) => (
                <PaletteItem
                  key={tab}
                  keywords={DIALOG_SETTINGS_SEARCH_INDEX[tab].map((key) =>
                    t(key),
                  )}
                  onSelect={openSettings(tab)}
                >
                  <HugeiconsIcon icon={Settings01Icon} strokeWidth={1.75} />
                  <span className="text-muted-foreground">
                    {t("shell.navigation.settings")}
                  </span>
                  <span className="text-muted-foreground">→</span>
                  <span>{t(SETTINGS_TAB_LABELS[tab])}</span>
                </PaletteItem>
              ))}
            </CommandGroup>
          </>
        )}
      </CommandList>
  );
});
