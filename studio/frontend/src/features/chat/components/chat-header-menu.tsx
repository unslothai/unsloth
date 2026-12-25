// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuShortcut,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { useChatFavoritesStore } from "@/features/library/chats/favorites-store";
import { resumesThought } from "@/features/model-picker";
import { isNpuModelId } from "@/features/npu";
import { useShortcutLabel } from "@/features/settings";
import type { ShortcutId } from "@/features/settings";
import { type TranslationKey, useLocale, useT } from "@/i18n";
import { StarPointedIcon, TrashIcon } from "@/lib/hugeicons-derived";
import { useIsAccountOwner } from "@/features/auth";
import { exportLayaLog } from "@/features/chat/voice/laya-log-api";
import { useVoiceSettingsStore } from "@/features/settings/stores/voice-settings-store";
import { isDownloadCancelled } from "@/lib/native-files";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import {
  ArchiveIcon,
  BubbleChatTemporaryIcon,
  Cancel01Icon,
  Clock01Icon,
  Moon02Icon,
  CollapseIcon,
  Download01Icon,
  Edit03Icon,
  LayerIcon,
  PinIcon,
  PinOffIcon,
  PlusSignIcon,
  ViewIcon,
  ViewOffSlashIcon,
} from "@hugeicons/core-free-icons";
import { FolderExportIcon } from "@/lib/folder-icons";
import { Copy01Icon } from "@/lib/copy-icon";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { ProjectIcon } from "@/lib/project-icon";
import { ForkIcon } from "@/lib/fork-icon";
import {
  type ReactNode,
  Suspense,
  lazy,
  useState,
  useSyncExternalStore,
} from "react";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { formatWakeTime, sleepPresets } from "../utils/chat-sleep";
import {
  type ActiveChatMenu,
  useActiveChatMenuStore,
} from "../stores/active-chat-menu-store";
import { requestThreadCompaction } from "../stores/compact-request-store";
import { isExternalModelId } from "../external-providers";
import {
  liveThreadBranch,
  liveThreadRunning,
  subscribeLiveThreadViews,
} from "../utils/live-thread-head";
import {
  hasPreStreamRunReservation,
  subscribePreStreamRunReservations,
} from "../utils/pre-stream-run-reservation";
import {
  type ConversationExportFormat,
  chatExportOptions,
  exportConversationByFormat,
  getSidebarItemThreadIds,
} from "./chat-row-menu";
import {
  chatFolderSessionId,
  OpenChatFolderItem,
  UploadToChatFolderItem,
} from "./open-chat-folder-item";
import { ExportFormatItems } from "./export-format-items";

const MENU = "library-actions-menu pill-menu-items";
const ICON = "size-icon";
const LABEL = "px-3 pb-1 pt-2 font-normal text-muted-foreground";
/** The header's "…" buttons. Open reads aria-expanded: the trigger's tooltip overwrites data-state. */
export const CHAT_MENU_TRIGGER =
  "flex size-[calc(30px*var(--ui-space-scale,1))] cursor-pointer items-center justify-center rounded-full text-nav-fg transition-colors hover:bg-nav-surface-hover hover:text-black focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring aria-expanded:bg-nav-surface-hover aria-expanded:text-black dark:hover:text-white dark:aria-expanded:text-white";
export const CHAT_MENU = MENU;
const MOVE_TO_LIST =
  "no-scrollbar -my-0.5 max-h-[calc(260px*var(--ui-space-scale,1))] overflow-y-auto overscroll-contain";

// Lazy: the scheduled tasks module loads with /tasks.
const TaskDialog = lazy(() =>
  import("@/features/scheduled-tasks/task-dialog").then((m) => ({
    default: m.TaskDialog,
  })),
);

function Shortcut({ id }: { id: ShortcutId }) {
  const label = useShortcutLabel(id);
  return label ? <DropdownMenuShortcut>{label}</DropdownMenuShortcut> : null;
}

/** The sidebar row's Sleep submenu, for the open chat. */
function SleepSubmenu({ sleep }: { sleep: NonNullable<ActiveChatMenu["sleep"]> }) {
  const t = useT();
  const locale = useLocale();
  const now = Date.now();
  return (
    <DropdownMenuSub>
      <DropdownMenuSubTrigger className="gap-2.5">
        <HugeiconsIcon icon={Moon02Icon} strokeWidth={1.75} className={ICON} />
        {t("shell.sleep.sleep")}
      </DropdownMenuSubTrigger>
      <DropdownMenuSubContent className={cn(MENU, "w-64")}>
        {sleepPresets(new Date(now)).map((preset) => (
          <DropdownMenuItem key={preset.id} onSelect={() => sleep.until(preset.at)}>
            <span className="truncate tabular-nums">
              {t(`shell.sleep.${preset.id}` as TranslationKey)}
              <span className="text-muted-foreground">
                {" · "}
                {formatWakeTime(preset.at, now, locale)}
              </span>
            </span>
          </DropdownMenuItem>
        ))}
        {sleep.generating ? (
          <>
            <DropdownMenuSeparator className="mx-3" />
            <DropdownMenuItem onSelect={sleep.whenFinished}>{t("shell.sleep.whenFinished")}</DropdownMenuItem>
          </>
        ) : null}
        <DropdownMenuSeparator className="mx-3" />
        <DropdownMenuItem onSelect={sleep.custom}>{t("shell.sleep.custom")}</DropdownMenuItem>
      </DropdownMenuSubContent>
    </DropdownMenuSub>
  );
}

function Item({
  icon,
  glyph,
  children,
  onSelect,
  shortcut,
  destructive,
  disabled,
}: {
  icon?: IconSvgElement;
  glyph?: ReactNode;
  children: ReactNode;
  onSelect: () => void;
  shortcut?: ShortcutId;
  destructive?: boolean;
  disabled?: boolean;
}) {
  return (
    <DropdownMenuItem
      onSelect={onSelect}
      disabled={disabled}
      variant={destructive ? "destructive" : "default"}
    >
      {icon ? (
        <HugeiconsIcon icon={icon} strokeWidth={1.75} className={ICON} />
      ) : (
        glyph
      )}
      <span className="truncate">{children}</span>
      {shortcut ? <Shortcut id={shortcut} /> : null}
    </DropdownMenuItem>
  );
}

function TemporaryChatButton({
  temporary,
  onToggle,
}: {
  temporary: boolean;
  onToggle: () => void;
}) {
  const t = useT();
  const label = t(
    temporary
      ? "chatExtras.headerMenu.temporaryOff"
      : "chatExtras.headerMenu.temporaryOn",
  );
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          onClick={onToggle}
          className={cn(
            "flex size-[calc(30px*var(--ui-space-scale,1))] cursor-pointer items-center justify-center rounded-full transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
            temporary
              ? "bg-wash-10 text-foreground hover:bg-wash-15"
              : "text-nav-fg hover:bg-nav-surface-hover hover:text-black dark:hover:text-white",
          )}
          aria-label={label}
          aria-pressed={temporary}
        >
          <HugeiconsIcon
            icon={BubbleChatTemporaryIcon}
            strokeWidth={1.75}
            className="size-icon"
          />
        </button>
      </TooltipTrigger>
      <TooltipContent side="bottom" sideOffset={6} className="tooltip-compact">
        {label}
      </TooltipContent>
    </Tooltip>
  );
}

function ChatMenuItems({
  menu,
  onAddScheduledTask,
}: {
  menu: ActiveChatMenu;
  onAddScheduledTask: () => void;
}) {
  const t = useT();
  const preStreamRunActive = useSyncExternalStore(
    subscribePreStreamRunReservations,
    () => hasPreStreamRunReservation([menu.item.id]),
    () => false,
  );
  const liveRunActive = useSyncExternalStore(
    subscribeLiveThreadViews,
    () => liveThreadRunning(menu.item.id),
    () => false,
  );
  const busy = useChatRuntimeStore((state) =>
    state.modelLoading || Boolean(state.runningByThreadId[menu.item.id]),
  ) || preStreamRunActive || liveRunActive;
  const compact = () => {
    const runtime = useChatRuntimeStore.getState();
    if (
      menu.item.type !== "single" ||
      runtime.modelLoading ||
      runtime.runningByThreadId[menu.item.id] ||
      hasPreStreamRunReservation([menu.item.id]) ||
      liveThreadRunning(menu.item.id)
    ) return;
    if (!liveThreadBranch(menu.item.id)?.length) {
      toast.info(t("chatMenu.compactEmpty"));
      return;
    }
    // A cloud connection summarizes, which needs neither tools nor a resumable local model.
    if (!isExternalModelId(runtime.params.checkpoint) && (!runtime.supportsTools || !(resumesThought({
      loadedIsGguf: runtime.loadedIsGguf,
      loadedIsMlx: runtime.loadedIsMlx,
      activeGgufVariant: runtime.activeGgufVariant,
      activeNativePathToken: runtime.activeNativePathToken,
      checkpoint: runtime.params.checkpoint,
    }) || isNpuModelId(runtime.params.checkpoint)))) {
      toast.info(t("chatMenu.compactUnsupported"));
      return;
    }
    requestThreadCompaction(menu.item.id);
  };
  const favorite = useChatFavoritesStore((state) =>
    state.chatIds.includes(menu.item.id),
  );
  const voiceLogOptOut = useVoiceSettingsStore((s) =>
    getSidebarItemThreadIds(menu.item).every((id) => s.voiceLogOptOutThreadIds.includes(id)),
  );
  const setVoiceLogOptOut = useVoiceSettingsStore((s) => s.setVoiceLogOptOut);
  const isOwner = useIsAccountOwner();
  const exportVoiceLog = async () => {
    try {
      let rows = 0;
      for (const id of getSidebarItemThreadIds(menu.item)) {
        rows += await exportLayaLog({ threadId: id, only: "all" });
      }
      toast.success(t("chatMenu.voiceLogExported", { n: String(rows) }));
    } catch (error) {
      if (!isDownloadCancelled(error)) toast.error(t("settings.voice.voiceMode.exportFailed"));
    }
  };
  // As the Library exports one: each thread behind the chat, a comparison's two included.
  const exportAs = async (format: ConversationExportFormat) => {
    try {
      for (const id of getSidebarItemThreadIds(menu.item)) {
        await exportConversationByFormat(id, format);
      }
    } catch (error) {
      if (!isDownloadCancelled(error)) {
        toast.error(t("settings.data.exportFailed"));
      }
    }
  };
  return (
    <>
      <Item icon={Edit03Icon} onSelect={menu.rename} shortcut="renameChat">
        {t("common.rename")}
      </Item>
      <Item
        icon={menu.pinned ? PinOffIcon : PinIcon}
        onSelect={menu.togglePin}
        shortcut="togglePinChat"
      >
        {t(
          menu.pinned
            ? "settings.data.library.unpin"
            : "settings.data.library.pin",
        )}
      </Item>
      <Item
        glyph={
          <HugeiconsIcon
            icon={StarPointedIcon}
            strokeWidth={1.75}
            className={cn(ICON, favorite && "[&_path]:fill-current")}
          />
        }
        onSelect={() =>
          useChatFavoritesStore.getState().setChats([menu.item.id], !favorite)
        }
      >
        {t(
          favorite
            ? "library.menu.removeFromFavorites"
            : "library.menu.addToFavorites",
        )}
      </Item>
      <Item
        icon={menu.unread ? ViewIcon : ViewOffSlashIcon}
        onSelect={menu.toggleUnread}
        shortcut="markChatUnread"
      >
        {t(
          menu.unread
            ? "shell.selection.markRead"
            : "shell.selection.markUnread",
        )}
      </Item>
      <DropdownMenuSeparator className="mx-3" />
      <Item
        icon={CollapseIcon}
        onSelect={compact}
        disabled={menu.item.type !== "single" || busy}
      >
        {t("chatMenu.compact")}
      </Item>
      <Item
        glyph={<HugeiconsIcon icon={ForkIcon} strokeWidth={1.75} className={ICON} />}
        onSelect={menu.fork}
        disabled={!menu.canFork}
        shortcut="forkChat"
      >
        {t("library.chats.menu.fork")}
      </Item>
      <DropdownMenuSeparator className="mx-3" />
      <DropdownMenuSub>
        <DropdownMenuSubTrigger className="gap-2.5">
          <HugeiconsIcon
            icon={FolderExportIcon}
            strokeWidth={1.75}
            className={ICON}
          />
          {t("shell.sections.moveTo")}
        </DropdownMenuSubTrigger>
        <DropdownMenuSubContent
          className={cn(
            MENU,
            "max-h-[var(--radix-dropdown-menu-content-available-height)] w-56 overflow-y-auto",
          )}
        >
          <DropdownMenuLabel className={LABEL}>
            {t("shell.navigation.projects")}
          </DropdownMenuLabel>
          <Item icon={PlusSignIcon} onSelect={menu.newProject}>
            {t("library.chats.toolbar.newProject")}
          </Item>
          {menu.projects.length > 0 && (
            <div className={MOVE_TO_LIST}>
              {menu.projects.map((entry) => (
                <Item
                  key={entry.id}
                  icon={ProjectIcon}
                  onSelect={() => menu.moveToProject(entry.id)}
                >
                  {entry.name}
                </Item>
              ))}
            </div>
          )}
          {menu.project && (
            <Item icon={Cancel01Icon} onSelect={() => menu.moveToProject(null)}>
              {menu.project.name
                ? t("shell.sections.removeFrom", { name: menu.project.name })
                : t("shell.sections.removeFromProject")}
            </Item>
          )}
          <DropdownMenuSeparator className="mx-3" />
          <DropdownMenuLabel className={LABEL}>
            {t("shell.sections.sectionsHeading")}
          </DropdownMenuLabel>
          <Item icon={PlusSignIcon} onSelect={menu.newSection}>
            {t("shell.sections.newSection")}
          </Item>
          {menu.sections.length > 0 && (
            <div className={MOVE_TO_LIST}>
              {menu.sections.map((entry) => (
                <Item
                  key={entry.id}
                  icon={LayerIcon}
                  onSelect={() => menu.moveToSection(entry.id)}
                >
                  {entry.name}
                </Item>
              ))}
            </div>
          )}
          {menu.section && (
            <Item icon={Cancel01Icon} onSelect={() => menu.moveToSection(null)}>
              {t("shell.sections.removeFrom", { name: menu.section.name })}
            </Item>
          )}
        </DropdownMenuSubContent>
      </DropdownMenuSub>
      <DropdownMenuSub>
        <DropdownMenuSubTrigger className="gap-2.5">
          <HugeiconsIcon
            icon={Copy01Icon}
            strokeWidth={1.75}
            className={ICON}
          />
          {t("chatMenu.copy")}
        </DropdownMenuSubTrigger>
        <DropdownMenuSubContent className={cn(MENU, "w-56")}>
          <DropdownMenuItem onSelect={menu.copyMarkdown}>
            {t("settings.keyboardShortcuts.actions.copyChatAsMarkdown.label")}
            <Shortcut id="copyChatAsMarkdown" />
          </DropdownMenuItem>
          <DropdownMenuItem onSelect={menu.copySessionId}>
            {t("settings.keyboardShortcuts.actions.copySessionId.label")}
            <Shortcut id="copySessionId" />
          </DropdownMenuItem>
        </DropdownMenuSubContent>
      </DropdownMenuSub>
      <DropdownMenuSub>
        <DropdownMenuSubTrigger className="gap-2.5">
          <HugeiconsIcon
            icon={Download01Icon}
            strokeWidth={1.75}
            className={ICON}
          />
          {t("common.export")}
        </DropdownMenuSubTrigger>
        <DropdownMenuSubContent className={cn(MENU, "w-48")}>
          <ExportFormatItems
            options={chatExportOptions().map(({ label, format }) => ({
              key: format,
              label,
            }))}
            onSelect={(format) => void exportAs(format)}
            subContentClassName={cn(MENU, "w-48")}
          />
        </DropdownMenuSubContent>
      </DropdownMenuSub>
      <DropdownMenuSeparator className="mx-3" />
      <Item icon={Clock01Icon} onSelect={onAddScheduledTask}>
        {t("chatMenu.addScheduledTask")}
      </Item>
      {menu.sleep ? <SleepSubmenu sleep={menu.sleep} /> : null}
      {/* Only with the folder items, or it doubles the next separator. */}
      {chatFolderSessionId(menu.item) ? <DropdownMenuSeparator className="mx-3" /> : null}
      <OpenChatFolderItem item={menu.item} />
      <UploadToChatFolderItem item={menu.item} />
      <DropdownMenuCheckboxItem
        checked={voiceLogOptOut}
        onCheckedChange={(checked) => {
          for (const id of getSidebarItemThreadIds(menu.item)) setVoiceLogOptOut(id, checked === true);
        }}
      >
        {t("chatMenu.voiceLogOptOut")}
      </DropdownMenuCheckboxItem>
      {isOwner ? (
        <Item icon={Download01Icon} onSelect={() => void exportVoiceLog()}>
          {t("chatMenu.voiceLogExport")}
        </Item>
      ) : null}
      <DropdownMenuSeparator className="mx-3" />
      <Item icon={ArchiveIcon} onSelect={menu.archive} shortcut="archiveChat">
        {t("settings.data.library.archive")}
      </Item>
      <Item icon={TrashIcon} onSelect={menu.remove} destructive={true}>
        {t("common.delete")}
      </Item>
    </>
  );
}

export function ChatHeaderMenu({
  temporary,
  onToggleTemporary,
}: {
  temporary: boolean;
  onToggleTemporary: () => void;
}) {
  const menu = useActiveChatMenuStore((state) => state.menu);
  if (!temporary && menu) {
    return null;
  }
  return (
    <TemporaryChatButton temporary={temporary} onToggle={onToggleTemporary} />
  );
}

/** `threadId` guards against a menu left from the previous chat. */
export function ChatTitleMenu({
  threadId,
  fallback,
}: {
  threadId: string | null | undefined;
  fallback?: ReactNode;
}) {
  const t = useT();
  const menu = useActiveChatMenuStore((state) => state.menu);
  const [taskProject, setTaskProject] = useState<string | null | undefined>();
  if (!menu || !threadId || menu.item.id !== threadId) {
    return fallback ?? null;
  }
  return (
    <>
      <DropdownMenu>
        <DropdownMenuTrigger asChild={true}>
          <button
            type="button"
            aria-label={`${t("chatMenu.more")}: ${menu.item.title}`}
            className="chat-title-trigger mr-[calc(6px*var(--ui-space-scale,1))] ml-[calc(6px*var(--ui-space-scale,1))] flex h-[var(--studio-chat-control-height,34px)] min-w-0 max-w-[min(28rem,45vw)] shrink cursor-pointer items-center gap-2.5 rounded-full px-2.5 text-ui-13p5 font-medium text-foreground transition-colors hover:bg-nav-surface-hover focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring aria-expanded:bg-nav-surface-hover"
          >
            <span className="min-w-0 truncate">{menu.item.title}</span>
            <HugeiconsIcon
              icon={ChevronDownStandardIcon}
              strokeWidth={1.75}
              className="size-3.5 shrink-0 text-muted-foreground"
            />
          </button>
        </DropdownMenuTrigger>
        {/* ml-0: align with the title's hover box. */}
        <DropdownMenuContent
          align="start"
          sideOffset={6}
          className={cn(MENU, "w-64 data-[align=start]:ml-0")}
        >
          <ChatMenuItems
            menu={menu}
            onAddScheduledTask={() => setTaskProject(menu.project?.id ?? null)}
          />
        </DropdownMenuContent>
      </DropdownMenu>
      {taskProject !== undefined && (
        <Suspense fallback={null}>
          <TaskDialog
            task={null}
            initialProjectId={taskProject}
            chat={{ id: menu.item.id, title: menu.item.title }}
            onClose={() => setTaskProject(undefined)}
          />
        </Suspense>
      )}
    </>
  );
}
