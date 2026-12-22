// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { BrushCleaningIcon } from "@/lib/brush-cleaning-icon";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
  useSidebar,
} from "@/components/ui/sidebar";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import {
  ContextMenu,
  ContextMenuContent,
  ContextMenuItem,
  ContextMenuLabel,
  ContextMenuSeparator,
  ContextMenuSub,
  ContextMenuSubContent,
  ContextMenuSubTrigger,
  ContextMenuTrigger,
} from "@/components/ui/context-menu";
import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuGroup,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuShortcut,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { NonModalDropdownMenu } from "@/components/ui/non-modal-dropdown-menu";
import { ProgressiveRows } from "@/components/progressive-rows";
import {
  returnToChatThreadId,
  useApprovalWaitingStore,
  watchApprovalWaiting,
} from "@/features/chat/utils/approval-waiting";
import { keepOpenedChats, touchOpenedChat } from "@/features/chat/utils/opened-chats";
import { liveThreadBranch } from "@/features/chat/utils/live-thread-head";
import { isAssistantLocalThreadId } from "@/features/chat/utils/thread-ids";
import {
  HELP_GROUPS,
  HELP_ITEMS,
  helpActionAvailable,
  runHelpAction,
} from "@/components/help-actions";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Badge } from "@/components/ui/badge";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { useAnimatedThemeToggle } from "@/components/ui/animated-theme-toggler";
import {
  DesktopTitlebarNavigation,
  shouldUseCustomWindowTitlebar,
  shouldUseNativeMacWindowTitlebar,
} from "@/components/tauri/window-titlebar";
// deep imports avoid the Images index because its ImagesPage re-export would undo the code split.
/* eslint-disable no-restricted-imports */
import {
  isWorkflowEnabled,
  useImageWorkflowStore,
} from "@/features/images/stores/image-workflow-store";
import { WORKFLOW_TABS, type WorkflowId } from "@/features/images/workflows";
import { useAudioWorkspaceStore } from "@/features/audio/stores/audio-workspace-store";
import {
  AUDIO_WORKFLOWS,
  type AudioWorkflowId,
} from "@/features/audio/workflows";
/* eslint-enable no-restricted-imports */
import { SIDEBAR_SURFACE } from "@/lib/surface-registry";
import { cn } from "@/lib/utils";
import { createNavigationNonce } from "@/lib/navigation-nonce";
import { copyToClipboardFrom } from "@/lib/copy-to-clipboard";
import { isTauri } from "@/lib/api-base";
import { useTauriRepairController } from "@/hooks/tauri-repair-context";
import { useFullInstallUpgrade } from "@/hooks/use-full-install-upgrade";
import { useWebUpdateCheck } from "@/hooks/use-web-update-check";
import { useUiSpaceScale } from "@/hooks/use-ui-space-scale";
import { useHoverFlyout } from "@/hooks/use-hover-flyout";
import { NAV_FLYOUT_INTENT, NAV_TOOLTIP_INTENT } from "@/lib/hover-intent";
import {
  ArchiveIcon,
  Cancel01Icon,
  GiftIcon,
  SnowflakeIcon,
  BadgeInfoIcon,
  ChefHatIcon,
  CloudIcon,
  CursorInfo02Icon,
  DashboardCircleIcon,
  Download01Icon,
  Edit03Icon,
  FlimSlateIcon,
  HelpCircleIcon,
  ImageIcon,
  InformationCircleIcon,
  LibrariesIcon,
  Logout05Icon,
  Moon02Icon,
  MoreHorizontalIcon,
  MoreVerticalIcon,
  Search01Icon,
  PinIcon,
  PinOffIcon,
  PlusSignIcon,
  PowerIcon,
  PencilEdit02Icon,
  Refresh01Icon,
  LayoutAlignLeftIcon,
  Sun03Icon,
  UserCircleIcon,
  ViewIcon,
  ViewOffSlashIcon,
  ZapIcon,
  PanelLeftIcon,
  LeftToRightListBulletIcon,
  LayerIcon,
  ActivityIcon,
  ApiIcon,
  Clock01Icon,
  AiTranslateIcon,
  MaskTheater02Icon,
} from "@hugeicons/core-free-icons";
import { Folder02Icon, FolderExportIcon } from "@/lib/folder-icons";
import { Copy01Icon } from "@/lib/copy-icon";
import { AiSpeechIcon, ChipIcon, FilterHorizontalCircleIcon, MessageCircleIcon, PinSolidIcon, Settings01Icon, TestTubeOutlineIcon, StarPointedIcon, TrashIcon, withNoticeDot, AssistantIcon } from "@/lib/hugeicons-derived";
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
} from "@/components/ui/tooltip";
import { ShortcutKbd } from "@/components/ui/shortcut-kbd";
import { Tooltip as TooltipPrimitive } from "radix-ui";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import {
  hideHolidayRow,
  useHolidayDecor,
  useHolidayRowVisible,
  useHolidaySeason,
  HolidayFireside,
  HolidayLights,
} from "@/features/holiday";
import { ProjectIcon } from "@/lib/project-icon";
import { ArrowRightIcon, GitBranchIcon } from "lucide-react";
import { SortIcon } from "@/lib/sort-icon";
import { ForkIcon } from "@/lib/fork-icon";
import {
  Link,
  type NavigateOptions,
  useNavigate,
  useRouter,
  useRouterState,
} from "@tanstack/react-router";
import {
  archiveChatItem,
  type ChatSleepTarget,
  deleteChatItem,
  renameChatItem,
  type SidebarItem,
  sleepChatItems,
  wakeChatItems,
} from "@/features/chat/hooks/use-chat-sidebar-items";
import {
  formatWakeTime,
  wakeCheckDelay,
  sleepIsOver,
  anyRunGoesOn,
  sleepPresets,
} from "@/features/chat/utils/chat-sleep";
import { ChatSearchDialog } from "@/features/chat/components/chat-search-dialog";
import {
  type ConversationExportFormat,
  canForkChatRow,
  chatExportOptions,
  exportConversationByFormat,
  forkChatRow,
  getSidebarItemThreadIds,
  regenerateChatTitleWithToast,
  sandboxSessionIdsHolding,
} from "@/features/chat/components/chat-row-menu";
import { EditProjectDialog } from "@/features/chat/components/lazy-project-dialogs";
import {
  showForkCreatedToast,
  showForkFailedToast,
} from "@/features/chat/utils/fork-toast";
import { useForkInFlight } from "@/features/chat/utils/fork-in-flight";
import {
  deleteChatProject,
  moveChatItemToProject,
  useChatProjects,
} from "@/features/chat/hooks/use-chat-projects";
import {
  notifyChatHistoryUpdated,
  CHAT_HISTORY_UPDATED_EVENT,
  chatSleepSupported,
  fetchSidebarThreadRows,
  subscribeChatSleepSupport,
} from "@/features/chat/api/chat-api";
import { getActiveChatGenerationRuns } from "@/features/chat/api/chat-generation-api";
import { getResearchThreadState } from "@/features/chat/api/research-api";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { useChatSearchStore } from "@/features/chat/stores/chat-search-store";
import {
  useSidebarRowPages,
  fetchSidebarRowPage,
  readAllSidebarRowIds,
  readAllSidebarRows,
  type SidebarRowPages,
  type SidebarRowSlot,
} from "@/features/chat/hooks/use-sidebar-row-pages";
import {
  sidebarRowQuery,
  holdRowsPastLoadedChats,
  mergeManualOrderTail,
  settledManualOrder,
  SIDEBAR_PAGE_SIZE,
} from "@/features/chat/utils/sidebar-row-query";
import { usePinnedChatsStore } from "@/features/chat/stores/pinned-chats-store";
import { usePinnedProjectsStore } from "@/features/chat/stores/pinned-projects-store";
import {
  rangeBetween,
  toggleSelected,
} from "@/features/chat/utils/row-selection";
import { useChatPreferencesStore } from "@/features/chat/stores/chat-preferences-store";
import { usePromptQueueUI } from "@/features/chat/stores/prompt-queue-ui-store";
import {
  useSidebarOrganizationStore,
  applyManualOrder,
  customSectionUpdatedSortChoice,
  discardUndoneSidebarPlacements,
  showsInRecents,
  insertIdAt,
  moveIdBy,
  placeIdAt,
  projectOrderScope,
  PINNED_ORDER_SCOPE,
  PINNED_PROJECT_ORDER_SCOPE,
  PROJECT_ORDER_SCOPE,
  RECENTS_ORDER_SCOPE,
  customSectionScope,
  customSectionIdOf,
  PROJECTS_SECTION_KEY,
  PINNED_SECTION_KEY,
  resolveSectionOrder,
  type SidebarChatSort,
  type SidebarCustomSection,
  type SidebarOrganizeBy,
  type SidebarProjectSort,
} from "@/features/chat/stores/sidebar-organization-store";
import { useSidebarCollapseStore } from "@/features/chat/stores/sidebar-collapse-store";
import type { ProjectRecord } from "@/features/chat/types";
import {
  type ChatNavigationState,
  adjacentChatItem,
  countUnreadRows,
  nextAttentionChatItem,
  openChatItemById,
  recentChatItemAtSlot,
  useChatNavigationStore,
} from "@/features/chat/stores/chat-navigation-store";
import { SectionNameDialog } from "@/features/chat/components/section-name-dialog";
import { removeCustomSectionWithUndo } from "@/features/chat/stores/remove-custom-section";
import {
  sectionKeyLanding,
  useSectionDrag,
} from "@/features/chat/hooks/use-section-drag";
import { prefetchChatPage } from "@/features/chat/load-chat-page";
import { clearAllChatsWithToast } from "@/features/chat/utils/clear-all-chats-toast";
import {
  imeOwnsInputKeydown,
  inputImeHandlers,
  newInputImeState,
  resetInputIme,
} from "@/features/chat/utils/composer-preferences";
import { sandboxSessionIdFor } from "@/components/assistant-ui/sandbox-files";
import { NewProjectDialog } from "@/features/chat/components/lazy-project-dialogs";
import {
  sidebarNavRowPinned,
  useAppearanceCustomStore,
  prefersReducedMotion,
} from "@/features/settings/stores/appearance-custom-store";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { useVoiceSettingsStore } from "@/features/settings/stores/voice-settings-store";
import {
  isSurfaceBackgrounded,
  surfaceElements,
  useShortcutLabel,
  useShortcut,
} from "@/features/settings/hooks/use-shortcut";
import { Shortcut } from "@/features/settings/components/shortcut";
import type { ShortcutId } from "@/features/settings/lib/keyboard-shortcuts";
import { FullInstallDialog } from "@/features/settings/components/full-install-dialog";
import type {
  SidebarNavItemId,
  SidebarNavItemPref,
} from "@/features/settings";
import { useEffectiveProfile, UserAvatar } from "@/features/profile";
import { placeNavRows, resolveNavRowState } from "@/components/nav-row-state";
import { createNavigationCoalescer } from "@/components/sidebar-navigation";
import { fetchDeviceType, usePlatformStore } from "@/config/env";
import { videoNavHint } from "@/config/hardware-verdict";
import {
  AUTH_SESSION_ENDING_EVENT,
  clearAuthTokens,
  fetchAuthStatus,
  logout,
  markDesktopSignedOut,
  useIsAccountOwner,
} from "@/features/auth";
import { TOUR_OPEN_EVENT, getTourId, useTourAvailable } from "@/features/tour";
import {
  deleteTrainingRun,
  renameTrainingRun,
} from "@/features/training/api/history-api";
import {
  emitTrainingRunDeleted,
  emitTrainingRunUpdated,
} from "@/features/training/events";
import { getTrainingRunDisplayTitle } from "@/features/training/lib/run-display";
import {
  isTrainingStartPending,
  useTrainingRuntimeStore,
} from "@/features/training/stores/training-runtime-store";
import { removeTrainingUnloadGuard } from "@/features/training/hooks/use-training-unload-guard";
import { useDuplicateTrainingRun } from "@/features/training/hooks/use-duplicate-training-run";
import { useTrainingCompletionWatch } from "@/features/training/hooks/use-training-completion-watch";
import { useTrainingHistorySidebarItems } from "@/features/training/hooks/use-training-history-sidebar";
import type { TrainingRunSummary } from "@/features/training";
import { useExportRuntimeStore } from "@/features/export";
import {
  Fragment,
  Suspense,
  lazy,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
  type ComponentProps,
  type ComponentType,
  type ReactElement,
  type ReactNode,
} from "react";
import { toast } from "@/lib/toast";
import { newChatAsDefaultAssistant } from "@/lib/default-assistant";
import {
  folderRingKey,
  sectionRingKey,
  SIDEBAR_TAIL_SCOPE,
  type SidebarDragItem,
  type SidebarDropContext,
  type SidebarDropEffects,
  type SidebarDropPlace,
  type SidebarDropPlan,
  type SidebarSection,
} from "@/features/chat/lib/sidebar-drag";
import {
  DROP_CUE_CLASS,
  useSidebarDrag,
} from "@/features/chat/hooks/use-sidebar-drag";
import { ShutdownDialog } from "@/components/shutdown-dialog";
import { useActiveChatMenuStore } from "@/features/chat/stores/active-chat-menu-store";
import {
  chatFolderSessionId,
  OpenChatFolderItem,
  UploadToChatFolderItem,
} from "@/features/chat/components/open-chat-folder-item";
import { useChatFavoritesStore } from "@/features/library/chats/favorites-store";
import { isDownloadCancelled } from "@/lib/native-files";
import { useChatRowActionsStore } from "@/features/chat/stores/chat-row-actions-store";
import { PinnedPageRow, usePinnedPages } from "@/features/browser/pinned-page-row";
import type { PinnedPage } from "@/features/browser/pinned-pages-store";
import { useUnseenScheduledRuns } from "@/features/scheduled-tasks";
import { translate, useLocale, useT, type TranslationKey } from "@/i18n";
import { Tick02Icon } from "@/lib/tick-icon";

// Lazy: the scheduled tasks module loads with /tasks.
const TaskDialog = lazy(() =>
  import("@/features/scheduled-tasks/task-dialog").then((m) => ({ default: m.TaskDialog })),
);
const SleepUntilDialog = lazy(() =>
  import("@/features/chat/components/sleep-until-dialog").then((m) => ({ default: m.SleepUntilDialog })),
);

// Lazy: keeps the mark (and its chat-index load) off the sidebar's first paint.
const CharacterChatMark = lazy(() =>
  import("@/features/characters/sidebar-mark").then((m) => ({ default: m.CharacterChatMark })),
);

const RECENT_SLOT_NUMBERS = [1, 2, 3, 4, 5, 6] as const;

const NAV_TAG =
  "shrink-0 rounded-full bg-control-accent/10 px-2 py-1 text-ui-10 leading-none font-semibold text-control-accent";

const SETTINGS_TAB_MENU_ITEMS: Record<
  "profile" | "appearance" | "resources" | "chat" | "connections",
  { icon: typeof ZapIcon; labelKey: TranslationKey }
> = {
  profile: { icon: UserCircleIcon, labelKey: "settings.tabs.profile" },
  appearance: { icon: BrushCleaningIcon, labelKey: "settings.tabs.appearance" },
  resources: { icon: ChipIcon, labelKey: "settings.tabs.resources" },
  chat: { icon: MessageCircleIcon, labelKey: "settings.tabs.chat" },
  connections: { icon: CloudIcon, labelKey: "settings.tabs.connections" },
};

type NavRowDef = {
  icon: typeof ZapIcon;
  label: string;
  active: boolean;
  disabled?: boolean;
  tooltip?: string;
  spinner?: boolean;
  // Capability not yet measured: rendered with a spinner, neither enabled nor greyed.
  pending?: boolean;
  pendingTooltip?: string;
  description?: string;
  // Greyed out but clickable: Train on an upgradable Chat only install opens the full install dialog.
  dimmed?: boolean;
  tooltipAction?: { label: string; onClick: () => void };
  badge?: string;
  // Something new behind the row; its icon carries the dot, and More repeats it while unpinned.
  dot?: boolean;
  // A "+" that makes a new one of the row's things, offered in More when the row is unpinned.
  newAction?: { label: string; run: () => void };
  to?: ComponentProps<typeof Link>["to"];
  onClick: () => void;
  onIntent?: () => void;
  className?: string;
  children?: ReactNode;
};

const CLOCK_NOTICE_ICON = withNoticeDot(Clock01Icon);

// row kebab with centred dots: Hugeicons draws them half a unit low.
const MoreVerticalCenteredIcon = MoreVerticalIcon.map(([tag, attrs]) => [
  tag,
  { ...attrs, transform: "translate(0 -0.5)" },
]) as unknown as IconSvgElement;

// The header ellipsis has the same half-unit vertical offset as the row kebab.
const MoreHorizontalCenteredIcon = MoreHorizontalIcon.map(([tag, attrs]) => [
  tag,
  { ...attrs, transform: "translate(0 -0.5)" },
]) as unknown as IconSvgElement;

const PROJECT_CHAT_LIMIT = 4;
const SIDEBAR_PROJECT_LIMIT = 5;
const RECENTS_PAGE_SIZE = SIDEBAR_PAGE_SIZE;

// shared radio items tick on the right; these read as settings, so tick first.
// sidebar and account menu padding precedes UI scaling; rows keep 2px margins and submenu gaps.
const SIDEBAR_MENU_PAD_X = 8;
const SIDEBAR_MENU_PAD_Y = 6;
const MENU_ROW_MARGIN_PX = 2;
// account padding combines px-2.5 with its 1px transparent border.
const ACCOUNT_MENU_PAD_X = 11;
const SUBMENU_GAP_PX = 6;

// read the browser platform, not the host; macOS uses cmd because ctrl-click opens a context menu.
const SELECT_WITH_META =
  typeof navigator !== "undefined" &&
  /mac/i.test(navigator.platform || navigator.userAgent);

// Insertion line drawn inside the row, since a collapsible's overflow clips it; a border, since
// border widths snap to whole device pixels, keeps one thickness at any zoom. DROP_CUE_CLASS
// redraws each cue's border above the carried row's copy, which covers the spot.
const DROP_CUE_BASE = `${DROP_CUE_CLASS} before:pointer-events-none before:absolute before:inset-x-2 before:z-10 before:h-0 before:border-t-[1.5px] before:border-foreground before:content-['']`;
const DROP_CUE_TOP = `${DROP_CUE_BASE} before:top-0`;
// bottom-px: on the last row, DROP_ROW_HIT's extra pixel is clipped by the list.
const DROP_CUE_BOTTOM = `${DROP_CUE_BASE} before:bottom-px`;
const DROP_CUE_IN_FOLDER = "before:left-[calc(39px*var(--ui-space-scale,1))]";
// A row dropped onto a folder or section joins it, so the whole target is tinted and outlined,
// with the same border as the line. Kept inside the box for the same clipping reason.
const DROP_INTO_CUE = `${DROP_CUE_CLASS} before:pointer-events-none before:absolute before:inset-x-1 before:inset-y-0 before:rounded-2xl before:bg-wash-8 before:border-[1.5px] before:border-foreground before:content-['']`;
// "Move to": the whole submenu stays inside the window, and each group's list scrolls past about
// seven rows, the next one half showing, so a long list of projects keeps the Sections group, and
// each group's Remove, in reach. No scrollbar: it would take its width out of the rows' right
// padding and leave the hover pill off centre.
const MOVE_TO_MENU =
  "max-h-[var(--radix-dropdown-menu-content-available-height,var(--radix-context-menu-content-available-height))] overflow-y-auto";
// -my-0.5 cancels the doubled 2px row margin at the scroller's ends.
const MOVE_TO_LIST =
  "no-scrollbar -my-0.5 max-h-[calc(260px*var(--ui-space-scale,1))] overflow-y-auto overscroll-contain";
const MOVE_TO_PROJECT_MAX = 12;
// Folder rows match their hover pill.
const DROP_INTO_ROW_CUE = `${DROP_CUE_CLASS} before:pointer-events-none before:absolute before:inset-x-0 before:top-0 before:bottom-px before:rounded-full before:bg-wash-8 before:border-[1.5px] before:border-foreground before:content-['']`;
/** Reports while it is mounted, so a folder row ProgressiveRows has not drawn reads nothing. */
function MountedFolder({
  id,
  onChange,
}: {
  id: string;
  onChange: (id: string, mounted: boolean) => void;
}) {
  useEffect(() => {
    onChange(id, true);
    return () => onChange(id, false);
  }, [id, onChange]);
  return null;
}

/** Chats per project, newest first. */
function groupChatsByProject(items: readonly SidebarItem[]): Map<string, SidebarItem[]> {
  const map = new Map<string, SidebarItem[]>();
  for (const item of items) {
    if (!item.projectId) continue;
    const list = map.get(item.projectId);
    if (list) list.push(item);
    else map.set(item.projectId, [item]);
  }
  for (const list of map.values()) list.sort((a, b) => b.updatedAt - a.updatedAt);
  return map;
}

// The menu keeps a 1px gap between rows. A pointer resting on that gap would hit the section
// instead, which answers with its last slot, so each row's box reaches over the gap below it.
const DROP_ROW_HIT = "pb-px -mb-px";
/** Snapshot order from the drop, unless the list was reordered meanwhile. */
function landedOrder(
  order: SidebarDropEffects["orders"][number],
  before: string[] | undefined,
): string[] {
  const current = useSidebarOrganizationStore.getState().manualOrder[order.scope];
  if (!order.place || !current || current === before) return order.ids;
  return placeIdAt(current, order.place.id, order.place.targetId, order.place.edge);
}

const DROP_INTO_HEADER_CUE =
  "rounded-full bg-wash-8 outline-solid outline-[length:1.5px] outline-foreground -outline-offset-[1.5px]";

// A reorder switches a sorted list to Manual, or the sort would undo the drop.
type RowSort = {
  value: SidebarChatSort | SidebarProjectSort;
  set: (next: "manual") => void;
};
type ChatListContext = {
  scope: string;
  ids: string[];
  section: SidebarSection;
  folderId?: string;
  blockEnd?: { scope: string; id: string };
  orderIds?: string[];
  sort?: RowSort;
};

type ProjectOrderContext = {
  scope: string;
  orderedIds: string[];
  section: SidebarSection;
  selectionIds?: string[];
  sort?: RowSort;
};

type SectionTarget = {
  chatIds?: string[];
  projectIds?: string[];
  selection?: boolean;
};

// One row of Pinned or a custom section: a folder, chat or pinned page.
type PinnedRow =
  | { kind: "project"; id: string; project: ProjectRecord }
  | { kind: "chat"; id: string; item: SidebarItem }
  | { kind: "page"; id: string; page: PinnedPage };

// One menu definition rendered into both dropdown and context menu, typed by props to keep call-site checks.
interface RowMenuParts {
  Item: ComponentType<{
    children?: ReactNode;
    className?: string;
    disabled?: boolean;
    title?: string;
    variant?: "default" | "destructive";
    onSelect?: (event: Event) => void;
  }>;
  Separator: ComponentType<Record<string, never>>;
  Sub: ComponentType<{ children?: ReactNode }>;
  SubTrigger: ComponentType<{ children?: ReactNode }>;
  SubContent: ComponentType<{
    children?: ReactNode;
    className?: string;
    sideOffset?: number;
    alignOffset?: number;
  }>;
  Label: ComponentType<{ children?: ReactNode }>;
}

const DROPDOWN_ROW_MENU: RowMenuParts = {
  Item: DropdownMenuItem,
  Separator: DropdownMenuSeparator,
  Sub: DropdownMenuSub,
  SubTrigger: DropdownMenuSubTrigger,
  SubContent: DropdownMenuSubContent,
  Label: DropdownMenuLabel,
};

const CONTEXT_ROW_MENU: RowMenuParts = {
  Item: ContextMenuItem,
  Separator: ContextMenuSeparator,
  Sub: ContextMenuSub,
  SubTrigger: ContextMenuSubTrigger,
  SubContent: ContextMenuSubContent,
  Label: ContextMenuLabel,
};

// The kebab shows itself while its menu is open; the quick-action beside it was hover-only, so
// it slid in over the title. The row reserves room for both, so reveal both. Row parts look at
// the actions after them (`:has(~ ...)`), not the row at its descendants: a group-has-* puts the
// style after the :has(), which WebKit re-checks across the whole document on every keystroke.
const REVEAL_WITH_OPEN_MENU_PROJECT_CHAT =
  "[&:has(~.sidebar-row-action[data-state=open])]:opacity-100 [&:has(~.sidebar-row-action[data-state=open])]:pointer-events-auto";
const NO_SLEEPING_CHATS: SidebarItem[] = [];
const SLEEP_RUN_RECHECK_MS = 5_000;
/** The sleeping chats `query` leaves out: archiving a whole list must take them too. */
const readSleepingRows = (query: Parameters<typeof readAllSidebarRows>[0]) =>
  chatSleepSupported()
    ? readAllSidebarRows({ ...query, sleeping: true })
    : Promise.resolve<SidebarItem[]>([]);
const REVEAL_WITH_OPEN_MENU_RECENT =
  "[&:has(~.sidebar-row-action[data-state=open])]:opacity-100 [&:has(~.sidebar-row-action[data-state=open])]:pointer-events-auto";

const CHAT_SORT_OPTIONS: Array<{
  value: SidebarChatSort;
  key: TranslationKey;
}> = [
  { value: "updated", key: "shell.organize.lastUpdated" },
  { value: "manual", key: "shell.organize.manualOrder" },
];
const ORGANIZE_OPTIONS: Array<{
  value: SidebarOrganizeBy;
  key: TranslationKey;
  icon: typeof ZapIcon;
}> = [
  { value: "project", key: "shell.organize.byProject", icon: ProjectIcon },
  { value: "list", key: "shell.organize.inOneList", icon: LeftToRightListBulletIcon },
];

function switchedListSort(
  state: ReturnType<typeof useSidebarOrganizationStore.getState>,
  list: NonNullable<SidebarDropEffects["switchSort"]>,
): SidebarChatSort | SidebarProjectSort | undefined {
  if (list === "pinned") return state.pinnedSort;
  if (list === "projects") return state.projectSort;
  const sectionId = customSectionIdOf(list);
  if (sectionId) {
    return state.customSections.find((section) => section.id === sectionId)?.sort;
  }
  return state.chatSort;
}


function runStatusDotClass(status: TrainingRunSummary["status"]): string {
  switch (status) {
    case "running":
      return "bg-blue-500 animate-pulse";
    case "completed":
      return "bg-emerald-500";
    case "stopped":
      return "bg-amber-500";
    case "error":
      return "bg-red-500";
    default:
      return "bg-muted-foreground";
  }
}

function formatRelativeShort(iso: string): string {
  const then = new Date(iso).getTime();
  if (Number.isNaN(then)) return "";
  const diffMs = Date.now() - then;
  const s = Math.max(0, Math.floor(diffMs / 1000));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m`;
  const h = Math.floor(m / 60);
  if (h < 24) return `${h}h`;
  const d = Math.floor(h / 24);
  return `${d}d`;
}

function preloadSilently(request: Promise<unknown>): void {
  void request.catch(() => undefined);
}

function NavItem({
  icon,
  label,
  active,
  disabled,
  to,
  search,
  onClick,
  children,
  dataTour,
  className,
  spinner,
  waiting,
  tooltip,
  tooltipAction,
  alwaysTooltip,
  onIntent,
  badge,
  overlay,
  flyout,
  testId,
}: {
  icon: typeof ZapIcon;
  label: string;
  active: boolean;
  disabled?: boolean;
  to?: ComponentProps<typeof Link>["to"];
  search?: Record<string, unknown>;
  onClick: () => void;
  children?: ReactNode;
  dataTour?: string;
  className?: string;
  spinner?: boolean;
  // Replaces the spinner with the approval mark; the text is read after the label.
  waiting?: string;
  onIntent?: () => void;
  // Stable hook for UI smokes asserting a row spins rather than greys out.
  testId?: string;
  tooltip?: string;
  tooltipAction?: { label: string; onClick: () => void };
  // Show that tooltip on the expanded row too, not just the collapsed rail where it
  // stands in for the hidden label.
  alwaysTooltip?: boolean;
  badge?: string;
  overlay?: ReactNode;
  // Wraps the row in a hover flyout that names it, so the label tooltip is dropped.
  flyout?: (row: ReactNode) => ReactNode;
}) {
  const rowTooltip =
    tooltip && tooltipAction
      ? {
          className: "tooltip-compact",
          children: (
            <div className="flex flex-col items-start gap-1.5">
              <span>{tooltip}</span>
              <Button size="xs" onClick={tooltipAction.onClick}>
                {tooltipAction.label}
              </Button>
            </div>
          ),
        }
      : (tooltip ?? label);
  const navButtonClassName =
    "sidebar-nav-btn h-[calc(33px*var(--ui-space-scale,1))] rounded-full gap-[calc(8.5px*var(--ui-space-scale,1))] pl-3 pr-2.5 font-medium group-data-[collapsible=icon]:!p-0 group-data-[collapsible=icon]:!size-[calc(28px*var(--ui-space-scale,1))] group-data-[collapsible=icon]:my-[calc(2.5px*var(--ui-space-scale,1))] group-data-[collapsible=icon]:mx-auto";
  const buttonContent = (
    <>
      <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-icon! shrink-0 translate-x-0.5 group-data-[collapsible=icon]:translate-x-0 group-hover/menu-button:animate-icon-pop" />
      <span className="text-ui-14p5 leading-ui-19 tracking-nav">{label}</span>
      {badge && (
        <span className={cn(NAV_TAG, "group-data-[collapsible=icon]:hidden")}>{badge}</span>
      )}
      {waiting ? (
        <>
          <span className="sr-only"> {waiting}</span>
          <ApprovalMark className="ml-auto mr-1.5 size-3.5 group-data-[collapsible=icon]:hidden" />
        </>
      ) : (
        spinner && (
          // mr-1.5 plus the row's pr-2.5 makes 16px, matching the chat row spinner column.
          <Spinner className="ml-auto mr-1.5 size-3.5 shrink-0 text-muted-foreground group-data-[collapsible=icon]:hidden" />
        )
      )}
    </>
  );
  const row = (
    <div className="relative">
      {to && !disabled ? (
        <SidebarMenuButton
          asChild
          tooltip={flyout ? undefined : rowTooltip}
          interactiveTooltip={Boolean(tooltip && tooltipAction)}
          alwaysTooltip={alwaysTooltip && Boolean(tooltip)}
          onPointerEnter={onIntent}
          onFocus={onIntent}
          isActive={active}
          data-tour={dataTour}
          data-testid={testId}
          data-spinner={spinner && !waiting ? "true" : undefined}
          className={navButtonClassName}
        >
          <Link
            to={to}
            search={search as ComponentProps<typeof Link>["search"]}
            onClick={(event) => {
              // Let middle-click, modifier-click, and non-primary clicks open a new tab natively.
              if (
                event.metaKey ||
                event.ctrlKey ||
                event.shiftKey ||
                event.altKey ||
                event.button !== 0
              ) {
                return;
              }
              event.preventDefault();
              onClick();
            }}
          >
            {buttonContent}
          </Link>
        </SidebarMenuButton>
      ) : (
        <SidebarMenuButton
          tooltip={flyout ? undefined : rowTooltip}
          interactiveTooltip={Boolean(tooltip && tooltipAction)}
          alwaysTooltip={alwaysTooltip && Boolean(tooltip)}
          disabled={disabled}
          onClick={onClick}
          onPointerEnter={disabled ? undefined : onIntent}
          onFocus={disabled ? undefined : onIntent}
          isActive={active}
          data-tour={dataTour}
          data-testid={testId}
          data-spinner={spinner && !waiting ? "true" : undefined}
          className={navButtonClassName}
        >
          {buttonContent}
        </SidebarMenuButton>
      )}
      {waiting ? (
        <ApprovalMark
          testId="nav-approval"
          className="pointer-events-none absolute right-1 top-1 hidden size-2.5 group-data-[collapsible=icon]:block"
        />
      ) : (
        spinner && (
          <Spinner className="pointer-events-none absolute right-1 top-1 hidden size-2.5 text-muted-foreground group-data-[collapsible=icon]:block" />
        )
      )}
      {overlay}
    </div>
  );
  return (
    <SidebarMenuItem className={className}>
      {flyout ? flyout(row) : row}
      {children}
    </SidebarMenuItem>
  );
}

/** The spinner's stand-in while a run waits on Allow / Deny. Its shape, not only its colour, tells it from
 *  the unread dot (amber-accent themes, colour-blind users); static, since motion means working. */
function ApprovalMark({ className, testId }: { className: string; testId?: string }) {
  return (
    <svg
      viewBox="0 0 14 14"
      aria-hidden="true"
      data-testid={testId}
      className={cn("shrink-0", className)}
    >
      <circle cx="7" cy="7" r="7" className="fill-amber-700 dark:fill-amber-400" />
      <path
        d="M7 3.6v4.1"
        strokeWidth="1.8"
        strokeLinecap="round"
        className="stroke-white dark:stroke-neutral-900"
      />
      <circle cx="7" cy="10.3" r="1" className="fill-white dark:fill-neutral-900" />
    </svg>
  );
}

const WORKFLOW_UNAVAILABLE = "The loaded model cannot do this";

// Re-read cadences for the hardware verdict below. An unmeasured verdict holds Train and Video on
// a spinner, so it is re-read sooner than the background MLX self-heal check. A re-read outstanding
// longer than the stall window is given up on rather than latching the poll off.
const SELECTION_ACTION_GRACE_MS = 750;
const SIDEBAR_SELECTOR = SIDEBAR_SURFACE;
const VERDICT_UNKNOWN_POLL_MS = 3000;
const SELF_HEAL_POLL_MS = 15000;
const VERDICT_POLL_STALL_MS = 30000;
// The backend reclassifies a host without a restart on a 60s TTL: attach an eGPU to a
// CPU-torch machine and no_gpu becomes torch_cpu_build. Nothing else re-reads the verdict.
// Matched to that TTL, since polling faster than the answer can change is pure traffic.
const INVENTORY_POLL_MS = 60000;
// The health path reads those snapshots non-blocking: the first read past expiry SCHEDULES the
// refresh and returns the stale entry. On the TTL alone the read that triggers the refresh is a
// whole interval from the read that consumes it, leaving an attached eGPU invisible for close to
// two minutes. One short follow-up read collects it instead.
const INVENTORY_FOLLOW_UP_MS = 4000;
// The verdicts the inventory can still move. Everything else describes something a probe
// cannot change (an Intel Mac stays an Intel Mac).
const INVENTORY_SENSITIVE_REASONS = new Set([
  "no_gpu",
  "torch_cpu_build",
  "torch_cuda_unavailable",
  // detection_failed can still become torch_cpu_build etc. once the probe recovers; keep re-reading.
  "detection_failed",
]);

function WorkflowChoice({
  tab,
  active,
  enabled,
  onSelect,
}: {
  tab: { icon: IconSvgElement; label: string };
  active: boolean;
  enabled: boolean;
  onSelect: () => void;
}) {
  return (
    <button
      type="button"
      disabled={!enabled}
      title={enabled ? undefined : WORKFLOW_UNAVAILABLE}
      onClick={onSelect}
      className={cn(
        "flex h-[calc(29px*var(--ui-space-scale,1))] w-full items-center gap-2 rounded-full pl-3 pr-2.5 text-left font-medium text-nav-fg transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
        active ? "bg-sidebar-accent" : "hover:bg-sidebar-accent/60",
        !enabled && "opacity-40 hover:bg-transparent",
      )}
    >
      <HugeiconsIcon
        icon={tab.icon}
        strokeWidth={1.75}
        className="size-4 shrink-0"
      />
      <span className="min-w-0 flex-1 truncate text-ui-13 tracking-nav">
        {tab.label}
      </span>
    </button>
  );
}

// Spelled out per media so Tailwind sees each group name.
const IMAGES_DISCLOSURE_REVEAL =
  "group-hover/images-item:opacity-100 group-hover/images-item:pointer-events-auto";
const AUDIO_DISCLOSURE_REVEAL =
  "group-hover/audio-item:opacity-100 group-hover/audio-item:pointer-events-auto";

function MediaNavDisclosure({
  expanded,
  setExpanded,
  revealClassName,
}: {
  expanded: boolean;
  setExpanded: (expanded: boolean) => void;
  revealClassName: string;
}) {
  return (
    <button
      type="button"
      aria-label={expanded ? "Hide workflows" : "Show workflows"}
      aria-expanded={expanded}
      onClick={(e) => {
        e.stopPropagation();
        setExpanded(!expanded);
      }}
      className={cn(
        "sidebar-row-action",
        revealClassName,
        "focus-visible:opacity-100 focus-visible:pointer-events-auto",
        expanded && "is-disclosure-open",
      )}
    >
      <span className="sidebar-row-action-glyph">
        <HugeiconsIcon
          icon={ChevronDownStandardIcon}
          className={cn(
            "size-3.5 transition-transform duration-200",
            !expanded && "-rotate-90",
          )}
        />
      </span>
    </button>
  );
}

function MediaWorkflowList<Id extends string>({
  tabs,
  current,
  enabled,
  listed,
  onPick,
}: {
  tabs: ReadonlyArray<{ id: Id; icon: IconSvgElement; label: string }>;
  current: Id | null;
  enabled: (id: Id) => boolean;
  listed: boolean;
  onPick: (id: Id) => void;
}) {
  if (!listed) return null;
  return (
    <div className="mt-0.5 flex flex-col gap-px pl-5">
      {tabs.map((tab) => (
        <WorkflowChoice
          key={tab.id}
          tab={tab}
          active={current === tab.id}
          enabled={enabled(tab.id)}
          onSelect={() => onPick(tab.id)}
        />
      ))}
    </div>
  );
}

function ImagesNavDisclosure() {
  const expanded = useImageWorkflowStore((s) => s.navExpanded);
  const setExpanded = useImageWorkflowStore((s) => s.setNavExpanded);
  return (
    <MediaNavDisclosure
      expanded={expanded}
      setExpanded={setExpanded}
      revealClassName={IMAGES_DISCLOSURE_REVEAL}
    />
  );
}

function ImagesWorkflowList({
  active,
  collapsed,
  onPick,
}: {
  active: boolean;
  collapsed: boolean;
  onPick: (id: WorkflowId) => void;
}) {
  const workflow = useImageWorkflowStore((s) => s.workflow);
  const supported = useImageWorkflowStore((s) => s.supported);
  const pageMode = useImageWorkflowStore((s) => s.pageMode);
  const expanded = useImageWorkflowStore((s) => s.navExpanded);
  const current = active && pageMode === "create" ? workflow : null;
  return (
    <MediaWorkflowList
      tabs={WORKFLOW_TABS}
      current={current}
      enabled={(id) => isWorkflowEnabled(id, supported)}
      listed={!collapsed && (active ? pageMode !== "train" : expanded)}
      onPick={onPick}
    />
  );
}

function AudioNavDisclosure() {
  const expanded = useAudioWorkspaceStore((s) => s.navExpanded);
  const setExpanded = useAudioWorkspaceStore((s) => s.setNavExpanded);
  return (
    <MediaNavDisclosure
      expanded={expanded}
      setExpanded={setExpanded}
      revealClassName={AUDIO_DISCLOSURE_REVEAL}
    />
  );
}

const audioWorkflowAlwaysEnabled = () => true;

function AudioWorkflowList({
  active,
  collapsed,
  onPick,
}: {
  active: boolean;
  collapsed: boolean;
  onPick: (id: AudioWorkflowId) => void;
}) {
  const workflow = useAudioWorkspaceStore((s) => s.workflow);
  const requested = useAudioWorkspaceStore((s) => s.requestedWorkflow);
  const expanded = useAudioWorkspaceStore((s) => s.navExpanded);
  const current = active ? (requested ?? workflow) : null;
  return (
    <MediaWorkflowList
      tabs={AUDIO_WORKFLOWS}
      current={current}
      enabled={audioWorkflowAlwaysEnabled}
      listed={!collapsed && (active || expanded)}
      onPick={onPick}
    />
  );
}

// Hugeicons' three dots, spread 1.5 units and centred vertically (its own sit half a unit low).
const MORE_DOTS_ICON: IconSvgElement = [
  ["circle", { cx: "4.5", cy: "12", r: "1", stroke: "currentColor", strokeWidth: "1.5", key: "0" }],
  ["circle", { cx: "12", cy: "12", r: "1", stroke: "currentColor", strokeWidth: "1.5", key: "1" }],
  ["circle", { cx: "19.5", cy: "12", r: "1", stroke: "currentColor", strokeWidth: "1.5", key: "2" }],
];
const MORE_DOTS_NOTICE_ICON = withNoticeDot(MORE_DOTS_ICON);

function MoreItemDescription({
  description,
  hint,
  side,
  children,
}: {
  description?: string;
  hint?: string;
  side: "left" | "right";
  children: ReactElement;
}) {
  if (!description || hint) return children;
  return (
    <Tooltip>
      <TooltipPrimitive.Trigger asChild>{children}</TooltipPrimitive.Trigger>
      <TooltipContent side={side} sideOffset={8} className="tooltip-compact">
        {description}
      </TooltipContent>
    </Tooltip>
  );
}

function MoreMenuItem({
  icon,
  label,
  active,
  disabled,
  dimmed,
  tooltip,
  description,
  badge,
  spinner,
  newAction,
  onSelect,
  onIntent,
}: {
  icon: typeof ZapIcon;
  label: string;
  active: boolean;
  disabled?: boolean;
  dimmed?: boolean;
  tooltip?: string;
  description?: string;
  badge?: string;
  spinner?: boolean;
  newAction?: NavRowDef["newAction"];
  onSelect: () => void;
  onIntent?: () => void;
}) {
  return (
    <MoreItemDescription description={description} hint={tooltip} side="right">
    <DropdownMenuItem
      disabled={disabled}
      // keep the tooltip while capability measurement leaves the row enabled.
      title={tooltip}
      onSelect={onSelect}
      onPointerEnter={disabled ? undefined : onIntent}
      onFocus={disabled ? undefined : onIntent}
      className={cn("group/more-item", active && "bg-accent/60", dimmed && "opacity-50")}
    >
      <HugeiconsIcon icon={icon} strokeWidth={1.75} />
      <span className={cn("min-w-0 truncate", !badge && "flex-1")}>{label}</span>
      {badge && <span className={cn(NAV_TAG, "mr-auto")}>{badge}</span>}
      {spinner && <Spinner className="size-3.5 shrink-0 text-muted-foreground" />}
      {newAction && (
        <button
          type="button"
          aria-label={newAction.label}
          title={newAction.label}
          // The item selects on click and pointer-up; the plus is its own action, not the row's.
          onPointerDown={(event) => event.stopPropagation()}
          onPointerUp={(event) => event.stopPropagation()}
          onClick={(event) => {
            event.preventDefault();
            event.stopPropagation();
            newAction.run();
          }}
          className="-my-1 -mr-1 ml-auto flex size-6 shrink-0 cursor-pointer items-center justify-center rounded-full text-muted-foreground opacity-0 transition-opacity hover:bg-[rgb(0_0_0_/_calc(0.06*var(--contrast-wash-gain,1)))] hover:text-foreground group-hover/more-item:opacity-100 group-data-[highlighted]/more-item:opacity-100 focus-visible:opacity-100 dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] [@media(pointer:coarse)]:opacity-100"
        >
          <HugeiconsIcon icon={PlusSignIcon} strokeWidth={1.75} className="size-4" />
        </button>
      )}
    </DropdownMenuItem>
    </MoreItemDescription>
  );
}

type MediaMoreSubmenuProps<Id extends string> = {
  icon: typeof ZapIcon;
  label: string;
  active: boolean;
  disabled?: boolean;
  tooltip?: string;
  description?: string;
  badge?: string;
  spinner?: boolean;
  onIntent?: () => void;
  onOpen: () => void;
  onPick: (id: Id) => void;
  contentProps: ComponentProps<typeof DropdownMenuSubContent>;
};

function MediaMoreSubmenu<Id extends string>({
  icon,
  label,
  active,
  disabled,
  tooltip,
  description,
  badge,
  spinner,
  onIntent,
  onOpen,
  onPick,
  contentProps,
  tabs,
  current,
  enabled,
}: MediaMoreSubmenuProps<Id> & {
  tabs: ReadonlyArray<{ id: Id; icon: IconSvgElement; label: string }>;
  current: Id | null;
  enabled: (id: Id) => boolean;
}) {
  return (
    <DropdownMenuSub>
      {/* Left: the workflow submenu opens to the right. */}
      <MoreItemDescription description={description} hint={tooltip} side="left">
      <DropdownMenuSubTrigger
        disabled={disabled}
        title={tooltip}
        onPointerEnter={disabled ? undefined : onIntent}
        onFocus={disabled ? undefined : onIntent}
        // click opens the page; hover or keyboard opens its workflows.
        onClick={(event) => {
          if (disabled) return;
          event.preventDefault();
          onOpen();
        }}
        className={cn("gap-2.5", active && "bg-accent/60")}
      >
        <HugeiconsIcon icon={icon} strokeWidth={1.75} />
        <span className="min-w-0 flex-1 truncate">{label}</span>
        {badge && <span className={NAV_TAG}>{badge}</span>}
        {spinner && (
          <Spinner className="size-3.5 shrink-0 text-muted-foreground" />
        )}
      </DropdownMenuSubTrigger>
      </MoreItemDescription>
      <DropdownMenuSubContent {...contentProps} className="sidebar-more-menu w-44 p-1">
        {tabs.map((tab) => (
          <DropdownMenuItem
            key={tab.id}
            disabled={!enabled(tab.id)}
            title={enabled(tab.id) ? undefined : WORKFLOW_UNAVAILABLE}
            onSelect={() => onPick(tab.id)}
            className={cn(current === tab.id && "bg-accent/60")}
          >
            <HugeiconsIcon icon={tab.icon} strokeWidth={1.75} />
            <span className="min-w-0 flex-1 truncate">{tab.label}</span>
          </DropdownMenuItem>
        ))}
      </DropdownMenuSubContent>
    </DropdownMenuSub>
  );
}

function ImagesMoreSubmenu(props: MediaMoreSubmenuProps<WorkflowId>) {
  const workflow = useImageWorkflowStore((s) => s.workflow);
  const supported = useImageWorkflowStore((s) => s.supported);
  const pageMode = useImageWorkflowStore((s) => s.pageMode);
  const current = props.active && pageMode === "create" ? workflow : null;
  return (
    <MediaMoreSubmenu
      {...props}
      tabs={WORKFLOW_TABS}
      current={current}
      enabled={(id) => isWorkflowEnabled(id, supported)}
    />
  );
}

function AudioMoreSubmenu(props: MediaMoreSubmenuProps<AudioWorkflowId>) {
  const workflow = useAudioWorkspaceStore((s) => s.workflow);
  const requested = useAudioWorkspaceStore((s) => s.requestedWorkflow);
  const current = props.active ? (requested ?? workflow) : null;
  return (
    <MediaMoreSubmenu
      {...props}
      tabs={AUDIO_WORKFLOWS}
      current={current}
      enabled={audioWorkflowAlwaysEnabled}
    />
  );
}

/** The collapsed rail hides the Images / Audio workflow rows, so the icon opens them as a flyout. */
function MediaRailFlyout<Id extends string>({
  label,
  tabs,
  current,
  enabled,
  onPick,
  children,
}: {
  label: string;
  tabs: ReadonlyArray<{ id: Id; icon: IconSvgElement; label: string }>;
  current: Id | null;
  enabled: (id: Id) => boolean;
  onPick: (id: Id) => void;
  children: ReactNode;
}) {
  const rowRef = useRef<HTMLDivElement | null>(null);
  const contentRef = useRef<HTMLDivElement | null>(null);
  const hover = useHoverFlyout(NAV_FLYOUT_INTENT, contentRef);
  const { dismiss } = hover;
  const [keyboardOpen, setKeyboardOpen] = useState(false);
  const open = hover.open || keyboardOpen;
  // Read on close, after the state above has already been cleared.
  const returnFocus = useRef(false);
  const setOpen = useCallback(
    (next: boolean) => {
      dismiss();
      if (!next) setKeyboardOpen(false);
    },
    [dismiss],
  );
  const insideRow = (target: EventTarget | null) =>
    target instanceof Node && Boolean(rowRef.current?.contains(target));
  // Radix forwards onOpenAutoFocus at runtime but omits it from DropdownMenuContent's types.
  const focusProps = {
    onOpenAutoFocus: (event: Event) => {
      // A hover preview must not pull focus off whatever the user is typing in.
      if (!keyboardOpen) event.preventDefault();
    },
  } as Record<string, unknown>;
  return (
    <DropdownMenu open={open} onOpenChange={setOpen} modal={false}>
      <div
        ref={rowRef}
        className="relative"
        {...hover.trigger}
        onKeyDown={(event) => {
          if (event.key !== "ArrowRight") return;
          event.preventDefault();
          returnFocus.current = true;
          setKeyboardOpen(true);
          // An open hover preview never mounts again, so its open autofocus will not run.
          if (hover.open) {
            contentRef.current
              ?.querySelector<HTMLElement>('[role="menuitem"]:not([data-disabled])')
              ?.focus({ preventScroll: true });
          }
        }}
      >
        {children}
        {/* Positions the menu over the icon; the icon's button keeps every press. */}
        <DropdownMenuTrigger asChild>
          <span
            aria-hidden
            tabIndex={-1}
            className="pointer-events-none absolute inset-0"
          />
        </DropdownMenuTrigger>
      </div>
      <DropdownMenuContent
        ref={contentRef}
        side="right"
        align="start"
        sideOffset={6}
        className="sidebar-more-menu w-44 p-1"
        {...hover.content}
        {...focusProps}
        // A press elsewhere keeps its own focus; one on the icon keeps the menu open.
        onPointerDownOutside={(event) => {
          if (insideRow(event.target)) event.preventDefault();
          else returnFocus.current = false;
        }}
        onFocusOutside={(event) => {
          if (insideRow(event.target)) event.preventDefault();
          else returnFocus.current = false;
        }}
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          if (!returnFocus.current) return;
          returnFocus.current = false;
          rowRef.current
            ?.querySelector<HTMLElement>('[data-sidebar="menu-button"]')
            ?.focus({ preventScroll: true });
        }}
      >
        <DropdownMenuLabel className="px-2 py-1.5">{label}</DropdownMenuLabel>
        {tabs.map((tab) => (
          <DropdownMenuItem
            key={tab.id}
            disabled={!enabled(tab.id)}
            title={enabled(tab.id) ? undefined : WORKFLOW_UNAVAILABLE}
            onSelect={() => onPick(tab.id)}
            className={cn(current === tab.id && "bg-accent/60")}
          >
            <HugeiconsIcon icon={tab.icon} strokeWidth={1.75} />
            <span className="min-w-0 flex-1 truncate">{tab.label}</span>
          </DropdownMenuItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

type RailFlyoutProps<Id extends string> = {
  label: string;
  active: boolean;
  onPick: (id: Id) => void;
  children: ReactNode;
};

function ImagesRailFlyout(props: RailFlyoutProps<WorkflowId>) {
  const workflow = useImageWorkflowStore((s) => s.workflow);
  const supported = useImageWorkflowStore((s) => s.supported);
  const pageMode = useImageWorkflowStore((s) => s.pageMode);
  const current = props.active && pageMode === "create" ? workflow : null;
  return (
    <MediaRailFlyout
      {...props}
      tabs={WORKFLOW_TABS}
      current={current}
      enabled={(id) => isWorkflowEnabled(id, supported)}
    />
  );
}

function AudioRailFlyout(props: RailFlyoutProps<AudioWorkflowId>) {
  const workflow = useAudioWorkspaceStore((s) => s.workflow);
  const requested = useAudioWorkspaceStore((s) => s.requestedWorkflow);
  const current = props.active ? (requested ?? workflow) : null;
  return (
    <MediaRailFlyout
      {...props}
      tabs={AUDIO_WORKFLOWS}
      current={current}
      enabled={audioWorkflowAlwaysEnabled}
    />
  );
}

const HolidayDialog = lazy(() =>
  import("@/features/holiday/holiday-dialog").then((m) => ({
    default: m.HolidayDialog,
  })),
);

export function AppSidebar() {
  const t = useT();
  const { isDark, toggleTheme, anchorRef } = useAnimatedThemeToggle();
  const sidebarMenu = useAppearanceCustomStore(
    (s) => s.customization.sidebarMenu,
  );
  const sidebarNav = useAppearanceCustomStore(
    (s) => s.customization.sidebarNav,
  );
  const sidebarNavAuto = useAppearanceCustomStore(
    (s) => s.customization.sidebarNavAuto,
  );
  const [usesCustomTitlebar] = useState(shouldUseCustomWindowTitlebar);
  const [usesNativeMacTitlebar] = useState(shouldUseNativeMacWindowTitlebar);
  // From the shortcuts store, not the default, so a rebound action never shows a dead chord.
  const searchShortcutLabel = useShortcutLabel("searchChats");
  const settingsShortcutLabel = useShortcutLabel("openSettings");
  const keyboardShortcutsLabel = useShortcutLabel("openKeyboardShortcuts");
  const isOwner = useIsAccountOwner();
  const holidayPhase = useHolidaySeason();
  const showHolidayRow = useHolidayRowVisible(holidayPhase);
  const { lights: holidayLights } = useHolidayDecor();
  const [holidayOpen, setHolidayOpen] = useState<boolean | null>(null);
  const { pathname, search, href } = useRouterState({
    select: (s) => ({
      pathname: s.location.pathname,
      search: s.location.search as Record<string, string | undefined>,
      // Pathname and search as one string: a dep follows it without a fresh object per render.
      href: s.location.href,
    }),
  });
  // A page can gate its tour behind a capability check, so route alone is not enough.
  const routeTourId = getTourId(pathname);
  const scheduledNotice =
    useUnseenScheduledRuns((state) => state.page) && pathname !== "/tasks";
  const tourAvailable = useTourAvailable(routeTourId);
  const {
    pinned,
    togglePinned,
    isMobile,
    openMobile,
    setOpenMobile,
    state: sidebarState,
  } = useSidebar();
  // On <html>, not a :has() over the thread, which would restyle it on every change.
  const glassFrame = pinned && usesCustomTitlebar;
  useEffect(() => {
    const el = document.documentElement;
    el.toggleAttribute("data-sidebar-glass-frame", glassFrame);
    return () => el.removeAttribute("data-sidebar-glass-frame");
  }, [glassFrame]);
  const navigate = useNavigate();
  const router = useRouter();
  const [rowNavigation] = useState(() =>
    createNavigationCoalescer<NavigateOptions>({
      navigate: (options) => navigate(options),
      currentHref: () => router.latestLocation.href,
      hrefOf: (options) => router.buildLocation(options).href,
      currentEntry: () => router.latestLocation.state.__TSR_key,
      asReplace: (options) => ({ ...options, replace: true }),
    }),
  );
  const navigateFromRow = rowNavigation.go;
  useEffect(
    () =>
      router.subscribe("onResolved", () => rowNavigation.resolved()),
    [router, rowNavigation],
  );
  const imagesPageMode = useImageWorkflowStore((s) => s.pageMode);

  const { status: webUpdate } = useWebUpdateCheck();
  const showUpdateCard = Boolean(webUpdate);
  const updateVersion = webUpdate?.latestVersion ?? null;

  const closeMobileIfOpen = () => {
    if (isMobile) setOpenMobile(false);
  };
  // SidebarProvider outlives navigation and chords register above it, so close on route change.
  useEffect(() => {
    if (isMobile) setOpenMobile(false);
  }, [href, isMobile, setOpenMobile]);

  const chatOnly = usePlatformStore((s) => s.isChatOnly());
  const trainUnavailable = usePlatformStore((s) => s.isTrainUnavailable());
  const chatOnlyReason = usePlatformStore((s) => s.chatOnlyReason);
  const videoCpuOptIn = usePlatformStore((s) => s.videoCpuOptIn);
  const cpuTraining = usePlatformStore((s) => s.cpuTraining);
  const chatOnlyDetail = usePlatformStore((s) => s.chatOnlyDetail);
  const chatOnlyHint = usePlatformStore((s) => s.chatOnlyHint);
  const detectionDeferred = usePlatformStore((s) => s.detectionDeferred);
  // Null off Desktop; an attached terminal-started backend has no Repair action to point at.
  const repair = useTauriRepairController();
  const canRepair = repair !== null && !repair.isExternalServer;
  const fullInstall = useFullInstallUpgrade();
  const [fullInstallOpen, setFullInstallOpen] = useState(false);
  // Until /api/health answers, chatOnly is only a browser-platform guess, so Macs blacked out Train
  // and Video on load; gate the rows on a measured verdict and spin until it lands.
  const capabilitiesUnknown = usePlatformStore((s) => s.capabilitiesUnknown());
  const chatOnlyMeasured = chatOnly && !capabilitiesUnknown;
  const trainBlocked = trainUnavailable && !capabilitiesUnknown;
  const trainDisabledHint: string | undefined = !trainBlocked
    ? undefined
    : chatOnlyReason === "mlx_unavailable"
      ? // The gate is all-or-nothing across mlx, mlx-lm and mlx-vlm, and a resolver
        // backtrack leaves a stack that is present but unusable. Naming the package
        // that is missing, too old, or refusing to import is what makes this
        // actionable to someone whose `unsloth studio update` has already run.
        chatOnlyDetail
        ? `Training needs MLX: ${chatOnlyDetail}. Run \`unsloth studio update\` to enable Train.`
        : "Training needs MLX. Run `unsloth studio update` to enable Train."
      : chatOnlyReason === "no_torch"
        ? // `unsloth studio update` keeps no-torch. chatOnlyHint: a Mac the MLX wheels skip.
          chatOnlyHint
          ? chatOnlyHint
          : canRepair
            ? "Training was left out of this install (Chat only). Use Upgrade to full install in Settings to add it."
            : "Training was left out of this install (--no-torch). Reinstall without --no-torch to enable Train."
        : chatOnlyReason === "rosetta"
        ? "Unsloth is running under Rosetta (x86_64 Python). Re-run the installer from a native arm64 terminal to enable training."
        : chatOnlyReason === "intel_mac"
        ? "Training needs Apple Silicon or a GPU. Intel Macs are chat-only."
        : chatOnlyReason === "torch_cpu_build" ||
            chatOnlyReason === "torch_cuda_unavailable"
          ? // The host HAS GPUs; this PyTorch cannot open them. "Get a GPU" is both wrong
            // and unactionable here, so name the installed build and point at the repair.
            // A closed AMD device node is not fixed by a reinstall (#14067).
            chatOnlyHint
            ? `Training cannot use this machine's GPU. ${chatOnlyHint}`
            : chatOnlyDetail
              ? `Training needs a working PyTorch GPU build. This machine's GPUs were detected but PyTorch ${chatOnlyDetail} cannot use them; repair the installation.`
              : "Training needs a working PyTorch GPU build. This machine's GPUs were detected but PyTorch cannot use them; repair the installation."
          : chatOnlyReason === "no_gpu"
            ? // With PyTorch this host trains on CPU; without it there is nothing to train with.
              "Training needs PyTorch, which is not installed. Reinstall without --no-torch to enable Train."
            : undefined;
  // Everything without a hint reaches VideoPage, which answers from the backend's video verdict.
  const videoDisabledHint = videoNavHint(chatOnlyMeasured, chatOnlyReason, videoCpuOptIn, cpuTraining);
  const videoDisabled = videoDisabledHint !== undefined;

  // MLX self-heal or late detection can change the verdict after first health; re-poll.
  useEffect(() => {
    // Deferred detection starts only on demand, so there is no background verdict to poll.
    if (detectionDeferred) return;
    const selfHealSettled =
      !chatOnly || chatOnlyReason !== "mlx_unavailable";
    // And on any platform while the verdict itself is out. fetchDeviceType spends its bounded wait at
    // most once per page load, so a host that detects slower keeps the provisional reply and nothing
    // else re-reads it: the rows above would spin and /studio would hold its loading panel for the rest
    // of the session. This is the only recovery poll in the app, and the sidebar is mounted on every
    // route that gates on the verdict.
    const inventorySensitive =
      chatOnly && INVENTORY_SENSITIVE_REASONS.has(chatOnlyReason ?? "");
    if (selfHealSettled && !capabilitiesUnknown && !inventorySensitive) return;
    let pollingSince = 0;
    // Owner token: an abandoned read's finally must not clear a guard it no longer holds.
    let pollOwner = 0;
    // Cleared on unmount; 0 means none since window.setTimeout never returns 0.
    let followUp = 0;
    const id = window.setInterval(() => {
      // Skip while a re-read is outstanding (slow torch import), bounded so a hung request cannot block.
      if (pollingSince && Date.now() - pollingSince < VERDICT_POLL_STALL_MS) return;
      const owned = ++pollOwner;
      pollingSince = Date.now();
      void fetchDeviceType({ force: true })
        .catch(() => undefined)
        .finally(() => {
          if (owned !== pollOwner) return;
          pollingSince = 0;
          // Only where a background refresh is what we are waiting on. The unknown poll is
          // already fast enough, and the self-heal poll is not waiting on a TTL at all.
          if (!selfHealSettled || capabilitiesUnknown) return;
          if (followUp) window.clearTimeout(followUp);
          followUp = window.setTimeout(() => {
            followUp = 0;
            void fetchDeviceType({ force: true }).catch(() => undefined);
          }, INVENTORY_FOLLOW_UP_MS);
        });
    }, capabilitiesUnknown
      ? VERDICT_UNKNOWN_POLL_MS
      : selfHealSettled
        ? INVENTORY_POLL_MS
        : SELF_HEAL_POLL_MS);
    const stopPolling = () => {
      window.clearInterval(id);
      if (followUp) window.clearTimeout(followUp);
    };
    return () => stopPolling();
  }, [capabilitiesUnknown, chatOnly, chatOnlyReason, detectionDeferred]);

  const [shutdownOpen, setShutdownOpen] = useState(false);

  const isChatRoute = pathname.startsWith("/chat");
  const isStudioRoute = pathname === "/studio" || pathname.startsWith("/studio/");
  const collapsedKeys = useSidebarCollapseStore((state) => state.collapsedKeys);
  const setSidebarOpen = useSidebarCollapseStore((state) => state.setOpen);
  const chatOpen = !collapsedKeys.includes("recents");
  const setChatOpen = (open: boolean) => setSidebarOpen("recents", open);
  const [sleepingOpen, setSleepingOpen] = useState(false);
  const [sleepDialogItems, setSleepDialogItems] = useState<SidebarItem[] | null>();
  const sleepSupported = useSyncExternalStore(subscribeChatSleepSupport, chatSleepSupported);
  const favoriteChatIds = useChatFavoritesStore((state) => state.chatIds);
  const [taskChat, setTaskChat] = useState<SidebarItem | null>(null);
  const locale = useLocale();

  const [morePinnedOpen, setMorePinnedOpen] = useState(false);
  const moreTriggerRef = useRef<HTMLButtonElement | null>(null);
  const moreContentRef = useRef<HTMLDivElement | null>(null);
  const moreHover = useHoverFlyout(NAV_FLYOUT_INTENT, moreContentRef);
  const { dismiss: dismissMoreHover } = moreHover;
  const moreOpen = moreHover.open || morePinnedOpen;
  // A hover preview must not move focus in or out of the composer.
  const moreChosen = useRef(false);
  const setMoreOpen = useCallback(
    (next: boolean) => {
      dismissMoreHover();
      if (next) moreChosen.current = true;
      setMorePinnedOpen(next);
    },
    [dismissMoreHover],
  );
  // Radix forwards onOpenAutoFocus at runtime but omits it from DropdownMenuContent's types.
  const moreContentFocusProps = {
    onOpenAutoFocus: (event: Event) => {
      if (!moreChosen.current) event.preventDefault();
    },
  } as Record<string, unknown>;
  const [moreTooltipOpen, setMoreTooltipOpen] = useState(false);
  const moreFocusReturning = useRef(false);
  const handleMoreTooltipOpenChange = useCallback((next: boolean) => {
    if (!(next && moreFocusReturning.current)) setMoreTooltipOpen(next);
  }, []);
  const runsOpen = !collapsedKeys.includes("runs");
  const setRunsOpen = (open: boolean) => setSidebarOpen("runs", open);

  const scrollRef = useRef<HTMLDivElement | null>(null);
  const [scrolled, setScrolled] = useState(false);
  // Written to the DOM like the rail: state driven by the observer loops (React #185).
  const fadeRef = useRef<HTMLDivElement | null>(null);
  const syncFade = useCallback((el: HTMLDivElement) => {
    const fade = fadeRef.current;
    if (!fade) return;
    const hidden = el.scrollHeight - el.scrollTop - el.clientHeight;
    const visible = String(hidden > parseFloat(getComputedStyle(el).paddingBottom) + 1);
    if (fade.dataset.visible !== visible) fade.dataset.visible = visible;
    // Set on the list, not the sidebar: a :has() there restyles per DOM change.
    if (el.dataset.footerFade !== visible) el.dataset.footerFade = visible;
  }, []);
  // The footer mounts after the scroller, so the first measure lands here.
  const attachFade = useCallback(
    (node: HTMLDivElement | null) => {
      fadeRef.current = node;
      if (node && scrollRef.current) syncFade(scrollRef.current);
      else if (!node) delete scrollRef.current?.dataset.footerFade;
    },
    [syncFade],
  );
  // Rail width is 0 where scrollbars overlay or the list fits, else the thin classic rail; outside
  // rows pad by it. Written to the DOM only on change, since state would loop (React #185).
  const railWidthRef = useRef<number | null>(null);
  const measureScrollRail = useCallback((el: HTMLDivElement) => {
    const rail = el.offsetWidth - el.clientWidth;
    if (rail === railWidthRef.current) return;
    railWidthRef.current = rail;
    el.parentElement?.style.setProperty("--sidebar-rail", `${rail}px`);
  }, []);

  // A callback ref, not an effect: the mobile Sheet unmounts it on close, and a breakpoint swap
  // replaces it, so an effect on a stable callback never re-runs. Still before paint.
  const railObserverRef = useRef<ResizeObserver | null>(null);
  const sectionObserverRef = useRef<MutationObserver | null>(null);
  const attachScroller = useCallback(
    (el: HTMLDivElement | null) => {
      railObserverRef.current?.disconnect();
      railObserverRef.current = null;
      sectionObserverRef.current?.disconnect();
      sectionObserverRef.current = null;
      scrollRef.current = el;
      // Per node: a new parent has no rail variable yet, and the cache would skip the write.
      railWidthRef.current = null;
      if (!el) return;
      measureScrollRail(el);
      syncFade(el);
      // Watch the box, not renders: Images and project toggles change the row count without
      // rendering, and a scrollbar shrinks the box. Safe here since it writes the DOM, never state.
      const observer = new ResizeObserver(() => {
        measureScrollRail(el);
        syncFade(el);
      });
      observer.observe(el);
      // The sections too, so the fade follows the content height, not just the box.
      for (const section of el.children) observer.observe(section);
      // A removed section must be unobserved or the observer keeps its detached subtree alive.
      const sections = new MutationObserver((records) => {
        for (const record of records) {
          for (const node of record.removedNodes) {
            if (node instanceof Element) observer.unobserve(node);
          }
          for (const node of record.addedNodes) {
            if (node instanceof Element) observer.observe(node);
          }
        }
        syncFade(el);
      });
      sections.observe(el, { childList: true });
      railObserverRef.current = observer;
      sectionObserverRef.current = sections;
    },
    [measureScrollRail, syncFade],
  );

  const syncScrollState = useCallback(
    (el: HTMLDivElement) => {
      const nextScrolled = el.scrollTop > 0;
      setScrolled((prev) => (prev === nextScrolled ? prev : nextScrolled));
      syncFade(el);
    },
    [syncFade],
  );

  const isRecipesRoute = pathname.startsWith("/data-recipes");
  const isExportRoute = pathname === "/export" || pathname.startsWith("/export/");
  // Read up here because the chat lists below only exist when this is off.
  const trainingRecentsRoute = isStudioRoute || isRecipesRoute || isExportRoute;
  const {
    items: runItems,
    hasMore: runsHaveMore,
    loadMore: loadMoreRuns,
  } = useTrainingHistorySidebarItems(
    !trainUnavailable && trainingRecentsRoute,
  );
  const showTrainingRecents =
    !trainUnavailable && trainingRecentsRoute && runItems.length > 0;
  const { displayTitle, avatarDataUrl } = useEffectiveProfile();

  const {
    projects,
    hasLoaded: projectsLoaded,
    isLoading: projectsLoading,
    loadFailed: projectsFailed,
    retryProjects,
  } = useChatProjects();
  const activeProjectId = isChatRoute
    ? ((search.project as string | undefined) ?? null)
    : null;
  const pinnedIds = usePinnedChatsStore((s) => s.pinnedIds);
  const togglePinnedChat = usePinnedChatsStore((s) => s.togglePin);
  const setPinnedChats = usePinnedChatsStore((s) => s.setPinned);
  const unpinChat = usePinnedChatsStore((s) => s.unpin);
  const confirmDeleteChats = useChatPreferencesStore(
    (s) => s.confirmDeleteChats,
  );
  const alwaysDeleteChatFiles = useChatPreferencesStore(
    (s) => s.alwaysDeleteChatFiles,
  );
  const pinnedIdSet = useMemo(() => new Set(pinnedIds), [pinnedIds]);
  const organizeBy = useSidebarOrganizationStore((s) => s.organizeBy);
  const customSections = useSidebarOrganizationStore((s) => s.customSections);
  const sectionByChatId = useSidebarOrganizationStore((s) => s.sectionByChatId);
  const sectionByPageId = useSidebarOrganizationStore((s) => s.sectionByPageId);
  const sectionByProjectId = useSidebarOrganizationStore(
    (s) => s.sectionByProjectId,
  );
  const hiddenSections = useSidebarOrganizationStore((s) => s.hiddenSections);
  const hiddenSectionSet = useMemo(() => new Set(hiddenSections), [hiddenSections]);
  const savedSectionOrder = useSidebarOrganizationStore((s) => s.sectionOrder);
  const orderedSectionKeys = useMemo(
    () => resolveSectionOrder(savedSectionOrder, customSections),
    [savedSectionOrder, customSections],
  );
  const moveSection = useSidebarOrganizationStore((s) => s.moveSection);
  // Pinned, Projects and custom sections drag by their headers. The hook draws the drag itself,
  // so the sidebar re-renders once, on the drop.
  // Radix measures a submenu's sideOffset from its trigger row, which sits inside the menu's side
  // padding, so the offset is that padding plus the gap wanted between the two menus. The
  // submenu is pulled up by its top padding and row margin so its first row meets the trigger.
  const uiSpaceScale = useUiSpaceScale();
  const sidebarSubmenuOffsets = {
    sideOffset: Math.round(SIDEBAR_MENU_PAD_X * uiSpaceScale + SUBMENU_GAP_PX),
    alignOffset: -Math.round(SIDEBAR_MENU_PAD_Y * uiSpaceScale + MENU_ROW_MARGIN_PX),
  };
  const accountSubmenuOffsets = {
    sideOffset: ACCOUNT_MENU_PAD_X + SUBMENU_GAP_PX,
    alignOffset: -Math.round(SIDEBAR_MENU_PAD_Y * uiSpaceScale + MENU_ROW_MARGIN_PX),
  };
  const startSectionDrag = useSectionDrag({
    onDrop: (key, landing) => moveSection(key, landing.target, landing.edge),
    reducedMotion: prefersReducedMotion,
  });
  const pendingNewChatSection = useSidebarOrganizationStore((s) => s.pendingNewChatSection);
  const setPendingNewChatSection = useSidebarOrganizationStore(
    (s) => s.setPendingNewChatSection,
  );
  const projectsSectionHidden = hiddenSectionSet.has(PROJECTS_SECTION_KEY);
  const projectsSectionConfigured =
    organizeBy === "project" &&
    !projectsSectionHidden &&
    (projects.length > 0 || projectsLoaded);
  const projectsSectionRendered =
    !isStudioRoute && !showTrainingRecents && projectsSectionConfigured;
  // Not the rendered flag: Train and Recipes swap the section for their runs, and a row reappearing
  // there reads as a setting turning itself back on. The icon rail is the exception: it hides the
  // section in CSS, so the row is the only way to reach projects.
  const projectsSectionShowing =
    projectsSectionConfigured && (isMobile || sidebarState !== "collapsed");
  const chatSort = useSidebarOrganizationStore((s) => s.chatSort);
  const pinnedSort = useSidebarOrganizationStore((s) => s.pinnedSort);
  const manualOrder = useSidebarOrganizationStore((s) => s.manualOrder);
  const [pendingManualOrder, setPendingManualOrder] = useState<Record<string, string[]>>({});
  const displayManualOrder = useMemo(
    () =>
      Object.keys(pendingManualOrder).length > 0
        ? { ...manualOrder, ...pendingManualOrder }
        : manualOrder,
    [manualOrder, pendingManualOrder],
  );
  const setOrganizeBy = useSidebarOrganizationStore((s) => s.setOrganizeBy);
  const setChatSort = useSidebarOrganizationStore((s) => s.setChatSort);
  const setPinnedSort = useSidebarOrganizationStore((s) => s.setPinnedSort);
  const projectSort = useSidebarOrganizationStore((s) => s.projectSort);
  const setProjectSort = useSidebarOrganizationStore((s) => s.setProjectSort);
  const setManualOrder = useSidebarOrganizationStore((s) => s.setManualOrder);
  const createCustomSection = useSidebarOrganizationStore(
    (s) => s.createCustomSection,
  );
  const renameCustomSection = useSidebarOrganizationStore(
    (s) => s.renameCustomSection,
  );
  const setCustomSectionSort = useSidebarOrganizationStore(
    (s) => s.setCustomSectionSort,
  );
  const setChatsSection = useSidebarOrganizationStore((s) => s.setChatsSection);
  const setProjectsSection = useSidebarOrganizationStore((s) => s.setProjectsSection);
  const setPagesSection = useSidebarOrganizationStore((s) => s.setPagesSection);
  const setSectionHidden = useSidebarOrganizationStore((s) => s.setSectionHidden);
  // `allChatItems` is only what the paged lists have loaded, not the whole history.
  const sectionFiledChatIds = useMemo(() => Object.keys(sectionByChatId), [sectionByChatId]);
  const [openFolderIds, setOpenFolderIds] = useState<readonly string[]>([]);
  // the last 20 opened chats and every running one load their rows, so row lookups never miss them
  const slotStoreThreadId = useChatRuntimeStore((s) => s.activeThreadId);
  const runningThreadKey = useChatRuntimeStore((s) =>
    Object.keys(s.runningByThreadId)
      .filter((id) => s.runningByThreadId[id])
      .sort()
      .join("\n"),
  );
  const slotActiveId = isChatRoute
    ? ((search.thread as string | undefined) ??
      (search.compare as string | undefined) ??
      slotStoreThreadId ??
      undefined)
    : undefined;
  const [openedChatIds, setOpenedChatIds] = useState<readonly string[]>([]);
  const chatRowSlots = useMemo(() => {
    const excludeIds = [...pinnedIds, ...sectionFiledChatIds];
    const lookupIds = [
      ...new Set(
        [slotActiveId, ...openedChatIds, ...runningThreadKey.split("\n")].filter(
          (id): id is string => Boolean(id) && !isAssistantLocalThreadId(id),
        ),
      ),
    ].sort();
    const slots: Record<string, SidebarRowSlot | null> = {
      recents: {
        query: sidebarRowQuery({
          unfiledOnly: !showsInRecents("project", organizeBy),
          excludeIds,
          sort: chatSort,
          manualOrder: manualOrder[RECENTS_ORDER_SCOPE],
        }),
      },
      pinned: pinnedIds.length
        ? {
            query: sidebarRowQuery({
              includeIds: pinnedIds,
              sort: pinnedSort,
              manualOrder:
                pinnedSort === "manual"
                  ? applyManualOrder(pinnedIds, manualOrder[PINNED_ORDER_SCOPE], (id) => id)
                  : null,
            }),
          }
        : null,
      active: lookupIds.length
        ? {
            query: sidebarRowQuery({ includeIds: lookupIds }),
            initialLimit: Number.MAX_SAFE_INTEGER,
            lookupOnly: true,
          }
        : null,
      sleeping: sleepSupported
        ? {
            query: sidebarRowQuery({ sleeping: true }),
            initialLimit: Number.MAX_SAFE_INTEGER,
            lookupOnly: true,
          }
        : null,
    };
    for (const section of customSections) {
      const members = sectionFiledChatIds.filter((id) => sectionByChatId[id] === section.id);
      const ids = members.filter((id) => !pinnedIdSet.has(id));
      // the newest member alone, pinned ones included as main counted them, so a section keeps its
      // place in Move to when that chat is not among its drawn rows (hidden, hand-ordered, pinned)
      if (
        members.length > 0 &&
        (hiddenSectionSet.has(section.id) ||
          section.sort === "manual" ||
          ids.length < members.length)
      ) {
        slots[`latest:${section.id}`] = {
          initialLimit: 1,
          query: sidebarRowQuery({ includeIds: members }),
          lookupOnly: true,
        };
      }
      if (ids.length === 0 || hiddenSectionSet.has(section.id)) continue;
      slots[`section:${section.id}`] = {
        query: sidebarRowQuery({
          includeIds: ids,
          sort: section.sort,
          manualOrder: manualOrder[customSectionScope(section.id)],
        }),
      };
    }
    for (const projectId of openFolderIds) {
      slots[`folder:${projectId}`] = {
        initialLimit: PROJECT_CHAT_LIMIT + 1,
        query: sidebarRowQuery({
          projectId,
          excludeIds,
          sort: chatSort,
          manualOrder: manualOrder[projectOrderScope(projectId)],
        }),
      };
    }
    return slots;
  }, [
    pinnedIds,
    pinnedIdSet,
    sectionFiledChatIds,
    sectionByChatId,
    organizeBy,
    chatSort,
    pinnedSort,
    manualOrder,
    customSections,
    hiddenSectionSet,
    openFolderIds,
    slotActiveId,
    openedChatIds,
    runningThreadKey,
    sleepSupported,
  ]);
  const {
    lists: chatRowLists,
    items: allChatItems,
    listedItems: listedChatItems,
  } = useSidebarRowPages(
    chatRowSlots,
    !isStudioRoute,
  );
  const runningRowKey = useMemo(() => {
    if (!runningThreadKey) return "";
    const running = new Set(runningThreadKey.split("\n"));
    const rows = new Set(running);
    for (const item of allChatItems) {
      if (item.threadIds?.some((id) => running.has(id))) rows.add(item.id);
    }
    return [...rows].sort().join("\n");
  }, [runningThreadKey, allChatItems]);
  useEffect(() => {
    if (!slotActiveId || isAssistantLocalThreadId(slotActiveId)) return;
    const running = new Set(runningRowKey.split("\n"));
    setOpenedChatIds((opened) => keepOpenedChats(touchOpenedChat(opened, slotActiveId), running));
  }, [slotActiveId, runningRowKey]);
  const recentsPages = chatRowLists.recents;
  // a failed first read is not an empty history: "No chats yet" waits for a read that worked
  const chatItemsLoaded = Boolean(recentsPages?.loaded && !recentsPages.error);
  const folderPages = useCallback(
    (projectId: string) => chatRowLists[`folder:${projectId}`],
    [chatRowLists],
  );
  // "No chats yet" also needs no archived chat and none in an unloaded folder
  // null until a probe answers: main decided from one full read, so it never showed it early
  const [hasUnlistedChats, setHasUnlistedChats] = useState<boolean | null>(null);
  const sidebarLooksEmpty = chatItemsLoaded && allChatItems.length === 0;
  useEffect(() => {
    if (!sidebarLooksEmpty) {
      setHasUnlistedChats(null);
      return;
    }
    let cancelled = false;
    let latest = 0;
    const probe = () => {
      const mine = ++latest;
      void Promise.all(
        [sidebarRowQuery({}), sidebarRowQuery({ archived: true })].map((query) =>
          fetchSidebarRowPage(query, 1, null),
        ),
      )
        .then((pages) => {
          if (!cancelled && mine === latest) {
            setHasUnlistedChats(pages.some((page) => page.rows.length > 0));
          }
        })
        .catch(() => {
          if (!cancelled && mine === latest) setHasUnlistedChats(null);
        });
    };
    probe();
    window.addEventListener(CHAT_HISTORY_UPDATED_EVENT, probe);
    return () => {
      cancelled = true;
      window.removeEventListener(CHAT_HISTORY_UPDATED_EVENT, probe);
    };
  }, [sidebarLooksEmpty]);
  const rowIdByThreadId = useMemo(() => {
    const map: Record<string, string> = {};
    for (const item of allChatItems) {
      for (const threadId of getSidebarItemThreadIds(item)) map[threadId] = item.id;
    }
    return map;
  }, [allChatItems]);
  // Project chats are left out here when the Projects section is on, since they live in their
  // folder; with it off, Recents takes them. Pinned chats are held back either way.
  const recentChatItems = useMemo(
    () =>
      listedChatItems.filter(
        (item) =>
          !pinnedIdSet.has(item.id) &&
          !sectionByChatId[item.id] &&
          showsInRecents(item.projectId, organizeBy),
      ),
    [listedChatItems, pinnedIdSet, sectionByChatId, organizeBy],
  );
  const pinnedOpen = !collapsedKeys.includes("pinned");
  const setPinnedOpen = (open: boolean) => setSidebarOpen("pinned", open);
  const pinnedPages = usePinnedPages();
  const projectsOpen = !collapsedKeys.includes("projects");
  const setProjectsOpen = (open: boolean) => setSidebarOpen("projects", open);
  const [showAllProjects, setShowAllProjects] = useState(false);
  const pinnedProjectIds = usePinnedProjectsStore((s) => s.pinnedIds);
  const toggleProjectPin = usePinnedProjectsStore((s) => s.togglePin);
  const pinnedProjectIdSet = useMemo(
    () => new Set(pinnedProjectIds),
    [pinnedProjectIds],
  );
  const pinnedChatItems = useMemo(() => {
    const byId = new Map(listedChatItems.map((item) => [item.id, item]));
    return pinnedIds
      .map((id) => byId.get(id))
      .filter((item): item is SidebarItem => Boolean(item));
  }, [listedChatItems, pinnedIds]);
  // Chats per project, newest first. Pinned ones included, as they still count as activity.
  const chatsByProjectId = useMemo(() => groupChatsByProject(allChatItems), [allChatItems]);
  const listedChatsByProjectId = useMemo(
    () => groupChatsByProject(listedChatItems),
    [listedChatItems],
  );
  // A project's last activity: its own edits or its newest chat. Its updatedAt only moves when it
  // is edited.
  const projectActivityAt = useMemo(() => {
    const map = new Map<string, number>();
    for (const project of projects) {
      const newest = chatsByProjectId.get(project.id)?.[0]?.updatedAt ?? 0;
      map.set(
        project.id,
        Math.max(project.lastActivityAt ?? 0, project.updatedAt ?? project.createdAt, newest),
      );
    }
    return map;
  }, [projects, chatsByProjectId]);
  const recentProjects = useMemo(
    () =>
      [...projects].sort(
        (a, b) => (projectActivityAt.get(b.id) ?? 0) - (projectActivityAt.get(a.id) ?? 0),
      ),
    [projects, projectActivityAt],
  );
  // Drag order is not recency; sections without timestamps rank by their members' activity.
  const recentSections = useMemo(() => {
    const at = new Map(
      customSections.map((section) => [
        section.id,
        Math.max(section.createdAt ?? 0, section.modifiedAt ?? 0),
      ]),
    );
    const touch = (sectionId: string | undefined, time: number) => {
      if (sectionId && at.has(sectionId) && time > (at.get(sectionId) ?? 0)) at.set(sectionId, time);
    };
    for (const item of allChatItems) touch(sectionByChatId[item.id], item.updatedAt);
    for (const [projectId, sectionId] of Object.entries(sectionByProjectId)) {
      touch(sectionId, projectActivityAt.get(projectId) ?? 0);
    }
    return [...customSections].sort((a, b) => (at.get(b.id) ?? 0) - (at.get(a.id) ?? 0));
  }, [customSections, allChatItems, sectionByChatId, sectionByProjectId, projectActivityAt]);
  // Legacy seed: pinned folders' old drag order, before Pinned became one list.
  const pinnedProjectBase = useMemo(() => {
    const byId = new Map(projects.map((p) => [p.id, p]));
    const pinned = pinnedProjectIds
      .map((id) => byId.get(id))
      .filter((p): p is ProjectRecord => Boolean(p));
    return applyManualOrder(
      pinned,
      manualOrder[PINNED_PROJECT_ORDER_SCOPE]?.length
        ? manualOrder[PINNED_PROJECT_ORDER_SCOPE]
        : manualOrder[PROJECT_ORDER_SCOPE],
      (project) => project.id,
    );
  }, [projects, pinnedProjectIds, manualOrder]);
  const sidebarProjectRecords = useMemo(() => {
    const lastActivityAt = (project: ProjectRecord) => projectActivityAt.get(project.id) ?? 0;
    const rest = projects
      .filter((p) => !pinnedProjectIdSet.has(p.id) && !sectionByProjectId[p.id])
      .sort((a, b) =>
        projectSort === "name"
          ? a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: "base" })
          : projectSort === "created"
            ? b.createdAt - a.createdAt
            : lastActivityAt(b) - lastActivityAt(a),
      );
    return projectSort === "manual"
      ? applyManualOrder(rest, manualOrder[PROJECT_ORDER_SCOPE], (project) => project.id)
      : rest;
  }, [
    projects,
    pinnedProjectIdSet,
    sectionByProjectId,
    manualOrder,
    projectActivityAt,
    projectSort,
  ]);
  // Memoised for identity, not the slice: it feeds the selection guard's rendered-row set, and that
  // effect sets state, so a rebuilt array would re-trigger it without end.
  const [projectPageLimit, setProjectPageLimit] = useState(SIDEBAR_PAGE_SIZE);
  const visibleProjectRecords = useMemo(
    () =>
      sidebarProjectRecords.slice(
        0,
        showAllProjects ? projectPageLimit : SIDEBAR_PROJECT_LIMIT,
      ),
    [showAllProjects, projectPageLimit, sidebarProjectRecords],
  );
  const moreProjectsUnlisted =
    showAllProjects && sidebarProjectRecords.length > visibleProjectRecords.length;
  const listMoreProjects = useCallback(() => {
    setProjectPageLimit((count) => count + SIDEBAR_PAGE_SIZE);
  }, []);
  // Default expanded; the row toggles this. Show-more reveals chats past the limit.
  const collapsedProjectIds = useMemo(() => {
    const prefix = projectOrderScope("");
    return new Set(
      collapsedKeys
        .filter((key) => key.startsWith(prefix))
        .map((key) => key.slice(prefix.length)),
    );
  }, [collapsedKeys]);
  const [expandedChatProjectIds, setExpandedChatProjectIds] = useState<
    Set<string>
  >(() => new Set());
  const toggleProjectCollapsed = (id: string) =>
    setSidebarOpen(projectOrderScope(id), collapsedProjectIds.has(id));
  const toggleProjectShowAll = (id: string) =>
    setExpandedChatProjectIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  const storeThreadId = useChatRuntimeStore((s) => s.activeThreadId);
  const setActiveThreadId = useChatRuntimeStore((s) => s.setActiveThreadId);
  const runningByThreadId = useChatRuntimeStore((s) => s.runningByThreadId);
  // Watched here, not by the tool cards: only the open chat mounts those.
  const approvalWaitingThreadIds = useApprovalWaitingStore((s) => s.threadIds);
  useEffect(() => watchApprovalWaiting(useChatRuntimeStore), []);
  // Shared with the thread's own Fork, so neither surface can post a second one.
  const forkInFlight = useForkInFlight((s) => s.forking);
  // Rows, not thread ids: a compare conversation runs two pane threads but is one row.
  const runningChatCount = useMemo(() => {
    const running = new Set(
      Object.entries(runningByThreadId)
        .filter(([, on]) => on)
        .map(([id]) => id),
    );
    if (running.size === 0) return 0;
    let rows = 0;
    for (const item of allChatItems) {
      const ids = item.type === "compare" ? (item.threadIds ?? []) : [item.id];
      let claimed = false;
      for (const id of ids) {
        if (running.delete(id)) claimed = true;
      }
      if (claimed) rows += 1;
    }
    // Leftovers belong to no known row (a first turn mid-persist); count as one.
    return rows + running.size;
  }, [runningByThreadId, allChatItems]);
  const anyChatRunning = runningChatCount > 0;
  const activeThreadId = isChatRoute
    ? (search.thread as string | undefined) ??
      (search.compare as string | undefined) ??
      storeThreadId ??
      undefined
    : undefined;
  // Less the open chat: its card is already on screen.
  const approvalWaitingElsewhere = useMemo(() => {
    if (!activeThreadId) return approvalWaitingThreadIds;
    const open = allChatItems.find((item) => item.id === activeThreadId);
    const openIds = new Set(open ? getSidebarItemThreadIds(open) : [activeThreadId]);
    return new Set([...approvalWaitingThreadIds].filter((id) => !openIds.has(id)));
  }, [approvalWaitingThreadIds, activeThreadId, allChatItems]);
  const anyChatWaiting = useMemo(
    () => [...approvalWaitingElsewhere].some((id) => runningByThreadId[id]),
    [approvalWaitingElsewhere, runningByThreadId],
  );
  // Where "Return to Chat" lands: a running chat, not an empty New Chat draft. Compare rows
  // resolve back to the pair id /chat expects.
  const runningTarget = useMemo(() => {
    const id = returnToChatThreadId(runningByThreadId, approvalWaitingElsewhere);
    if (!id) return null;
    const pair = allChatItems.find(
      (item) => item.type === "compare" && (item.threadIds ?? []).includes(id),
    );
    return pair
      ? { id: pair.id, compare: true as const }
      : { id, compare: false as const };
  }, [runningByThreadId, approvalWaitingElsewhere, allChatItems]);
  // A chat started from a section header joins it once its first send gives it an id; leaving that
  // chat first drops the mark, so no later chat is filed by mistake. Turning it into a compare chat
  // before then is not leaving: the compare chat takes the mark and joins once its pair is listed.
  useEffect(() => {
    if (!pendingNewChatSection) return;
    const { sectionId, nonce, compare } = pendingNewChatSection;
    const fresh = isChatRoute && !search.thread && !search.project;
    if (compare === undefined) {
      if (fresh && search.new === nonce && !search.compare) {
        if (storeThreadId) {
          setChatsSection([storeThreadId], sectionId);
          setPendingNewChatSection(null);
        }
        return;
      }
      // Straight from the new chat to a compare chat nothing lists yet: the same chat, now
      // compared. A compare chat already listed is one opened instead, and lets the mark go.
      const newCompare =
        fresh &&
        !search.new &&
        search.compare &&
        !allChatItems.some((item) => item.id === search.compare)
          ? search.compare
          : undefined;
      setPendingNewChatSection(newCompare ? { sectionId, nonce, compare: newCompare } : null);
      return;
    }
    if (!(fresh && !search.new && search.compare === compare)) {
      setPendingNewChatSection(null);
      return;
    }
    if (allChatItems.some((item) => item.type === "compare" && item.id === compare)) {
      setChatsSection([compare], sectionId);
      setPendingNewChatSection(null);
    }
  }, [
    pendingNewChatSection,
    isChatRoute,
    search.new,
    search.thread,
    search.compare,
    search.project,
    storeThreadId,
    allChatItems,
    setChatsSection,
    setPendingNewChatSection,
  ]);
  const queueByThreadId = usePromptQueueUI((s) => s.byThreadId);
  // In the navigation store: the unread chords register outside this tree.
  const unreadThreadIds = useChatNavigationStore((s) => s.unreadThreadIds);
  const unreadRowIds = useChatNavigationStore((s) => s.unreadRowIds);
  const markThreadsUnread = useChatNavigationStore((s) => s.markThreadsUnread);
  const clearThreadsUnread = useChatNavigationStore(
    (s) => s.clearThreadsUnread,
  );
  const noteViewed = useChatNavigationStore((s) => s.noteViewed);
  const previousRunningByThreadIdRef = useRef<Record<string, boolean>>({});
  const activeVisibleThreadIds = useMemo(() => {
    if (!activeThreadId) {
      return [];
    }
    const activeItem = allChatItems.find((item) => item.id === activeThreadId);
    return activeItem ? getSidebarItemThreadIds(activeItem) : [activeThreadId];
  }, [activeThreadId, allChatItems]);
  const activeVisibleThreadIdKey = activeVisibleThreadIds.join("\n");

  const chatPriorityRank = useCallback(
    (item: SidebarItem) => {
      const ids = getSidebarItemThreadIds(item);
      if (ids.some((id) => runningByThreadId[id])) return 0;
      if (ids.some((id) => queueByThreadId[id])) return 1;
      if (ids.some((id) => unreadThreadIds.has(id))) return 2;
      return 3;
    },
    [runningByThreadId, queueByThreadId, unreadThreadIds],
  );
  const sortChatItems = useCallback(
    (
      items: SidebarItem[],
      scope: string,
      mode: SidebarChatSort,
    ): SidebarItem[] => {
      if (mode === "manual") {
        // Undragged rows keep the list's order: newest first in Recents, pin order in Pinned.
        return applyManualOrder(items, displayManualOrder[scope], (item) => item.id);
      }
      return [...items].sort((a, b) => b.updatedAt - a.updatedAt);
    },
    [displayManualOrder],
  );
  const sortedRecentChatItems = useMemo(
    () => sortChatItems(recentChatItems, RECENTS_ORDER_SCOPE, chatSort),
    [recentChatItems, sortChatItems, chatSort],
  );
  const sortedPinnedChatItems = useMemo(
    () => sortChatItems(pinnedChatItems, PINNED_ORDER_SCOPE, pinnedSort),
    [pinnedChatItems, sortChatItems, pinnedSort],
  );
  useEffect(() => {
    if (activeThreadId) noteViewed(activeThreadId);
  }, [activeThreadId, noteViewed]);
  // A walk ends when its modifiers come up, like an app switcher.
  useEffect(() => {
    const end = () => useChatNavigationStore.getState().endTraversal();
    const onKeyUp = (event: KeyboardEvent) => {
      if (event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) {
        return;
      }
      end();
    };
    window.addEventListener("keyup", onKeyUp);
    // Blur ends the walk too: ⌘Tab away mid-walk would leave it frozen, so the next press carries
    // on instead of toggling back; the stack never takes the chat it landed on.
    window.addEventListener("blur", end);
    return () => {
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", end);
    };
  }, []);

  const sortedChatsByProjectId = useMemo(() => {
    const map = new Map<string, SidebarItem[]>();
    for (const [projectId, items] of listedChatsByProjectId) {
      map.set(
        projectId,
        sortChatItems(
          items.filter(
            (item) => !pinnedIdSet.has(item.id) && !sectionByChatId[item.id],
          ),
          projectOrderScope(projectId),
          chatSort,
        ),
      );
    }
    return map;
  }, [listedChatsByProjectId, sortChatItems, chatSort, pinnedIdSet, sectionByChatId]);
  // One id array per list shared by its rows; built per row, N arrays of length N each render.
  const recentRowIds = useMemo(
    () => sortedRecentChatItems.map((item) => item.id),
    [sortedRecentChatItems],
  );
  const pinnedChatRowIds = useMemo(
    () => sortedPinnedChatItems.map((item) => item.id),
    [sortedPinnedChatItems],
  );
  // Pinned is one list of folders and chats, in the order they were dropped into. Folders lead
  // until a drop says otherwise; a chat sort other than Manual keeps the chats after them.
  // Pinning is its own grouping: a pinned folder stays here whichever way the sidebar organizes,
  // and "In one list" only takes the Projects section away.
  const pinnedHasMore = chatRowLists.pinned?.hasMore;
  const sectionHasMoreKey = customSections
    .filter((section) => chatRowLists[`section:${section.id}`]?.hasMore)
    .map((section) => section.id)
    .join("\n");
  const sectionHasMore = useMemo(
    () => new Set(sectionHasMoreKey ? sectionHasMoreKey.split("\n") : []),
    [sectionHasMoreKey],
  );
  const pinnedRows = useMemo(() => {
    const rows: PinnedRow[] = [];
    for (const project of pinnedProjectBase) {
      rows.push({ kind: "project", id: project.id, project });
    }
    for (const item of sortedPinnedChatItems) {
      rows.push({ kind: "chat", id: item.id, item });
    }
    // Pages go after sorted chats, in pin order. Pages filed in a section show there instead.
    for (const page of pinnedPages) {
      if (!sectionByPageId[page.id]) rows.push({ kind: "page", id: page.id, page });
    }
    if (pinnedSort !== "manual") return rows;
    const order = displayManualOrder[PINNED_ORDER_SCOPE];
    return holdRowsPastLoadedChats(
      applyManualOrder(rows, order, (row) => row.id),
      order,
      Boolean(pinnedHasMore),
    );
  }, [
    pinnedProjectBase,
    sortedPinnedChatItems,
    pinnedPages,
    sectionByPageId,
    pinnedSort,
    displayManualOrder,
    pinnedHasMore,
  ]);
  const pinnedRowIds = useMemo(() => pinnedRows.map((row) => row.id), [pinnedRows]);
  // Each custom section is one list of folders and chats, as Pinned is: folders lead until a drop
  // says otherwise. A pinned row stays in Pinned and keeps its section for when it is unpinned.
  const customSectionRows = useMemo(() => {
    const folders = new Map<string, PinnedRow[]>();
    const chats = new Map<string, SidebarItem[]>();
    const pages = new Map<string, PinnedRow[]>();
    for (const section of customSections) {
      folders.set(section.id, []);
      chats.set(section.id, []);
      pages.set(section.id, []);
    }
    for (const project of projects) {
      const sectionId = sectionByProjectId[project.id];
      if (!sectionId || pinnedProjectIdSet.has(project.id)) continue;
      folders.get(sectionId)?.push({ kind: "project", id: project.id, project });
    }
    for (const item of listedChatItems) {
      const sectionId = sectionByChatId[item.id];
      if (!sectionId || pinnedIdSet.has(item.id)) continue;
      chats.get(sectionId)?.push(item);
    }
    for (const page of pinnedPages) {
      const sectionId = sectionByPageId[page.id];
      if (sectionId) pages.get(sectionId)?.push({ kind: "page", id: page.id, page });
    }
    const rows = new Map<string, PinnedRow[]>();
    for (const section of customSections) {
      const scope = customSectionScope(section.id);
      const list: PinnedRow[] = [
        ...(folders.get(section.id) ?? []),
        ...sortChatItems(chats.get(section.id) ?? [], scope, section.sort).map(
          (item): PinnedRow => ({ kind: "chat", id: item.id, item }),
        ),
        ...(pages.get(section.id) ?? []),
      ];
      const order = displayManualOrder[scope];
      rows.set(
        section.id,
        section.sort === "manual"
          ? holdRowsPastLoadedChats(
              applyManualOrder(list, order, (row) => row.id),
              order,
              sectionHasMore.has(section.id),
            )
          : list,
      );
    }
    return rows;
  }, [
    sectionHasMore,
    customSections,
    projects,
    listedChatItems,
    sectionByProjectId,
    sectionByChatId,
    pinnedPages,
    sectionByPageId,
    pinnedProjectIdSet,
    pinnedIdSet,
    sortChatItems,
    displayManualOrder,
  ]);
  const visibleCustomSections = useMemo(
    () => customSections.filter((section) => !hiddenSectionSet.has(section.id)),
    [customSections, hiddenSectionSet],
  );
  const customSectionIds = useMemo(() => {
    const map = new Map<string, { rows: string[]; chats: string[]; folders: string[] }>();
    for (const [sectionId, rows] of customSectionRows) {
      map.set(sectionId, {
        rows: rows.map((row) => row.id),
        chats: rows.flatMap((row) => (row.kind === "chat" ? [row.id] : [])),
        folders: rows.flatMap((row) => (row.kind === "project" ? [row.id] : [])),
      });
    }
    return map;
  }, [customSectionRows]);
  const collapsedSectionIds = useMemo(
    () => new Set(collapsedKeys.map(customSectionIdOf).filter((id) => id !== null)),
    [collapsedKeys],
  );
  const setCustomSectionOpen = useCallback((sectionId: string, open: boolean) => {
    setSidebarOpen(customSectionScope(sectionId), open);
  }, [setSidebarOpen]);
  const customSectionProjectRecords = useMemo(
    () =>
      visibleCustomSections.flatMap((section) =>
        collapsedSectionIds.has(section.id)
          ? []
          : (customSectionRows.get(section.id) ?? []).flatMap((row) =>
              row.kind === "project" ? [row.project] : [],
            ),
      ),
    [visibleCustomSections, collapsedSectionIds, customSectionRows],
  );
  const pinnedProjectRecords = useMemo(
    () => pinnedRows.flatMap((row) => (row.kind === "project" ? [row.project] : [])),
    [pinnedRows],
  );
  // Whole lists, not visible slices, so a drop cannot lose rows hidden by "Show more".
  // Mobile sheet excluded: it would strand the chords on narrow windows.
  const chatListsOnScreen =
    !isStudioRoute &&
    !showTrainingRecents &&
    (isMobile || sidebarState !== "collapsed");
  // Selecting needs the rows, not just the lists. A closed mobile sheet unmounts them as the icon
  // rail does, so Select All would build a selection with nothing on screen and Archive, Pin and Mark
  // unread would take it over the open chat. Navigation is exempt: it moves the chat the user IS
  // looking at, and the sheet is closed for most of its life on a narrow window.
  const chatRowsOnScreen = chatListsOnScreen && (!isMobile || openMobile);
  const [mountedFolderIds, setMountedFolderIds] = useState<ReadonlySet<string>>(() => new Set());
  const folderMountCountsRef = useRef(new Map<string, number>());
  const setFolderMounted = useCallback((id: string, mounted: boolean) => {
    const counts = folderMountCountsRef.current;
    const count = (counts.get(id) ?? 0) + (mounted ? 1 : -1);
    if (count > 0) counts.set(id, count);
    else counts.delete(id);
    setMountedFolderIds((current) => {
      if (current.has(id) === count > 0) return current;
      const next = new Set(current);
      if (count > 0) next.add(id);
      else next.delete(id);
      return next;
    });
  }, []);
  const wantedFolderIds = useMemo(() => {
    if (!chatListsOnScreen || organizeBy !== "project") return "";
    const ids = new Set<string>();
    const add = (open: boolean, records: ProjectRecord[]) => {
      if (!open) return;
      for (const project of records) {
        if (!collapsedProjectIds.has(project.id) && mountedFolderIds.has(project.id)) {
          ids.add(project.id);
        }
      }
    };
    add(projectsSectionRendered && projectsOpen, visibleProjectRecords);
    add(pinnedOpen, pinnedProjectRecords);
    add(true, customSectionProjectRecords);
    return [...ids].sort().join("\n");
  }, [
    chatListsOnScreen,
    organizeBy,
    collapsedProjectIds,
    projectsSectionRendered,
    projectsOpen,
    visibleProjectRecords,
    pinnedOpen,
    pinnedProjectRecords,
    customSectionProjectRecords,
    mountedFolderIds,
  ]);
  useEffect(() => {
    setOpenFolderIds(wantedFolderIds ? wantedFolderIds.split("\n") : []);
  }, [wantedFolderIds]);
  // The chats a section's folders show, in row order. A pinned folder leaves with Pinned's
  // disclosure, not the Projects one, so each section collects its own.
  const folderChatItems = useCallback(
    (open: boolean, records: ProjectRecord[]) => {
      // Not in one list: project chats are Recents rows, and a folder would list them twice.
      if (!chatListsOnScreen || organizeBy !== "project" || !open) return [];
      const out: SidebarItem[] = [];
      for (const project of records) {
        if (collapsedProjectIds.has(project.id)) continue;
        const chats = sortedChatsByProjectId.get(project.id) ?? [];
        out.push(
          ...(expandedChatProjectIds.has(project.id)
            ? chats
            : chats.slice(0, PROJECT_CHAT_LIMIT)),
        );
      }
      return out;
    },
    [
      chatListsOnScreen,
      organizeBy,
      collapsedProjectIds,
      expandedChatProjectIds,
      sortedChatsByProjectId,
    ],
  );
  const sectionProjectChatItems = useMemo(
    () => folderChatItems(projectsSectionRendered && projectsOpen, visibleProjectRecords),
    [folderChatItems, projectsSectionRendered, projectsOpen, visibleProjectRecords],
  );
  const visibleRecentItems = useMemo(
    () => (chatListsOnScreen && chatOpen ? sortedRecentChatItems : []),
    [chatListsOnScreen, chatOpen, sortedRecentChatItems],
  );
  // Pinned draws folders and chats in one order; each open folder's chats sit under its row.
  const pinnedSectionChatItems = useMemo(
    () =>
      chatListsOnScreen && pinnedOpen
        ? pinnedRows.flatMap((row) =>
            row.kind === "project"
              ? folderChatItems(true, [row.project])
              : row.kind === "chat"
                ? [row.item]
                : [],
          )
        : [],
    [chatListsOnScreen, pinnedOpen, pinnedRows, folderChatItems],
  );
  const customSectionChatItems = useMemo(() => {
    const bySection = new Map<string, SidebarItem[]>();
    if (!chatListsOnScreen) return bySection;
    for (const section of visibleCustomSections) {
      if (collapsedSectionIds.has(section.id)) continue;
      bySection.set(
        section.id,
        (customSectionRows.get(section.id) ?? []).flatMap((row) =>
          row.kind === "project"
            ? folderChatItems(true, [row.project])
            : row.kind === "chat"
              ? [row.item]
              : [],
        ),
      );
    }
    return bySection;
  }, [
    chatListsOnScreen,
    visibleCustomSections,
    collapsedSectionIds,
    customSectionRows,
    folderChatItems,
  ]);
  const { upToPinnedChatItems, belowPinnedChatItems } = useMemo(() => {
    const upTo: SidebarItem[] = [];
    const below: SidebarItem[] = [];
    let pastPinned = false;
    for (const key of orderedSectionKeys) {
      const items =
        key === PINNED_SECTION_KEY
          ? pinnedSectionChatItems
          : key === PROJECTS_SECTION_KEY
            ? sectionProjectChatItems
            : (customSectionChatItems.get(key) ?? []);
      (pastPinned ? below : upTo).push(...items);
      if (key === PINNED_SECTION_KEY) pastPinned = true;
    }
    return { upToPinnedChatItems: upTo, belowPinnedChatItems: below };
  }, [orderedSectionKeys, pinnedSectionChatItems, sectionProjectChatItems, customSectionChatItems]);
  // Every chat row on screen, in draw order: the sections above Recents as dragged, then Recents.
  // The arrays above already fold in each section's disclosure, each folder's, and the
  // per-folder limit, so the walk and the selection need not restate any of it.
  const renderedChatItems = useMemo(
    () => [...upToPinnedChatItems, ...belowPinnedChatItems, ...visibleRecentItems],
    [upToPinnedChatItems, belowPinnedChatItems, visibleRecentItems],
  );
  const renderedChatIds = useMemo(
    () => new Set(renderedChatItems.map((item) => item.id)),
    [renderedChatItems],
  );
  // A folder with no chats in view is still a selectable row.
  const renderedProjectIds = useMemo(() => {
    if (!chatListsOnScreen) return new Set<string>();
    const ids = new Set<string>();
    if (pinnedOpen) {
      for (const project of pinnedProjectRecords) ids.add(project.id);
    }
    for (const project of customSectionProjectRecords) ids.add(project.id);
    if (projectsOpen && projectsSectionConfigured) {
      for (const project of visibleProjectRecords) ids.add(project.id);
    }
    return ids;
  }, [
    chatListsOnScreen,
    pinnedOpen,
    pinnedProjectRecords,
    customSectionProjectRecords,
    projectsOpen,
    projectsSectionConfigured,
    visibleProjectRecords,
  ]);
  const attentionItemIds = useMemo(
    () =>
      renderedChatItems
        .filter((item) => chatPriorityRank(item) < 3)
        .sort(
          (a, b) =>
            chatPriorityRank(a) - chatPriorityRank(b) ||
            b.updatedAt - a.updatedAt,
        )
        .map((item) => item.id),
    [renderedChatItems, chatPriorityRank],
  );
  // Published so the chords cannot disagree with the screen.
  const publishLists = useChatNavigationStore((s) => s.publishLists);
  useEffect(() => {
    publishLists({
      pinnedItems: upToPinnedChatItems,
      projectItems: belowPinnedChatItems,
      recentItems: visibleRecentItems,
      attentionItemIds,
      activeItemId: activeThreadId ?? null,
    });
  }, [
    publishLists,
    upToPinnedChatItems,
    belowPinnedChatItems,
    visibleRecentItems,
    attentionItemIds,
    activeThreadId,
  ]);
  const chordTargetRef = useRef<string | null>(null);
  const lastRecentId = visibleRecentItems[visibleRecentItems.length - 1]?.id;
  const loadMoreRecents = recentsPages?.hasMore ? recentsPages.loadMore : undefined;
  useEffect(() => {
    if (!activeThreadId || chordTargetRef.current !== activeThreadId) return;
    if (activeThreadId === lastRecentId) void loadMoreRecents?.();
  }, [activeThreadId, lastRecentId, loadMoreRecents]);
  useEffect(() => {
    if (!activeThreadId || chordTargetRef.current !== activeThreadId) return;
    for (const [name, list] of Object.entries(chatRowLists)) {
      if (name === "recents" || name.startsWith("latest:") || !list.hasMore) continue;
      if (list.rows[list.rows.length - 1]?.id === activeThreadId) void list.loadMore();
    }
  }, [activeThreadId, chatRowLists]);

  const projectRowIds = useMemo(
    () => sidebarProjectRecords.map((project) => project.id),
    [sidebarProjectRecords],
  );
  const pinnedProjectRowIds = useMemo(
    () => pinnedProjectRecords.map((project) => project.id),
    [pinnedProjectRecords],
  );
  const projectChatRowIds = useMemo(() => {
    const map = new Map<string, string[]>();
    for (const [projectId, items] of sortedChatsByProjectId) {
      map.set(
        projectId,
        items.map((item) => item.id),
      );
    }
    return map;
  }, [sortedChatsByProjectId]);

  // Ids only, so a row deleted elsewhere drops out rather than leaving a ghost.
  const [selectedChatIds, setSelectedChatIds] = useState<ReadonlySet<string>>(
    () => new Set(),
  );
  // One chat can sit in two lists.
  const selectionAnchorRef = useRef<{ scope: string; id: string } | null>(null);
  const selectedChatItems = useMemo(
    () => allChatItems.filter((item) => selectedChatIds.has(item.id)),
    [allChatItems, selectedChatIds],
  );
  const selectionCount = selectedChatItems.length;

  // A mixed selection has no shared bulk action, so picking one kind drops the other.
  const [selectedProjectIds, setSelectedProjectIds] = useState<
    ReadonlySet<string>
  >(() => new Set());
  const projectAnchorRef = useRef<string | null>(null);
  const selectedProjectRecords = useMemo(
    () => projects.filter((project) => selectedProjectIds.has(project.id)),
    [projects, selectedProjectIds],
  );
  const projectSelectionCount = selectedProjectRecords.length;

  // A stale anchor would shift-select from a row no longer shown as selected.
  const dropChatSelection = useCallback(() => {
    selectionAnchorRef.current = null;
    setSelectedChatIds((prev) => (prev.size === 0 ? prev : new Set()));
  }, []);
  const dropProjectSelection = useCallback(() => {
    projectAnchorRef.current = null;
    setSelectedProjectIds((prev) => (prev.size === 0 ? prev : new Set()));
  }, []);

  const clearSelection = useCallback(() => {
    dropChatSelection();
    dropProjectSelection();
  }, [dropChatSelection, dropProjectSelection]);

  // Emptying the published lists is not enough: Archive, Pin, Mark unread and Delete prefer the
  // selection over the open chat, and it shows only in the rows, so it is dropped when they leave.
  // Show less takes back only its own overflow, so drop what went and keep what stayed.
  useEffect(() => {
    if (!chatRowsOnScreen) {
      clearSelection();
      return;
    }
    const anchor = selectionAnchorRef.current;
    if (anchor && !renderedChatIds.has(anchor.id)) {
      selectionAnchorRef.current = null;
    }
    setSelectedChatIds((prev) => {
      if (prev.size === 0) return prev;
      const kept = new Set<string>();
      for (const id of prev) {
        if (renderedChatIds.has(id)) kept.add(id);
      }
      return kept.size === prev.size ? prev : kept;
    });
    // A stale folder selection would make Escape clear it instead of declining a tool call.
    const projectAnchor = projectAnchorRef.current;
    if (projectAnchor && !renderedProjectIds.has(projectAnchor)) {
      projectAnchorRef.current = null;
    }
    setSelectedProjectIds((prev) => {
      if (prev.size === 0) return prev;
      const kept = new Set<string>();
      for (const id of prev) {
        if (renderedProjectIds.has(id)) kept.add(id);
      }
      return kept.size === prev.size ? prev : kept;
    });
  }, [chatRowsOnScreen, clearSelection, renderedChatIds, renderedProjectIds]);

  const [selectAllPending, setSelectAllPending] = useState(false);
  const selectAllChats = useCallback(() => {
    if (!chatRowsOnScreen) return;
    const partial = Object.entries(chatRowLists).filter(([name, list]) => {
      if (!list.hasMore) return false;
      if (name === "recents") return chatOpen;
      if (name === "pinned") return pinnedOpen;
      const sectionId = customSectionIdOf(name);
      if (sectionId) return !collapsedSectionIds.has(sectionId);
      return name.startsWith("folder:") && expandedChatProjectIds.has(name.slice(7));
    });
    if (partial.length > 0) {
      // a failed page selects nothing: a bulk action must never take a silent subset for "all"
      void Promise.all(partial.map(([, list]) => list.loadAll()))
        .then(() => setSelectAllPending(true))
        .catch(() => undefined);
      return;
    }
    setSelectAllPending(true);
  }, [
    chatRowsOnScreen,
    chatRowLists,
    chatOpen,
    pinnedOpen,
    collapsedSectionIds,
    expandedChatProjectIds,
  ]);
  /** Select every chat row on screen, pinned block included. */
  const selectRenderedChats = useCallback(() => {
    if (!chatRowsOnScreen) return;
    const ids = renderedChatItems.map((item) => item.id);
    if (ids.length === 0) return;
    dropProjectSelection();
    selectionAnchorRef.current = null;
    setSelectedChatIds(new Set(ids));
  }, [chatRowsOnScreen, renderedChatItems, dropProjectSelection]);
  useEffect(() => {
    if (!selectAllPending) return;
    setSelectAllPending(false);
    selectRenderedChats();
  }, [selectAllPending, selectRenderedChats]);

  const manualOrderWritesRef = useRef(new Map<string, {
    placements: SidebarDropPlace[];
    baseOrder: string[];
    wasManual: boolean;
    updatedSortChoice: number | null;
  }>());
  const writeManualOrder = useCallback(
    (scope: string, ids: string[], place?: SidebarDropPlace, restoreManual = true) => {
      const writes = manualOrderWritesRef.current;
      const previous = writes.get(scope);
      const placements = [...(previous?.placements ?? [])];
      if (place) placements.push(place);
      const state = useSidebarOrganizationStore.getState();
      const section = customSectionIdOf(scope);
      const write = {
        placements,
        baseOrder: previous?.baseOrder ?? state.manualOrder[scope] ?? [],
        wasManual: previous?.wasManual ?? state.customSections.some(({ id, sort }) => id === section && sort === "manual"),
        updatedSortChoice: section !== null && restoreManual ? customSectionUpdatedSortChoice(section) : null,
      };
      writes.set(scope, write);
      const settle = (order: string[], current: string[]) => {
        if (writes.get(scope) !== write) return;
        const effective = write.wasManual && place && placements.length > 1
          ? discardUndoneSidebarPlacements(write.baseOrder, ids, placements)
          : placements;
        const changed = current.length !== write.baseOrder.length ||
          current.some((id, index) => id !== write.baseOrder[index]);
        if (changed && effective.length && section !== null) {
          order = applyManualOrder(order, current, (id) => id);
          for (const { id, targetId, edge } of effective) {
            order = insertIdAt(order, id, targetId, edge);
          }
        }
        if (effective.length > 0 || placements.length === 0) setManualOrder(scope, order, effective);
        if (effective.length > 0 && section !== null &&
          write.updatedSortChoice === customSectionUpdatedSortChoice(section) &&
          useSidebarOrganizationStore.getState().customSections.some(({ id, sort }) => id === section && sort === "updated")) {
          setCustomSectionSort(section, "manual");
        }
        writes.delete(scope);
        setPendingManualOrder(({ [scope]: _settled, ...rest }) => rest);
      };
      const slot =
        scope === RECENTS_ORDER_SCOPE
          ? "recents"
          : scope === PINNED_ORDER_SCOPE
            ? "pinned"
            : customSectionIdOf(scope)
              ? scope
              : scope.startsWith("project:")
                ? `folder:${scope.slice("project:".length)}`
                : null;
      const query = slot ? chatRowSlots[slot]?.query : undefined;
      const saved = useSidebarOrganizationStore.getState().manualOrder[scope] ?? [];
      if (!slot || !query || !chatRowLists[slot]?.hasMore) {
        settle(ids, saved);
        return;
      }
      if (section !== null && place?.unpinKind) {
        const { unpinKind, ...placement } = place;
        state.recordUnpinFilings(unpinKind, section, [place.id]);
        // The delayed rank write must not file the row again after a newer edit.
        placements[placements.length - 1] = placement;
      }
      const shown = mergeManualOrderTail(ids, saved);
      setPendingManualOrder((pending) => ({ ...pending, [scope]: shown }));
      // a partial order would rank every unloaded row ahead of the ones just arranged, so it is never
      // saved: a read that keeps failing leaves the saved order as it was
      const readAll = async () => {
        for (let attempt = 0; ; attempt++) {
          try {
            return await readAllSidebarRowIds(query);
          } catch (error) {
            if (attempt >= 2) throw error;
            await new Promise((resolve) => setTimeout(resolve, 1000 * (attempt + 1)));
          }
        }
      };
      void readAll()
        .then((all) => {
          const current = useSidebarOrganizationStore.getState().manualOrder[scope] ?? [];
          settle(settledManualOrder(ids, all, current), current);
        })
        .catch(() => {
          if (writes.get(scope) !== write) return;
          writes.delete(scope);
          setPendingManualOrder(({ [scope]: _dropped, ...rest }) => rest);
          toast.error("Couldn't save the new order");
        });
    },
    [setManualOrder, setCustomSectionSort, chatRowSlots, chatRowLists],
  );

  // Escape leaves a selection via a passive listener: dictation's Escape reads defaultPrevented first
  // and a live recording must outrank a stale selection.
  const selectionActive = selectionCount > 0 || projectSelectionCount > 0;
  useEffect(() => {
    if (!selectionActive) return;
    const onKeyDown = (event: KeyboardEvent) => {
      // Bare Escape only: modified Escape is another chord, and a menu closing is not a request.
      if (event.key !== "Escape" || event.defaultPrevented) return;
      if (event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) {
        return;
      }
      clearSelection();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [selectionActive, clearSelection]);
  const setSelectionActive = useChatNavigationStore((s) => s.setSelectionActive);
  useEffect(() => {
    setSelectionActive(selectionActive);
    return () => setSelectionActive(false);
  }, [selectionActive, setSelectionActive]);

  function handleSelectionClick(
    event: React.MouseEvent,
    item: SidebarItem,
    list: { scope: string; ids: string[] },
  ): boolean {
    dropProjectSelection();
    if (SELECT_WITH_META ? event.metaKey : event.ctrlKey) {
      setSelectedChatIds((prev) => toggleSelected(prev, item.id));
      selectionAnchorRef.current = { scope: list.scope, id: item.id };
      return true;
    }
    if (!event.shiftKey) return false;
    const anchor = selectionAnchorRef.current;
    const sameList = anchor?.scope === list.scope;
    if (!sameList) selectionAnchorRef.current = { scope: list.scope, id: item.id };
    setSelectedChatIds(
      new Set(
        sameList && anchor
          ? rangeBetween(list.ids, anchor.id, item.id)
          : [item.id],
      ),
    );
    return true;
  }

  function selectForContextMenu(
    item: SidebarItem,
    list: { scope: string; ids: string[] },
  ) {
    // Before the early return: highlighted folders would misreport what a bulk action touches.
    dropProjectSelection();
    if (selectedChatIds.has(item.id)) return;
    selectionAnchorRef.current = { scope: list.scope, id: item.id };
    setSelectedChatIds(new Set([item.id]));
  }

  function handleProjectSelectionClick(
    event: React.MouseEvent,
    projectId: string,
    orderedIds: string[],
  ): boolean {
    const additive = SELECT_WITH_META ? event.metaKey : event.ctrlKey;
    if (!additive && !event.shiftKey) return false;
    dropChatSelection();
    if (additive) {
      setSelectedProjectIds((prev) => toggleSelected(prev, projectId));
      projectAnchorRef.current = projectId;
      return true;
    }
    const anchorId = projectAnchorRef.current;
    const sameList = anchorId !== null && orderedIds.includes(anchorId);
    if (!sameList) projectAnchorRef.current = projectId;
    setSelectedProjectIds(
      new Set(
        sameList && anchorId
          ? rangeBetween(orderedIds, anchorId, projectId)
          : [projectId],
      ),
    );
    return true;
  }

  function selectProjectForContextMenu(projectId: string) {
    dropChatSelection();
    if (selectedProjectIds.has(projectId)) return;
    projectAnchorRef.current = projectId;
    setSelectedProjectIds(new Set([projectId]));
  }

  const allSelectedProjectsPinned =
    projectSelectionCount > 0 &&
    selectedProjectRecords.every((project) =>
      pinnedProjectIdSet.has(project.id),
    );

  function pinSelectedProjects(pinned: boolean) {
    for (const project of selectedProjectRecords) {
      if (pinnedProjectIdSet.has(project.id) !== pinned) {
        toggleProjectPin(project.id);
      }
    }
    clearSelection();
  }

  function deleteSelectedProjects() {
    if (projectSelectionCount === 0) return;
    openDeleteDialog({ kind: "projects", projects: selectedProjectRecords });
  }

  const allSelectedPinned =
    selectionCount > 0 &&
    selectedChatItems.every((item) => pinnedIdSet.has(item.id));

  function pinSelected(pinned: boolean) {
    setPinnedChats(
      selectedChatItems.map((item) => item.id),
      pinned,
    );
    clearSelection();
  }

  function markSelectedUnread() {
    const threadIds = selectedChatItems.flatMap(getSidebarItemThreadIds);
    clearSelection();
    markThreadsUnread(threadIds, rowIdByThreadId);
  }

  const allSelectedUnread =
    selectionCount > 0 &&
    selectedChatItems.every((item) =>
      getSidebarItemThreadIds(item).some((threadId) =>
        unreadThreadIds.has(threadId),
      ),
    );

  function markSelectedRead() {
    const threadIds = selectedChatItems.flatMap(getSidebarItemThreadIds);
    clearSelection();
    clearThreadsUnread(threadIds);
  }

  async function archiveSelected() {
    const items = selectedChatItems;
    clearSelection();
    await archiveChatItems(items);
  }

  async function archiveChatItems(items: SidebarItem[]) {
    // Sequential: concurrent archives would race resetting the active thread.
    let archived = 0;
    let failure: unknown;
    for (const item of items) {
      // Per item, so one bad chat does not strand the rest of the batch.
      try {
        await archiveChatItem(item, activeThreadId, (view) => {
          navigate({
            to: "/chat",
            search: item.projectId
              ? { project: item.projectId }
              : { new: view.newThreadNonce },
          });
        });
        archived += 1;
      } catch (err) {
        failure = err;
      }
    }
    if (archived > 0) showArchivedChatsToast();
    if (archived < items.length) {
      toast.error(translate("settings.data.failedToArchiveChats"), {
        description: failure instanceof Error ? failure.message : undefined,
      });
    }
  }

  function deleteSelected() {
    const items = selectedChatItems;
    if (items.length === 0) return;
    if (confirmDeleteChats) {
      openDeleteDialog({ kind: "chats", items });
      return;
    }
    clearSelection();
    void (async () => {
      for (const item of items) {
        await deleteChatWithCleanup(item, {
          deleteFiles: alwaysDeleteChatFiles,
        });
      }
    })();
  }

  // lib/sidebar-drag.ts plans each drop; read at event time so a plan sees the lists as drawn.
  const dropContext = useCallback(
    (): SidebarDropContext => ({
      organizeBy,
      chatSort,
      pinnedSort,
      projectSort,
      pinnedChatIds: pinnedIdSet,
      pinnedProjectIds: pinnedProjectIdSet,
      sectionByChatId,
      sectionByProjectId,
      sectionByPageId,
      sectionSort: (sectionId) =>
        customSections.find((section) => section.id === sectionId)?.sort ?? "manual",
      orders: {
        pinned: pinnedRowIds,
        projects: projectRowIds,
        recents: recentRowIds,
        projectChats: (projectId) => projectChatRowIds.get(projectId) ?? [],
        sections: (sectionId) => customSectionIds.get(sectionId)?.rows ?? [],
      },
    }),
    [
      sectionByChatId,
      sectionByProjectId,
      sectionByPageId,
      customSections,
      customSectionIds,
      organizeBy,
      chatSort,
      pinnedSort,
      projectSort,
      pinnedIdSet,
      pinnedProjectIdSet,
      pinnedRowIds,
      projectRowIds,
      recentRowIds,
      projectChatRowIds,
    ],
  );
  // A chat's row stays on screen while its move is written, so it can be dropped again before
  // the first move lands. Moves of one chat run one after another, and only the latest drop
  // commits its slot and pin, so an earlier drop cannot land after, or on top of, a later one.
  const chatMovesRef = useRef(
    new Map<string, { generation: number; chain: Promise<unknown> }>(),
  );
  const dnd = useSidebarDrag({
    context: dropContext,
    onSpringOpen: (zone) => {
      if (zone.folderId) {
        if (collapsedProjectIds.has(zone.folderId)) {
          toggleProjectCollapsed(zone.folderId);
        }
        return;
      }
      const sectionId = customSectionIdOf(zone.section);
      if (sectionId) setCustomSectionOpen(sectionId, true);
      else if (zone.section === "pinned") setPinnedOpen(true);
      else if (zone.section === "projects") setProjectsOpen(true);
      else setChatOpen(true);
    },
    onDrop: (plan, dragged) => commitDrop(plan, dragged),
    reducedMotion: prefersReducedMotion,
  });
  const draggingRow = dnd.drag;

  function commitDrop(plan: SidebarDropPlan, dragged: SidebarDragItem) {
    const { effects } = plan;
    // A re-drop during an in-flight move is the newer intent; the earlier move's effects stand down.
    const pendingMove = dragged.kind === "chat" ? chatMovesRef.current.get(dragged.id) : undefined;
    if (pendingMove && !effects.moveChat) {
      chatMovesRef.current.set(dragged.id, {
        generation: pendingMove.generation + 1,
        chain: pendingMove.chain,
      });
    }
    if (effects.pinChat && !pinnedIdSet.has(effects.pinChat)) {
      togglePinnedChat(effects.pinChat);
    }
    if (effects.unpinChat && !effects.moveChat && pinnedIdSet.has(effects.unpinChat)) {
      togglePinnedChat(effects.unpinChat);
    }
    if (effects.pinProject && !pinnedProjectIdSet.has(effects.pinProject)) {
      toggleProjectPin(effects.pinProject);
    }
    if (effects.unpinProject && pinnedProjectIdSet.has(effects.unpinProject)) {
      toggleProjectPin(effects.unpinProject);
    }
    // A sort picked since the drop is newer intent, so the drop's switch to Manual is skipped.
    const applyOrders = (
      before?: Record<string, string[]>,
      superseded?: boolean,
    ) => {
      for (const order of effects.orders) {
        writeManualOrder(
          order.scope,
          before ? landedOrder(order, before[order.scope]) : order.ids,
          order.place,
          !superseded,
        );
      }
      if (superseded) return;
      if (effects.switchSort === "chats") {
        setChatSort("manual");
        toast.info(t("shell.organize.switchedToManual"));
      }
      if (effects.switchSort === "pinned") {
        setPinnedSort("manual");
        toast.info(t("shell.organize.switchedToManual"));
      }
      if (effects.switchSort === "projects") {
        setProjectSort("manual");
        toast.info(t("shell.organize.switchedToManual"));
      }
      const sortedSection = effects.switchSort
        ? customSectionIdOf(effects.switchSort)
        : null;
      if (sortedSection) {
        setCustomSectionSort(sortedSection, "manual");
        toast.info(t("shell.organize.switchedToManual"));
      }
    };
    // Filing waits for the move, or the chat flashes back into its old list.
    const applyFiling = () => {
      const filing = effects.fileInSection;
      if (!filing) return;
      if (filing.kind === "chat") setChatsSection([filing.id], filing.sectionId);
      else if (filing.kind === "page") setPagesSection([filing.id], filing.sectionId);
      else setProjectsSection([filing.id], filing.sectionId);
      if (filing.sectionId) setCustomSectionOpen(filing.sectionId, true);
    };
    const move = effects.moveChat;
    if (!move) {
      applyFiling();
      applyOrders();
      return;
    }
    const item = allChatItems.find((candidate) => candidate.id === move.chatId);
    if (!item) return;
    // The move can fail. Its slot in the new list and the pin it sheds both wait for it, so a
    // failed move leaves nothing behind in the list the chat never reached. A slow move can
    // also be overtaken by a reorder of that list, so the slot is re-aimed once it lands.
    const unpinAfter = effects.unpinChat;
    const ordersBefore = useSidebarOrganizationStore.getState().manualOrder;
    const moves = chatMovesRef.current;
    const previous = moves.get(item.id);
    const generation = (previous?.generation ?? 0) + 1;
    // Watches for the change itself, not the value before against the value after: a sort picked
    // and picked back while the move is in flight reads as untouched by value, and it is not.
    // Only the one list this drop would switch, since the two sorts are independent: a pick in
    // the other is no intent about this one, and standing down for it would leave the slot
    // written into a list still sorted, which is the drop ignored all over again.
    const switching = effects.switchSort;
    let sortPicked = false;
    // The chat stays on screen in its old list until the move lands, so it can be filed from its
    // menu meanwhile: that is the newer intent, and the drop's filing stands down for it.
    let filedSince = false;
    const stopWatchingSort = useSidebarOrganizationStore.subscribe((now, before) => {
      if (switching) {
        sortPicked ||=
          switchedListSort(now, switching) !== switchedListSort(before, switching);
      }
      filedSince ||= now.sectionByChatId[item.id] !== before.sectionByChatId[item.id];
    });
    const chain = (previous?.chain ?? Promise.resolve())
      .then(() => moveChatToProject(item, move.projectId))
      .then((moved) => {
        if (!moved || moves.get(item.id)?.generation !== generation) return;
        // Read before applyOrders, whose own switch would otherwise trip the watch.
        if (!filedSince) applyFiling();
        applyOrders(ordersBefore, sortPicked);
        if (unpinAfter) usePinnedChatsStore.getState().unpin(unpinAfter);
      })
      .finally(stopWatchingSort);
    moves.set(item.id, { generation, chain });
  }

  /** The insertion line for a row, on the landing edge. */
  function dropCueClass(scope: string, rowId: string): string | undefined {
    const cue = dnd.lineAt(scope, rowId);
    if (!cue) return undefined;
    return cn(
      cue.edge === "bottom" ? DROP_CUE_BOTTOM : DROP_CUE_TOP,
      cue.inFolder && DROP_CUE_IN_FOLDER,
    );
  }

  function reorderRowBy(
    item: SidebarDragItem,
    orderedIds: string[],
    sort: RowSort | undefined,
    delta: number,
  ) {
    const next = moveIdBy(orderedIds, item.id, delta);
    if (next === orderedIds) return;
    const resorts = sort !== undefined && sort.value !== "manual";
    const targetId = orderedIds[next.indexOf(item.id)];
    writeManualOrder(item.scope, next, {
      id: item.id,
      targetId,
      edge: delta < 0 ? "top" : "bottom",
    });
    if (resorts) {
      sort.set("manual");
      toast.info(t("shell.organize.switchedToManual"));
    }
  }

  function rowDragProps(config: {
    item: SidebarDragItem;
    orderedIds: string[];
    sort?: RowSort;
  }) {
    const { item, orderedIds, sort } = config;
    return {
      ...dnd.dragHandleProps(item),
      onKeyDown: (event: React.KeyboardEvent) => {
        if (
          !event.altKey ||
          (event.key !== "ArrowUp" && event.key !== "ArrowDown")
        ) {
          return;
        }
        event.preventDefault();
        reorderRowBy(item, orderedIds, sort, event.key === "ArrowDown" ? 1 : -1);
      },
    };
  }

  useEffect(() => {
    const activeVisibleThreadIdSet = new Set(
      activeVisibleThreadIdKey ? activeVisibleThreadIdKey.split("\n") : [],
    );
    const previousRunningByThreadId = previousRunningByThreadIdRef.current;
    const completedThreadIds: string[] = [];

    for (const [threadId, wasRunning] of Object.entries(
      previousRunningByThreadId,
    )) {
      if (
        wasRunning &&
        !runningByThreadId[threadId] &&
        !activeVisibleThreadIdSet.has(threadId)
      ) {
        completedThreadIds.push(threadId);
      }
    }

    if (completedThreadIds.length > 0 || activeVisibleThreadIdSet.size > 0) {
      queueMicrotask(() => {
        // A run that finished in the open chat is read, so clear after mark.
        markThreadsUnread(completedThreadIds, rowIdByThreadId);
        clearThreadsUnread([...activeVisibleThreadIdSet]);
      });
      const unlisted = completedThreadIds.filter((id) => !rowIdByThreadId[id]);
      if (unlisted.length > 0) {
        void fetchSidebarThreadRows(unlisted)
          .then((rows) => {
            if (!rows || Object.keys(rows).length === 0) return;
            // a chat opened while the lookup was out is read; do not mark it again
            const { unreadThreadIds: unread } = useChatNavigationStore.getState();
            const still = unlisted.filter((id) => unread.has(id));
            if (still.length > 0) markThreadsUnread(still, rows);
          })
          .catch(() => undefined);
      }
    }
    previousRunningByThreadIdRef.current = runningByThreadId;
  }, [
    activeVisibleThreadIdKey,
    runningByThreadId,
    markThreadsUnread,
    clearThreadsUnread,
    rowIdByThreadId,
  ]);

  const sleepingRows = chatRowLists.sleeping?.rows ?? NO_SLEEPING_CHATS;
  const [wakeCheck, setWakeCheck] = useState(0);
  // Re-checks when a sleep is due, and on focus: a suspended computer fires no timers.
  useEffect(() => {
    const delay = wakeCheckDelay(sleepingRows, Date.now());
    if (delay === null) return;
    const due = Date.now() + delay;
    const read = () => {
      setWakeCheck((n) => n + 1);
    };
    const check = () => {
      if (Date.now() >= due) read();
    };
    const timer = setTimeout(read, delay);
    document.addEventListener("visibilitychange", check);
    window.addEventListener("focus", check);
    return () => {
      clearTimeout(timer);
      document.removeEventListener("visibilitychange", check);
      window.removeEventListener("focus", check);
    };
  }, [sleepingRows, wakeCheck]);

  const wakingRowIdsRef = useRef(new Set<string>());
  const [runRecheck, setRunRecheck] = useState(0);
  // A message sent in a sleeping chat is not news: the server clears that sleep as it stores it.
  useEffect(() => {
    const held = wakingRowIdsRef.current;
    const pending = new Set<string>();
    const arrived: SidebarItem[] = [];
    const finishing: SidebarItem[] = [];
    const now = Date.now();
    for (const item of allChatItems) {
      const over = sleepIsOver(item, now);
      if (!over && !item.sleepEvent) continue;
      pending.add(item.id);
      if (held.has(item.id)) continue;
      if (over) {
        arrived.push(item);
      } else if (!getSidebarItemThreadIds(item).some((id) => runningByThreadId[id])) {
        finishing.push(item);
      }
    }
    for (const id of held) if (!pending.has(id)) held.delete(id);
    const wake = (items: SidebarItem[]) => {
      if (items.length === 0) return;
      for (const item of items) held.add(item.id);
      const rows: Record<string, string> = {};
      const unread: string[] = [];
      for (const item of items) {
        if (item.id === activeThreadId) continue;
        for (const id of getSidebarItemThreadIds(item)) {
          rows[id] = item.id;
          unread.push(id);
        }
      }
      markThreadsUnread(unread, rows);
      void wakeChatItems(items, { arrivedAt: Date.now() }).catch(() =>
        setTimeout(() => {
          for (const item of items) held.delete(item.id);
          setRunRecheck((n) => n + 1);
        }, SLEEP_RUN_RECHECK_MS),
      );
    };
    wake(arrived);
    // Only the server knows every run: another window, or a reload, may have started one.
    for (const item of finishing) {
      held.add(item.id);
      void anyRunGoesOn(getSidebarItemThreadIds(item), {
        chatRuns: getActiveChatGenerationRuns,
        research: getResearchThreadState,
      })
        .then((going) => {
          if (going) throw new Error("still running");
          held.delete(item.id);
          wake([item]);
        })
        .catch(() =>
          setTimeout(() => {
            held.delete(item.id);
            setRunRecheck((n) => n + 1);
          }, SLEEP_RUN_RECHECK_MS),
        );
    }
  }, [allChatItems, runningByThreadId, runRecheck, wakeCheck, activeThreadId, markThreadsUnread]);

  const activeJobId = useTrainingRuntimeStore((s) => s.jobId);
  const currentRunViewActive = useTrainingRuntimeStore((s) => s.currentRunViewActive);
  const selectedHistoryRunId = useTrainingRuntimeStore((s) => s.selectedHistoryRunId);
  const {
    duplicate: duplicateTrainingRun,
    disabled: duplicateTrainingRunDisabled,
  } = useDuplicateTrainingRun();
  const setSelectedHistoryRunId = useTrainingRuntimeStore((s) => s.setSelectedHistoryRunId);
  const trainingInProgress = useTrainingRuntimeStore(isTrainingStartPending);
  const exportInProgress = useExportRuntimeStore((s) => s.isExporting);
  const showReturnToChat =
    !isChatRoute &&
    (trainingInProgress || exportInProgress || anyChatRunning || storeThreadId != null);
  // The Train-page status poll does not run off-route; keep state fresh so the spinner clears.
  useTrainingCompletionWatch();

  const chatDisabled = trainingInProgress;
  const usesDesktopTitlebar = usesCustomTitlebar || usesNativeMacTitlebar;

  // Navigation rows share one box, so a hover pill has the same edges wherever it lands. Rows outside
  // the list scroller add the rail width it does not lose, so both end on the same edge whether or
  // not the scrollbar takes space. Logical sides, since the rail moves under rtl.
  const rowPadding = usesDesktopTitlebar
    ? "ps-[calc(5px*var(--ui-space-scale,1))] pe-[calc(var(--sidebar-rail,0px)+5px*var(--ui-space-scale,1))]"
    : "ps-1.5 pe-[calc(var(--sidebar-rail,0px)+6px*var(--ui-space-scale,1))]";

  // The profile footer uses this padding deliberately: independent of the list's scrollbar.
  const unrailedRowPadding = usesDesktopTitlebar ? "px-[calc(5px*var(--ui-space-scale,1))]" : "px-1.5";

  // Headers follow unrailedRowPadding: the label starts where row content does, and the
  // actions end where a hovered row's "…" does. 18px / 9px normally (the class defaults), 17px / 8px here.
  const headerInset = usesDesktopTitlebar
    ? "sidebar-sticky-label-desktop"
    : null;

  const navRows: Record<SidebarNavItemId, NavRowDef> = {
    projects: {
      icon: ProjectIcon,
      label: t("shell.navigation.projects"),
      active: pathname === "/projects" || pathname.startsWith("/projects/"),
      to: "/projects",
      onClick: () => {
        navigateFromRow({ to: "/projects" });
        closeMobileIfOpen();
      },
      onIntent: () => {
        preloadSilently(router.preloadRoute({ to: "/projects" }));
      },
      className: "group/projects-item relative",
      newAction: {
        label: "New project",
        run: () => {
          setMoreOpen(false);
          setProjectCreateMoveTarget(null);
          setCreatingProject(true);
        },
      },
      // The inline "new project" affordance only fits a real row.
      children: (
        <button
          type="button"
          aria-label="New project"
          onClick={(e) => {
            e.stopPropagation();
            setProjectCreateMoveTarget(null);
            setCreatingProject(true);
          }}
          className="sidebar-row-action group-hover/projects-item:opacity-100 group-hover/projects-item:pointer-events-auto focus-visible:opacity-100 focus-visible:pointer-events-auto group-data-[collapsible=icon]:hidden"
        >
          <span className="sidebar-row-action-glyph">
            <HugeiconsIcon
              icon={PlusSignIcon}
              strokeWidth={1.75}
              className="size-4"
            />
          </span>
        </button>
      ),
    },
    library: {
      icon: LibrariesIcon,
      label: t("shell.navigation.library"),
      active: pathname === "/library",
      to: "/library",
      onClick: () => {
        navigateFromRow({ to: "/library" });
        closeMobileIfOpen();
      },
      onIntent: () => {
        preloadSilently(router.preloadRoute({ to: "/library" }));
      },
    },
    hub: {
      icon: DashboardCircleIcon,
      label: t("shell.navigation.hub"),
      active: pathname === "/hub" || pathname.startsWith("/hub/"),
      to: "/hub",
      onClick: () => {
        navigateFromRow({ to: "/hub" });
        closeMobileIfOpen();
      },
      onIntent: () => {
        preloadSilently(router.preloadRoute({ to: "/hub" }));
      },
    },
    images: {
      icon: ImageIcon,
      label: t("shell.navigation.images"),
      description: t("shell.navigation.imagesDescription"),
      active: pathname === "/images" || pathname.startsWith("/images/"),
      to: "/images",
      onClick: () => {
        navigateFromRow({ to: "/images" });
        closeMobileIfOpen();
      },
      onIntent: () => {
        preloadSilently(router.preloadRoute({ to: "/images" }));
      },
    },
    train: {
      icon: TestTubeOutlineIcon,
      label: t("shell.navigation.train"),
      active: pathname === "/studio" || pathname.startsWith("/studio/"),
      to: trainBlocked ? undefined : "/studio",
      disabled: trainBlocked && !fullInstall,
      dimmed: trainBlocked && fullInstall !== null,
      tooltip: fullInstall
        ? "Training is not installed. It needs at least 5 GB of disk space."
        : trainDisabledHint,
      tooltipAction: fullInstall
        ? { label: "Install Training", onClick: () => setFullInstallOpen(true) }
        : undefined,
      spinner: trainingInProgress,
      pending: capabilitiesUnknown && !detectionDeferred,
      pendingTooltip: t("shell.navigation.trainChecking"),
      onClick: () => {
        if (trainBlocked) {
          if (fullInstall) {
            setFullInstallOpen(true);
            closeMobileIfOpen();
          }
          return;
        }
        navigateFromRow({ to: "/studio" });
        closeMobileIfOpen();
      },
      onIntent: () => {
        if (trainBlocked) return;
        preloadSilently(router.preloadRoute({ to: "/studio" }));
      },
    },
    video: {
      icon: FlimSlateIcon,
      label: t("shell.navigation.video"),
      description: t("shell.navigation.videoDescription"),
      active: pathname === "/video" || pathname.startsWith("/video/"),
      to: "/video",
      disabled: videoDisabled,
      tooltip: videoDisabledHint,
      pending: capabilitiesUnknown && !detectionDeferred,
      pendingTooltip: t("shell.navigation.videoChecking"),
      onClick: () => {
        navigateFromRow({ to: "/video" });
        closeMobileIfOpen();
      },
      onIntent: () => {
        preloadSilently(router.preloadRoute({ to: "/video" }));
      },
    },
    audio: {
      icon: AiSpeechIcon,
      label: t("shell.navigation.audio"),
      description: t("shell.navigation.audioDescription"),
      active: pathname === "/audio" || pathname.startsWith("/audio/"),
      to: "/audio",
      onClick: () => {
        navigateFromRow({ to: "/audio" });
        closeMobileIfOpen();
      },
      onIntent: () => {
        preloadSilently(router.preloadRoute({ to: "/audio" }));
      },
    },
    recipes: {
      icon: ChefHatIcon,
      label: t("shell.navigation.recipes"),
      active: isRecipesRoute,
      to: "/data-recipes",
      onClick: () => {
        navigateFromRow({ to: "/data-recipes" });
        closeMobileIfOpen();
      },
      onIntent: () => {
        preloadSilently(router.preloadRoute({ to: "/data-recipes" }));
        preloadSilently(
          import("@/features/data-recipes").then((module) =>
            module.preloadRecipes(),
          ),
        );
      },
    },
    export: {
      icon: Download01Icon,
      label: t("shell.navigation.export"),
      description: t("shell.navigation.exportDescription"),
      active: pathname === "/export" || pathname.startsWith("/export/"),
      to: "/export",
      spinner: exportInProgress,
      onClick: () => {
        navigateFromRow({ to: "/export" });
        closeMobileIfOpen();
      },
      onIntent: () => {
        preloadSilently(router.preloadRoute({ to: "/export" }));
        preloadSilently(
          import("@/features/export/export-navigation-cache").then((module) =>
            module.preloadExportData(),
          ),
        );
      },
    },
    api: {
      icon: ApiIcon,
      label: t("shell.navigation.api"),
      active: pathname === "/api-monitor" || pathname.startsWith("/api-monitor/"),
      to: "/api-monitor",
      onClick: () => {
        navigateFromRow({ to: "/api-monitor" });
        closeMobileIfOpen();
      },
      onIntent: () => {
        preloadSilently(router.preloadRoute({ to: "/api-monitor" }));
      },
    },
    tasks: {
      icon: scheduledNotice ? CLOCK_NOTICE_ICON : Clock01Icon,
      label: t("shell.navigation.tasks"),
      active: pathname === "/tasks",
      to: "/tasks",
      dot: scheduledNotice,
      onClick: () => {
        navigateFromRow({ to: "/tasks" });
        closeMobileIfOpen();
      },
      onIntent: () => {
        preloadSilently(router.preloadRoute({ to: "/tasks" }));
      },
      className: "group/tasks-item relative",
      newAction: {
        label: t("scheduledTasks.newTask"),
        run: () => {
          setMoreOpen(false);
          navigateFromRow({ to: "/tasks", search: { create: true } });
          closeMobileIfOpen();
        },
      },
      children: (
        <button
          type="button"
          aria-label={t("scheduledTasks.newTask")}
          onClick={(e) => {
            e.stopPropagation();
            navigateFromRow({ to: "/tasks", search: { create: true } });
            closeMobileIfOpen();
          }}
          className="sidebar-row-action group-hover/tasks-item:opacity-100 group-hover/tasks-item:pointer-events-auto focus-visible:opacity-100 focus-visible:pointer-events-auto group-data-[collapsible=icon]:hidden"
        >
          <span className="sidebar-row-action-glyph">
            <HugeiconsIcon icon={PlusSignIcon} strokeWidth={1.75} className="size-4" />
          </span>
        </button>
      ),
    },
    translate: {
      icon: AiTranslateIcon,
      label: t("shell.navigation.translate"),
      active: pathname === "/translate",
      to: "/translate",
      onClick: () => {
        navigateFromRow({ to: "/translate" });
        closeMobileIfOpen();
      },
      onIntent: () => {
        preloadSilently(router.preloadRoute({ to: "/translate" }));
      },
    },
    monitor: {
      icon: ActivityIcon,
      label: t("shell.navigation.monitor"),
      active: pathname === "/monitor",
      to: "/monitor",
      onClick: () => {
        navigateFromRow({ to: "/monitor" });
        closeMobileIfOpen();
      },
      onIntent: () => {
        preloadSilently(router.preloadRoute({ to: "/monitor" }));
      },
    },
    characters: {
      icon: MaskTheater02Icon,
      label: t("shell.navigation.characters"),
      active: pathname === "/characters" || pathname.startsWith("/characters/"),
      to: "/characters",
      onClick: () => {
        navigateFromRow({ to: "/characters" });
        closeMobileIfOpen();
      },
      onIntent: () => {
        preloadSilently(router.preloadRoute({ to: "/characters" }));
      },
      className: "group/characters-item relative",
      newAction: {
        label: t("characters.newCharacter"),
        run: () => {
          setMoreOpen(false);
          navigateFromRow({ to: "/characters/$characterId/edit", params: { characterId: "new" } });
          closeMobileIfOpen();
        },
      },
      children: (
        <button
          type="button"
          aria-label={t("characters.newCharacter")}
          onClick={(e) => {
            e.stopPropagation();
            navigateFromRow({ to: "/characters/$characterId/edit", params: { characterId: "new" } });
            closeMobileIfOpen();
          }}
          className="sidebar-row-action group-hover/characters-item:opacity-100 group-hover/characters-item:pointer-events-auto focus-visible:opacity-100 focus-visible:pointer-events-auto group-data-[collapsible=icon]:hidden"
        >
          <span className="sidebar-row-action-glyph">
            <HugeiconsIcon icon={PlusSignIcon} strokeWidth={1.75} className="size-4" />
          </span>
        </button>
      ),
    },
    assistants: {
      icon: AssistantIcon,
      label: t("shell.navigation.assistants"),
      active: pathname === "/assistants",
      to: "/assistants",
      onClick: () => {
        navigateFromRow({ to: "/assistants" });
        closeMobileIfOpen();
      },
      onIntent: () => {
        preloadSilently(router.preloadRoute({ to: "/assistants" }));
      },
      className: "group/assistants-item relative",
      newAction: {
        label: t("characters.assistants.new"),
        run: () => {
          setMoreOpen(false);
          navigateFromRow({ to: "/characters/$characterId/edit", params: { characterId: "new" }, search: { assistant: true } });
          closeMobileIfOpen();
        },
      },
      children: (
        <button
          type="button"
          aria-label={t("characters.assistants.new")}
          onClick={(e) => {
            e.stopPropagation();
            navigateFromRow({ to: "/characters/$characterId/edit", params: { characterId: "new" }, search: { assistant: true } });
            closeMobileIfOpen();
          }}
          className="sidebar-row-action group-hover/assistants-item:opacity-100 group-hover/assistants-item:pointer-events-auto focus-visible:opacity-100 focus-visible:pointer-events-auto group-data-[collapsible=icon]:hidden"
        >
          <span className="sidebar-row-action-glyph">
            <HugeiconsIcon icon={PlusSignIcon} strokeWidth={1.75} className="size-4" />
          </span>
        </button>
      ),
    },
  };
  const navRowPinned = (item: SidebarNavItemPref) =>
    sidebarNavRowPinned(item, sidebarNavAuto, { projectsSectionShowing });
  // audio and images are temporarily pinned while active without saving the preference.
  const { inline: inlineNavIds, overflow: overflowNavIds } = placeNavRows(
    sidebarNav.map((item) => ({ id: item.id, pinned: navRowPinned(item) })),
    navRows.audio.active ? "audio" : navRows.images.active ? "images" : null,
  );
  const sidebarRowsLabelled = isMobile || sidebarState !== "collapsed";
  // Mirrors ImagesWorkflowList's own test: it decides which row owns the highlight.
  const imagesWorkflowsListed =
    sidebarRowsLabelled &&
    !(navRows.images.active && imagesPageMode === "train");
  const audioWorkflowsListed = sidebarRowsLabelled;
  const pickImagesWorkflow = (workflowId: WorkflowId) => {
    useImageWorkflowStore.getState().setWorkflow(workflowId);
    navigate({ to: "/images" });
    closeMobileIfOpen();
  };
  // Sidebar and More-flyout picks only ask; the Audio page switches once it is free to.
  const pickAudioWorkflow = (workflowId: AudioWorkflowId) => {
    useAudioWorkspaceStore.getState().requestWorkflow(workflowId);
    navigate({ to: "/audio" });
    closeMobileIfOpen();
  };

  const showSidebarBrand = true;

  function chatSearchForProject(projectId: string | null) {
    if (projectId) {
      return { project: projectId };
    }
    return {
      new: createNavigationNonce(),
    };
  }

  function openNewChat(projectId = activeProjectId) {
    setActiveThreadId(null);
    useChatRuntimeStore.getState().setActiveProjectId(projectId);
    useChatRuntimeStore.getState().setIncognito(false);
    const plain = () => navigate({ to: "/chat", search: chatSearchForProject(projectId) });
    if (!(!projectId && newChatAsDefaultAssistant((thread) => navigate({ to: "/chat", search: { thread } }), plain))) {
      plain();
    }
    closeMobileIfOpen();
  }

  /** A new chat that is filed into `sectionId` as soon as it has an id, i.e. on its first send.
   *  Marked once the new chat is on screen, so the chat being left is never the one filed. */
  function openNewChatInSection(sectionId: string) {
    const nonce = createNavigationNonce();
    setActiveThreadId(null);
    useChatRuntimeStore.getState().setActiveProjectId(null);
    useChatRuntimeStore.getState().setIncognito(false);
    setPendingNewChatSection(null);
    void navigate({ to: "/chat", search: { new: nonce } }).then(() =>
      setPendingNewChatSection({ sectionId, nonce }),
    );
    closeMobileIfOpen();
  }

  function openProject(projectId: string) {
    setActiveThreadId(null);
    useChatRuntimeStore.getState().setActiveProjectId(projectId);
    navigate({ to: "/chat", search: { project: projectId } });
    closeMobileIfOpen();
  }

  async function handleDeleteThread(
    item: Parameters<typeof deleteChatItem>[0],
    args: { deleteFiles?: boolean } = {},
  ) {
    await deleteChatItem(
      item,
      activeThreadId,
      (view) => {
        navigate({
          to: "/chat",
          search: item.projectId
            ? { project: item.projectId }
            : { new: view.newThreadNonce },
        });
      },
      args,
    );
  }

  async function deleteChatWithCleanup(
    item: SidebarItem,
    args: { deleteFiles?: boolean } = {},
  ) {
    try {
      await handleDeleteThread(item, args);
      unpinChat(item.id);
    } catch (err) {
      toast.error(translate("shell.toast.failedToDeleteChat"), {
        description: err instanceof Error ? err.message : undefined,
      });
    }
  }

  function showArchivedChatsToast() {
    const toastId = toast(
      <button
        type="button"
        onClick={() => {
          toast.dismiss(toastId);
          useSettingsDialogStore.getState().openArchivedChats();
        }}
        className="w-full cursor-pointer text-left"
      >
        You can view archived chats in Settings
      </button>,
      { closeButton: true },
    );
  }

  async function handleArchiveThread(item: SidebarItem) {
    try {
      await archiveChatItem(item, activeThreadId, (view) => {
        navigate({
          to: "/chat",
          search: item.projectId
            ? { project: item.projectId }
            : { new: view.newThreadNonce },
        });
      });
      showArchivedChatsToast();
    } catch (err) {
      toast.error("Failed to archive chat", {
        description: err instanceof Error ? err.message : undefined,
      });
    }
  }

  async function wakeChats(items: SidebarItem[]) {
    try {
      await wakeChatItems(items);
    } catch (err) {
      toast.error(translate("shell.sleep.failedToWake"), {
        description: err instanceof Error ? err.message : undefined,
      });
    }
  }

  async function sleepChats(items: SidebarItem[], target: ChatSleepTarget) {
    const active = items.find((item) => item.id === activeThreadId);
    try {
      await sleepChatItems(items, target, activeThreadId, (view) => {
        navigate({
          to: "/chat",
          search: active?.projectId
            ? { project: active.projectId }
            : { new: view.newThreadNonce },
        });
      });
      clearSelection();
      toast(
        "until" in target
          ? translate("shell.sleep.toastUntil", {
              time: formatWakeTime(target.until, Date.now(), locale),
            })
          : translate("shell.sleep.toastUntilFinished"),
        {
          action: {
            label: translate("shell.sleep.undo"),
            onClick: () => void wakeChats(items),
          },
        },
      );
    } catch (err) {
      toast.error(translate("shell.sleep.failedToSleep"), {
        description: err instanceof Error ? err.message : undefined,
      });
    }
  }

  function renderSleepSubmenu(P: RowMenuParts, items: SidebarItem[]) {
    if (!sleepSupported || items.length === 0) return null;
    const now = Date.now();
    // Not for a compare: its models run one after the other, and the gap would read as finished.
    const generating =
      items.length === 1 &&
      items[0].type === "single" &&
      getSidebarItemThreadIds(items[0]).some((id) => Boolean(runningByThreadId[id]));
    return (
      <P.Sub>
        <P.SubTrigger>
          <HugeiconsIcon icon={Moon02Icon} strokeWidth={1.75} className="size-icon" />
          <span>{t("shell.sleep.sleep")}</span>
        </P.SubTrigger>
        <P.SubContent
          {...sidebarSubmenuOffsets}
          className="unsloth-plus-menu sidebar-row-menu sidebar-menu w-64"
        >
          {sleepPresets(new Date(now)).map((preset) => (
            <P.Item
              key={preset.id}
              onSelect={() => void sleepChats(items, { until: preset.at })}
            >
              <span className="truncate tabular-nums">
                {t(`shell.sleep.${preset.id}` as TranslationKey)}
                <span className="text-muted-foreground">
                  {" · "}
                  {formatWakeTime(preset.at, now, locale)}
                </span>
              </span>
            </P.Item>
          ))}
          {generating && (
            <>
              <P.Separator />
              <P.Item onSelect={() => void sleepChats(items, { event: "run" })}>
                <span>{t("shell.sleep.whenFinished")}</span>
              </P.Item>
            </>
          )}
          <P.Separator />
          <P.Item onSelect={() => setSleepDialogItems(items)}>
            <span>{t("shell.sleep.custom")}</span>
          </P.Item>
        </P.SubContent>
      </P.Sub>
    );
  }

  async function exportChatFromRow(item: SidebarItem, format: ConversationExportFormat) {
    try {
      for (const id of getSidebarItemThreadIds(item)) {
        await exportConversationByFormat(id, format);
      }
    } catch (error) {
      if (!isDownloadCancelled(error)) toast.error(t("settings.data.exportFailed"));
    }
  }

  /** The header menu's other actions, but Compact, which runs on the open chat. */
  function renderChatMoreSubmenu(P: RowMenuParts, item: SidebarItem) {
    const favorite = favoriteChatIds.includes(item.id);
    const submenu = "unsloth-plus-menu sidebar-row-menu sidebar-menu";
    const formats = chatExportOptions();
    const jsonl = formats.filter(({ label }) => label.endsWith(" JSONL"));
    const exportItem = ({ label, format }: (typeof formats)[number]) => (
      <P.Item key={format} onSelect={() => void exportChatFromRow(item, format)}>
        <span>{label}</span>
      </P.Item>
    );
    const FolderItem = P.Item as ComponentProps<typeof OpenChatFolderItem>["Item"];
    return (
      <P.Sub>
        <P.SubTrigger>
          <HugeiconsIcon icon={MoreHorizontalIcon} strokeWidth={1.75} className="size-icon" />
          <span>{t("shell.navigation.more")}</span>
        </P.SubTrigger>
        <P.SubContent {...sidebarSubmenuOffsets} className={cn(submenu, "w-56")}>
          <P.Item onSelect={() => useChatFavoritesStore.getState().setChats([item.id], !favorite)}>
            <HugeiconsIcon
              icon={StarPointedIcon}
              strokeWidth={1.75}
              className={cn("size-icon", favorite && "[&_path]:fill-current")}
            />
            <span>
              {t(favorite ? "library.menu.removeFromFavorites" : "library.menu.addToFavorites")}
            </span>
          </P.Item>
          <P.Separator />
          <P.Sub>
            <P.SubTrigger>
              <HugeiconsIcon icon={Copy01Icon} strokeWidth={1.75} className="size-icon" />
              <span>{t("chatMenu.copy")}</span>
            </P.SubTrigger>
            <P.SubContent {...sidebarSubmenuOffsets} className={cn(submenu, "w-56")}>
              <P.Item onSelect={() => void copyChatItemAsMarkdown(item)}>
                <span>{t("settings.keyboardShortcuts.actions.copyChatAsMarkdown.label")}</span>
              </P.Item>
              <P.Item onSelect={() => void copyChatSessionId(item)}>
                <span>{t("settings.keyboardShortcuts.actions.copySessionId.label")}</span>
              </P.Item>
            </P.SubContent>
          </P.Sub>
          <P.Sub>
            <P.SubTrigger>
              <HugeiconsIcon icon={Download01Icon} strokeWidth={1.75} className="size-icon" />
              <span>{t("common.export")}</span>
            </P.SubTrigger>
            <P.SubContent {...sidebarSubmenuOffsets} className={cn(submenu, "w-48")}>
              {/* The JSONL formats fold into one submenu, as in the header's Export. */}
              <P.Sub>
                <P.SubTrigger>
                  <span>JSONL</span>
                </P.SubTrigger>
                <P.SubContent {...sidebarSubmenuOffsets} className={cn(submenu, "w-48")}>
                  {jsonl.map(exportItem)}
                </P.SubContent>
              </P.Sub>
              {formats.filter((option) => !jsonl.includes(option)).map(exportItem)}
            </P.SubContent>
          </P.Sub>
          <P.Separator />
          {/* Scheduling rejects a comparison's pair id. */}
          <P.Item disabled={item.type !== "single"} onSelect={() => setTaskChat(item)}>
            <HugeiconsIcon icon={Clock01Icon} strokeWidth={1.75} className="size-icon" />
            <span>{t("chatMenu.addScheduledTask")}</span>
          </P.Item>
          {chatFolderSessionId(item) && (
            <>
              <P.Separator />
              <OpenChatFolderItem item={item} Item={FolderItem} />
              <UploadToChatFolderItem item={item} Item={FolderItem} />
            </>
          )}
        </P.SubContent>
      </P.Sub>
    );
  }

  async function forkChatFromRow(item: SidebarItem) {
    // Read the store, not the render: a second Fork pick before the first lands would post twice.
    const inFlight = useForkInFlight.getState();
    if (inFlight.forking) return;
    inFlight.setForking(true);
    try {
      const result = await forkChatRow(item);
      setActiveThreadId(result.thread.id);
      navigate({ to: "/chat", search: { thread: result.thread.id } });
      showForkCreatedToast(result.containerSnapshotWarning, result.thread.title);
    } catch (error) {
      showForkFailedToast(error);
    } finally {
      inFlight.setForking(false);
    }
  }

  type RenameTarget =
    | { kind: "chat"; item: SidebarItem; current: string }
    | { kind: "run"; run: TrainingRunSummary; current: string };
  const [renamingTarget, setRenamingTarget] = useState<RenameTarget | null>(
    null,
  );
  const [renameDraft, setRenameDraft] = useState("");
  const renameImeRef = useRef(newInputImeState());
  // Optimistic title until the debounced sidebar refresh catches up.
  const [pendingRename, setPendingRename] = useState<{
    id: string;
    title: string;
  } | null>(null);
  useEffect(() => {
    if (!pendingRename) return;
    const match = allChatItems.find((i) => i.id === pendingRename.id);
    if (!match || match.title !== pendingRename.title) return;
    queueMicrotask(() => {
      setPendingRename((current) =>
        current?.id === pendingRename.id && current.title === pendingRename.title
          ? null
          : current,
      );
    });
  }, [allChatItems, pendingRename]);
  const [creatingProject, setCreatingProject] = useState(false);
  const [sectionDialog, setSectionDialog] = useState<
    | ({ mode: "create" } & Omit<SectionTarget, "selection">)
    | { mode: "rename"; section: SidebarCustomSection }
    | null
  >(null);
  const [editingProject, setEditingProject] = useState<ProjectRecord | null>(
    null,
  );
  const [projectCreateMoveTarget, setProjectCreateMoveTarget] =
    useState<SidebarItem | null>(null);
  const renameTrimmed = renameDraft.trim();
  const nextRunDisplayName = renameTrimmed.length > 0 ? renameTrimmed : null;
  const renameDirty =
    renamingTarget !== null &&
    (renamingTarget.kind === "chat"
      ? renameTrimmed.length > 0 && renameTrimmed !== renamingTarget.current
      : renameTrimmed.length > 0
        ? renameTrimmed !== renamingTarget.current
        : renamingTarget.run.display_name != null);

  function openRenameChat(item: SidebarItem) {
    setRenameDraft(item.title);
    setRenamingTarget({ kind: "chat", item, current: item.title });
  }
  function openRenameRun(run: TrainingRunSummary) {
    const current = getTrainingRunDisplayTitle(run);
    setRenameDraft(current);
    setRenamingTarget({ kind: "run", run, current });
  }
  // Closes first: the handler writes the title itself, which would leave the draft stale.
  function regenerateRenamingChatTitle(item: SidebarItem) {
    setRenamingTarget(null);
    void regenerateChatTitleWithToast(item);
  }
  async function commitRename() {
    const target = renamingTarget;
    if (!target || !renameDirty) return;
    setRenamingTarget(null);
    if (target.kind === "chat") {
      setPendingRename({ id: target.item.id, title: renameTrimmed });
      try {
        await renameChatItem(target.item, renameTrimmed);
      } catch (err) {
        setPendingRename(null);
        toast.error(translate("shell.toast.failedToRenameChat"), {
          description: err instanceof Error ? err.message : undefined,
        });
      }
      return;
    }
    try {
      const updated = await renameTrainingRun(target.run.id, nextRunDisplayName);
      emitTrainingRunUpdated(updated);
    } catch (err) {
      toast.error(translate("shell.toast.failedToRenameRun"), {
        description: err instanceof Error ? err.message : undefined,
      });
    }
  }

  type DeleteTarget =
    | { kind: "chat"; item: SidebarItem }
    | { kind: "chats"; items: SidebarItem[] }
    | { kind: "project"; project: ProjectRecord }
    | { kind: "projects"; projects: ProjectRecord[] }
    | { kind: "run"; run: TrainingRunSummary }
    | { kind: "clearAll" };
  const [confirmingDelete, setConfirmingDelete] =
    useState<DeleteTarget | null>(null);
  const [deleteFilesOnDelete, setDeleteFilesOnDelete] = useState(false);
  const [clearingAll, setClearingAll] = useState(false);

  /** Always through here: a stale switch would delete an unrelated sandbox. */
  function openDeleteDialog(target: DeleteTarget) {
    // Project workspaces always ask from scratch; chats follow the preference.
    const chats =
      target.kind === "chat" ||
      target.kind === "chats" ||
      target.kind === "clearAll";
    setDeleteFilesOnDelete(chats && alwaysDeleteChatFiles);
    setConfirmingDelete(target);
  }

  /** A chat in a project still has its own sandbox; deletion never touches the project workspace. */
  function deleteTargetHasFiles(target: DeleteTarget | null): boolean {
    if (!target) return false;
    return target.kind !== "run";
  }

  async function commitDelete() {
    const target = confirmingDelete;
    if (!target) return;
    const shouldDeleteProjectFiles =
      (target.kind === "project" || target.kind === "projects") &&
      deleteFilesOnDelete;
    const shouldDeleteChatFiles =
      (target.kind === "chat" ||
        target.kind === "chats" ||
        target.kind === "clearAll") &&
      deleteFilesOnDelete;
    if (target.kind === "clearAll") {
      // Stay modal until done: the backend clear is unfiltered, so a chat sent meanwhile would go too.
      setClearingAll(true);
      clearSelection();
      if (activeThreadId !== undefined) {
        useChatRuntimeStore.getState().setActiveThreadId(null);
        navigate({ to: "/chat", search: { new: createNavigationNonce() } });
      }
      try {
        await clearAllChatsWithToast({ deleteFiles: shouldDeleteChatFiles });
      } finally {
        setClearingAll(false);
        setConfirmingDelete(null);
        setDeleteFilesOnDelete(false);
      }
      return;
    }
    setConfirmingDelete(null);
    setDeleteFilesOnDelete(false);
    if (target.kind === "chat") {
      await deleteChatWithCleanup(target.item, {
        deleteFiles: shouldDeleteChatFiles,
      });
      return;
    }
    if (target.kind === "chats") {
      clearSelection();
      for (const item of target.items) {
        await deleteChatWithCleanup(item, {
          deleteFiles: shouldDeleteChatFiles,
        });
      }
      return;
    }
    if (target.kind === "projects") {
      clearSelection();
      // Only what actually went: redirecting off a project whose delete failed strands the user.
      const deletedIds = new Set<string>();
      for (const project of target.projects) {
        try {
          await deleteChatProject(project.id, {
            deleteFiles: shouldDeleteProjectFiles,
          });
          deletedIds.add(project.id);
        } catch (err) {
          toast.error("Failed to delete project", {
            description: err instanceof Error ? err.message : undefined,
          });
        }
      }
      // Unconditional: a delete that threw may still have removed chats.
      notifyChatHistoryUpdated();
      const runtimeProjectId = useChatRuntimeStore.getState().activeProjectId;
      if (
        isChatRoute &&
        ((activeProjectId !== null && deletedIds.has(activeProjectId)) ||
          (runtimeProjectId !== null && deletedIds.has(runtimeProjectId)))
      ) {
        useChatRuntimeStore.getState().setActiveProjectId(null);
        navigate({ to: "/chat", search: { new: createNavigationNonce() } });
      }
      return;
    }
    if (target.kind === "project") {
      try {
        await deleteChatProject(target.project.id, {
          deleteFiles: shouldDeleteProjectFiles,
        });
        notifyChatHistoryUpdated();
        // On a thread-only URL the project comes from the runtime store; trust it only on chat routes.
        const runtimeProjectId =
          useChatRuntimeStore.getState().activeProjectId;
        if (
          isChatRoute &&
          (activeProjectId === target.project.id ||
            runtimeProjectId === target.project.id)
        ) {
          useChatRuntimeStore.getState().setActiveProjectId(null);
          navigate({ to: "/chat", search: { new: createNavigationNonce() } });
        }
      } catch (err) {
        toast.error("Failed to delete project", {
          description: err instanceof Error ? err.message : undefined,
        });
      }
      return;
    }
    if (target.run.status === "running") {
      toast.error(t("shell.toast.cannotDeleteRunningRun"));
      return;
    }
    try {
      await deleteTrainingRun(target.run.id);
      if (selectedHistoryRunId === target.run.id) {
        setSelectedHistoryRunId(null);
      }
      emitTrainingRunDeleted(target.run.id);
    } catch (err) {
      toast.error(translate("shell.toast.failedToDeleteRun"), {
        description: err instanceof Error ? err.message : undefined,
      });
    }
  }

  async function afterCreateProject(
    project: ProjectRecord,
    { stayedOnRoute }: { stayedOnRoute: boolean },
  ) {
    const moveTarget = projectCreateMoveTarget;
    setProjectCreateMoveTarget(null);
    if (!moveTarget) {
      if (stayedOnRoute) openProject(project.id);
      return;
    }
    await moveChatToProjectFromMenu(moveTarget, project.id);
  }

  /** A project picked from a chat's "Move to". The chat is meant to show in that project's folder,
   *  so the section it is filed in lets it go once the move lands, as it does on a drop on the
   *  folder; a section would otherwise keep drawing it. Not when it was filed again meanwhile,
   *  which is the newer intent, nor while it is pinned or drawn in one list, where no folder
   *  draws it. */
  async function moveChatToProjectFromMenu(item: SidebarItem, projectId: string) {
    const store = useSidebarOrganizationStore;
    let filedSince = false;
    const stopWatching = store.subscribe((now, before) => {
      filedSince ||= now.sectionByChatId[item.id] !== before.sectionByChatId[item.id];
    });
    try {
      if (!(await moveChatToProject(item, projectId)) || filedSince) return;
      const now = store.getState();
      if (
        now.sectionByChatId[item.id] &&
        now.organizeBy === "project" &&
        !usePinnedChatsStore.getState().pinnedIds.includes(item.id)
      ) {
        setChatsSection([item.id], null);
      }
    } finally {
      stopWatching();
    }
  }

  async function moveChatToProject(
    item: SidebarItem,
    projectId: string | null,
  ): Promise<boolean> {
    if (item.projectId === projectId) return true;
    try {
      await moveChatItemToProject(item, projectId);
      if (activeThreadId === item.id) {
        useChatRuntimeStore.getState().setActiveProjectId(projectId);
      }
      return true;
    } catch (err) {
      toast.error("Failed to move chat", {
        description: err instanceof Error ? err.message : undefined,
      });
      return false;
    }
  }

  function clearChatNotifications(item: SidebarItem) {
    // Capture the unread result before Recents clears its persistent unread marker.
    const { ttsEnabled, autoReadAloud } = useVoiceSettingsStore.getState();
    useUnseenScheduledRuns.getState().openThread(
      item.type === "single" ? item.id : null,
      ttsEnabled && autoReadAloud,
    );
    clearThreadsUnread(getSidebarItemThreadIds(item));
  }

  async function copyChatItemAsMarkdown(item: SidebarItem) {
    const liveBranch = item.type === "single" ? liveThreadBranch(item.id) : undefined;
    const empty = { value: false };
    // Read inside the write: Safari drops the gesture across an await.
    const copied = await copyToClipboardFrom(async () => {
      const { buildChatItemMarkdown } = await import(
        "@/features/chat/prompt-storage/prompt-storage-dialog"
      );
      const markdown = await buildChatItemMarkdown(item, liveBranch);
      if (!markdown) {
        empty.value = true;
        throw new Error("nothing to copy");
      }
      return markdown;
    });
    if (copied) {
      toast.success("Chat copied as Markdown");
    } else if (empty.value) {
      toast.info("No exportable content.");
    } else {
      toast.error("Could not copy this chat.");
    }
  }

  async function copyChatSessionId(item: SidebarItem) {
    const threadIds = getSidebarItemThreadIds(item);
    const ids = threadIds.length > 0 ? threadIds : [item.id];
    // The chat's own history names the folder it wrote to, which is not where current membership points
    // once it has moved between projects. Same read as "Open chat folder", and the same answer when it
    // names two, whether that is a compare row's two panes or one thread that outlived a move.
    const refusal: { value: { title: string; description?: string } | null } = {
      value: null,
    };
    // Read inside the write, for the same reason as the markdown copy above.
    const copied = await copyToClipboardFrom(async () => {
      let sessionId: string | undefined;
      try {
        const distinct = await sandboxSessionIdsHolding(ids);
        if (distinct.length > 1) {
          refusal.value = {
            title: "This chat wrote to more than one folder.",
            description: "Copy the session id from a tool card instead.",
          };
          throw new Error("more than one folder");
        }
        sessionId = distinct[0];
      } catch (error) {
        refusal.value ??= {
          title: "Could not read this chat's session id.",
          description: error instanceof Error ? error.message : String(error),
        };
        throw error;
      }
      // Nothing recorded means no tool ran yet, so current membership gives the id.
      sessionId ??=
        item.type === "single" || item.projectId
          ? sandboxSessionIdFor(ids[0], item.projectId)
          : undefined;
      if (!sessionId) {
        refusal.value = { title: "This chat has no single session id" };
        throw new Error("no session id");
      }
      return sessionId;
    });
    if (copied) {
      toast.success("Session id copied");
      return;
    }
    if (refusal.value) {
      toast.error(refusal.value.title, {
        description: refusal.value.description,
      });
      return;
    }
    toast.error("Could not copy the session id.");
  }

  function openChatItem(item: SidebarItem) {
    // Archive/pin/unread act on the selection when there is one, so leaving it
    // behind would point them at rows the user just navigated away from.
    clearSelection();
    clearChatNotifications(item);
    noteViewed(item.id);
    navigateFromRow({
      to: "/chat",
      search:
        item.type === "single"
          ? {
              thread: item.id,
              ...(item.projectId ? { project: item.projectId } : {}),
            }
          : {
              compare: item.id,
              ...(item.projectId ? { project: item.projectId } : {}),
            },
    });
    closeMobileIfOpen();
  }
  // Via ref: openChatItem is render-scoped and would rewrite the store every render.
  const openChatItemRef = useRef(openChatItem);
  useEffect(() => {
    openChatItemRef.current = openChatItem;
  });
  // The sidebar unmounts on auth routes, so sign-out must reset here: the store outlives the
  // component, and the unread set and walk belong to the account that left.
  useEffect(
    () => () => useChatNavigationStore.getState().resetAccountState(),
    [],
  );
  useEffect(() => {
    const setOpenChatItem = useChatNavigationStore.getState().setOpenChatItem;
    setOpenChatItem((item) => openChatItemRef.current(item));
    return () => setOpenChatItem(null);
  }, []);

  const activeChatItem = useMemo(
    () => allChatItems.find((item) => item.id === activeThreadId) ?? null,
    [allChatItems, activeThreadId],
  );
  const withActiveChat = (fn: (item: SidebarItem) => void) => {
    if (!activeChatItem) {
      toast.info("Open a chat first");
      return;
    }
    fn(activeChatItem);
  };
  const goToChat = (pick: (state: ChatNavigationState) => SidebarItem | null) => {
    const item = pick(useChatNavigationStore.getState());
    chordTargetRef.current = item?.id ?? null;
    openChatItemById(item);
  };

  // With rows selected these act on the selection, otherwise on the open chat. Acting clears the
  // selection, so without this latch a second press would hit the open chat, which was never
  // selected. Keyed by action, so only a repeat of the same press is held back.
  const selectionActedRef = useRef<{ id: ShortcutId; at: number } | null>(null);
  const actOnSelection = (id: ShortcutId, fn: () => void) => {
    selectionActedRef.current = { id, at: Date.now() };
    fn();
  };
  const followsSelectionAction = (id: ShortcutId) => {
    const last = selectionActedRef.current;
    return (
      last?.id === id && Date.now() - last.at < SELECTION_ACTION_GRACE_MS
    );
  };
  // Projects-only selection: chat chords stand aside rather than hit the open chat.
  const projectsOnlySelected = () =>
    selectionCount === 0 && projectSelectionCount > 0;
  // A dialog leaves the sidebar mounted and inert behind it, and these chords are window-level, so
  // Settings over Chat would archive or rename the chat behind it. Asked at press time, since
  // `enabled` is read at render. Backgrounded, not "not in the foreground": reading a missing element
  // as covered would kill these chords on the mobile drawer, which unmounts.
  const sidebarCovered = () => {
    if (isSurfaceBackgrounded(SIDEBAR_SELECTOR)) return true;
    // The mobile drawer unmounts the sidebar when closed, so this check reads the app root, which
    // Radix aria-hides for a modal's life; an open drawer hides it and is the foreground.
    return (
      typeof document !== "undefined" &&
      surfaceElements(SIDEBAR_SELECTOR).length === 0 &&
      isSurfaceBackgrounded("#root")
    );
  };
  const sidebarUncovered = () => !sidebarCovered();
  useShortcut(
    "archiveChat",
    () => {
      if (projectsOnlySelected()) return;
      if (selectionCount > 0) {
        actOnSelection("archiveChat", () => void archiveSelected());
        return;
      }
      if (followsSelectionAction("archiveChat")) return;
      withActiveChat((item) => void handleArchiveThread(item));
    },
    { claims: sidebarUncovered },
  );
  useShortcut(
    "markChatUnread",
    () => {
      if (projectsOnlySelected()) return;
      if (selectionCount > 0) {
        actOnSelection("markChatUnread", markSelectedUnread);
        return;
      }
      if (followsSelectionAction("markChatUnread")) return;
      withActiveChat((item) =>
        markThreadsUnread(getSidebarItemThreadIds(item), rowIdByThreadId),
      );
    },
    { claims: sidebarUncovered },
  );
  useShortcut(
    "togglePinChat",
    () => {
      if (projectsOnlySelected()) return;
      if (selectionCount > 0) {
        actOnSelection("togglePinChat", () => pinSelected(!allSelectedPinned));
        return;
      }
      if (followsSelectionAction("togglePinChat")) return;
      withActiveChat((item) => togglePinnedChat(item.id));
    },
    { claims: sidebarUncovered },
  );
  // A selection made behind a dialog is invisible and still what the mutating chords hit once the
  // dialog closes, which is the thing those chords being guarded was meant to prevent.
  useShortcut("selectAllChats", () => selectAllChats(), {
    claims: sidebarUncovered,
  });
  useShortcut("clearChatSelection", clearSelection);
  useShortcut(
    "deleteSelectedChats",
    () => {
      if (selectionCount > 0) deleteSelected();
    },
    { claims: sidebarUncovered },
  );
  // Goes through the dialog: the open chat may be behind a collapsed section, past a folder's show
  // more, or on a route with no chat list, where an inline row pill cannot show the rename.
  useShortcut(
    "renameChat",
    () => withActiveChat((item) => openRenameChat(item)),
    { claims: sidebarUncovered },
  );
  // The clipboard is outside the app, so writing a hidden chat's contents into it from behind a
  // dialog is not something the user can take back by closing the dialog.
  useShortcut(
    "copyChatAsMarkdown",
    () => withActiveChat((item) => void copyChatItemAsMarkdown(item)),
    { claims: sidebarUncovered },
  );
  useShortcut(
    "copySessionId",
    () => withActiveChat((item) => void copyChatSessionId(item)),
    { claims: sidebarUncovered },
  );

  // Every render, so the header menu's handlers are never stale.
  useEffect(() => {
    const item = activeChatItem;
    if (!item) {
      useActiveChatMenuStore.setState({ menu: null });
      return;
    }
    const threadIds = getSidebarItemThreadIds(item);
    const pinned = pinnedIdSet.has(item.id);
    const unread = threadIds.some((threadId) => unreadThreadIds.has(threadId));
    const generating = threadIds.some((threadId) => Boolean(runningByThreadId[threadId]));
    const project = item.projectId ? projects.find((entry) => entry.id === item.projectId) : undefined;
    const sectionId = pinned ? null : (sectionByChatId[item.id] ?? null);
    const section = sectionId ? customSections.find((entry) => entry.id === sectionId) : undefined;
    useActiveChatMenuStore.setState({
      menu: {
        item,
        pinned,
        unread,
        canFork: canForkChatRow(item) && !generating && !forkInFlight,
        projects: recentProjects
          .filter((entry) => entry.id !== item.projectId)
          .slice(0, MOVE_TO_PROJECT_MAX)
          .map(({ id, name }) => ({ id, name })),
        sections: recentSections
          .filter((entry) => entry.id !== sectionId)
          .map(({ id, name }) => ({ id, name })),
        project: item.projectId
          ? { id: item.projectId, name: project?.name ?? "" }
          : null,
        section: section ? { id: section.id, name: section.name } : null,
        rename: () => openRenameChat(item),
        togglePin: () => togglePinnedChat(item.id),
        toggleUnread: () =>
          unread
            ? clearThreadsUnread(threadIds)
            : markThreadsUnread(threadIds, rowIdByThreadId),
        fork: () => void forkChatFromRow(item),
        moveToProject: (projectId) =>
          projectId === null
            ? void moveChatToProject(item, null)
            : void moveChatToProjectFromMenu(item, projectId),
        newProject: () => {
          setProjectCreateMoveTarget(item);
          setCreatingProject(true);
        },
        moveToSection: (id) => fileSectionTarget({ chatIds: [item.id] }, id),
        newSection: () => setSectionDialog({ mode: "create", chatIds: [item.id] }),
        copyMarkdown: () => void copyChatItemAsMarkdown(item),
        copySessionId: () => void copyChatSessionId(item),
        archive: () => void handleArchiveThread(item),
        sleep: sleepSupported
          ? {
              generating: item.type === "single" && generating,
              until: (at) => void sleepChats([item], { until: at }),
              whenFinished: () => void sleepChats([item], { event: "run" }),
              custom: () => setSleepDialogItems([item]),
            }
          : null,
        remove: () =>
          confirmDeleteChats
            ? openDeleteDialog({ kind: "chat", item })
            : void deleteChatWithCleanup(item, { deleteFiles: alwaysDeleteChatFiles }),
      },
    });
  });
  useEffect(() => () => useActiveChatMenuStore.setState({ menu: null }), []);

  useEffect(() => {
    useChatRowActionsStore.setState({
      actionsFor: (item) => {
        const threadIds = getSidebarItemThreadIds(item);
        const unread = threadIds.some((threadId) => unreadThreadIds.has(threadId));
        return {
          pinned: pinnedIdSet.has(item.id),
          unread,
          rename: () => openRenameChat(item),
          togglePin: () => togglePinnedChat(item.id),
          toggleUnread: () =>
            unread
              ? clearThreadsUnread(threadIds)
              : markThreadsUnread(threadIds, rowIdByThreadId),
          archive: () => void handleArchiveThread(item),
          remove: () =>
            confirmDeleteChats
              ? openDeleteDialog({ kind: "chat", item })
              : void deleteChatWithCleanup(item, { deleteFiles: alwaysDeleteChatFiles }),
        };
      },
    });
  });
  useEffect(() => () => useChatRowActionsStore.setState({ actionsFor: null }), []);

  // These four walk the list and auto-repeat; the rest are one-shot.
  useShortcut("nextChat", () => goToChat((s) => adjacentChatItem(s, 1)), {
    repeats: true,
  });
  useShortcut("previousChat", () => goToChat((s) => adjacentChatItem(s, -1)), {
    repeats: true,
  });
  // The walk holds the stack still while it runs, so a modifier held down reaches the third chat
  // back and beyond; releasing it ends the walk and puts the chat it landed on at the top.
  const walkRecentlyViewed = (delta: number) =>
    openChatItemById(useChatNavigationStore.getState().stepRecentlyViewed(delta));
  useShortcut("nextRecentlyViewedChat", () => walkRecentlyViewed(1), {
    repeats: true,
  });
  useShortcut("previousRecentlyViewedChat", () => walkRecentlyViewed(-1), {
    repeats: true,
  });
  useShortcut("nextChatNeedingAttention", () =>
    goToChat(nextAttentionChatItem),
  );
  useShortcut(
    "clearAllUnreads",
    () => {
      const state = useChatNavigationStore.getState();
      const cleared = countUnreadRows(state);
      if (state.unreadThreadIds.size === 0) {
        toast.info("No unread chats");
        return;
      }
      const threadIds = [...state.unreadThreadIds];
      const rowIds = { ...state.unreadRowIds };
      state.clearAllUnreads();
      toast.success(
        `Cleared ${cleared} unread ${cleared === 1 ? "chat" : "chats"}`,
        {
          action: {
            label: t("shell.sections.undo"),
            onClick: () =>
              useChatNavigationStore
                .getState()
                .markThreadsUnread(threadIds, rowIds),
          },
        },
      );
    },
    { claims: sidebarUncovered },
  );

  // Slots register as <Shortcut> elements: a loop of hooks would break the rules of hooks.
  const slotShortcuts = (
    <>
      {RECENT_SLOT_NUMBERS.map((slot) => (
        <Shortcut
          key={`recent-${slot}`}
          id={`goToRecentChat${slot}` as ShortcutId}
          onTrigger={() => goToChat((s) => recentChatItemAtSlot(s, slot))}
        />
      ))}
    </>
  );

  async function signOut() {
    // Multi-account Desktop signs back in with a password, and the seeded one was never shown.
    if (isTauri && isOwner) {
      // Unknown is not "no password to lose": stay signed in rather than risk a lockout.
      const status = await fetchAuthStatus().catch(() => null);
      if (!status) {
        toast.error(t("shell.navigation.logOutFailed"));
        return;
      }
      if (status.login_mode === "multi" && status.requires_password_change) {
        toast.error(t("shell.navigation.logOutNeedsPassword"));
        useSettingsDialogStore.getState().openDialog("remote-lan");
        return;
      }
    }
    if (!window.dispatchEvent(new Event(AUTH_SESSION_ENDING_EVENT, { cancelable: true }))) return;
    // Marker before the revoke, else a relaunch or failing request signs straight back in.
    if (isTauri) {
      try {
        await markDesktopSignedOut();
      } catch {
        toast.error(t("shell.navigation.logOutFailed"));
        return;
      }
    }
    // Best-effort revocation; ignore network errors so the local clear still runs.
    try {
      await logout();
    } catch {
      clearAuthTokens();
    }
    void navigate({ to: "/login" });
  }

  useShortcut("logOut", () => void signOut());

  /** Filing a pinned chat takes its pin, else Pinned keeps drawing it. */
  function fileChatsInSection(chatIds: string[], sectionId: string | null) {
    if (chatIds.length === 0) return;
    setChatsSection(chatIds, sectionId);
    if (!sectionId) return;
    const unpinned = chatIds.filter((id) => pinnedIdSet.has(id));
    setPinnedChats(unpinned, false);
    useSidebarOrganizationStore.getState().recordUnpinFilings("chat", sectionId, unpinned);
    setSectionHidden(sectionId, false);
    setCustomSectionOpen(sectionId, true);
  }

  function fileProjectsInSection(projectIds: string[], sectionId: string | null) {
    if (projectIds.length === 0) return;
    setProjectsSection(projectIds, sectionId);
    if (!sectionId) return;
    const unpinned = projectIds.filter((id) => pinnedProjectIdSet.has(id));
    for (const id of unpinned) toggleProjectPin(id);
    useSidebarOrganizationStore.getState().recordUnpinFilings("project", sectionId, unpinned);
    setSectionHidden(sectionId, false);
    setCustomSectionOpen(sectionId, true);
  }

  /** Rows go back where they came from; the toast can restore the section. */
  function removeCustomSection(section: SidebarCustomSection) {
    const undo = removeCustomSectionWithUndo(section);
    toast.success(t("shell.sections.deleted", { name: section.name }), {
      action: { label: t("shell.sections.undo"), onClick: undo },
    });
  }

  function renderSortSubmenu<T extends string>(config: {
    label: string;
    value: T;
    onChange: (next: T) => void;
    options: Array<{ value: T; key: TranslationKey }>;
  }) {
    return (
      <DropdownMenuSub>
        <DropdownMenuSubTrigger>
          <HugeiconsIcon icon={SortIcon} strokeWidth={1.75} className="size-icon" />
          <span className="min-w-0 flex-1 truncate">{config.label}</span>
        </DropdownMenuSubTrigger>
        <DropdownMenuSubContent {...sidebarSubmenuOffsets} className="unsloth-plus-menu sidebar-row-menu sidebar-menu w-44">
          <DropdownMenuRadioGroup
            value={config.value}
            onValueChange={(value) => config.onChange(value as T)}
          >
            {config.options.map((option) => (
              <DropdownMenuRadioItem key={option.value} value={option.value}>
                {t(option.key)}
              </DropdownMenuRadioItem>
            ))}
          </DropdownMenuRadioGroup>
        </DropdownMenuSubContent>
      </DropdownMenuSub>
    );
  }

  // The "..." menu on each list header carries only what that list is about, as ChatGPT does:
  // Pinned sorts pins, Projects groups the sidebar, Recents adds which sections show.
  function renderSidebarHeaderMenu(
    options: { ariaLabel: string } & (
      | { kind: "pinned" | "projects" | "recents" }
      | { kind: "section"; section: SidebarCustomSection }
    ),
  ) {
    const stayOpen = (event: Event) => event.preventDefault();
    const organizeSubmenu = (
      <DropdownMenuSub>
        <DropdownMenuSubTrigger>
          <HugeiconsIcon icon={PanelLeftIcon} strokeWidth={1.75} className="size-icon" />
          <span className="min-w-0 flex-1 truncate">
            {t("shell.organize.sidebarHeading")}
          </span>
        </DropdownMenuSubTrigger>
        <DropdownMenuSubContent {...sidebarSubmenuOffsets} className="unsloth-plus-menu sidebar-row-menu sidebar-menu w-44">
          <DropdownMenuRadioGroup
            value={organizeBy}
            onValueChange={(value) => setOrganizeBy(value as SidebarOrganizeBy)}
          >
            {ORGANIZE_OPTIONS.map((option) => (
              <DropdownMenuRadioItem key={option.value} value={option.value}>
                <HugeiconsIcon icon={option.icon} strokeWidth={1.75} className="size-icon" />
                <span className="min-w-0 flex-1 truncate">{t(option.key)}</span>
              </DropdownMenuRadioItem>
            ))}
          </DropdownMenuRadioGroup>
        </DropdownMenuSubContent>
      </DropdownMenuSub>
    );
    let body: ReactNode = null;
    if (options.kind === "pinned") {
      body = (
        <DropdownMenuRadioGroup
          value={pinnedSort}
          onValueChange={(value) => setPinnedSort(value as SidebarChatSort)}
        >
          {CHAT_SORT_OPTIONS.map((option) => (
            <DropdownMenuRadioItem key={option.value} value={option.value}>
              {t(option.key)}
            </DropdownMenuRadioItem>
          ))}
        </DropdownMenuRadioGroup>
      );
    } else if (options.kind === "projects") {
      body = (
        <>
          {organizeSubmenu}
          {renderSortSubmenu({
            label: t("shell.organize.sortChatsBy"),
            value: chatSort,
            onChange: setChatSort,
            options: CHAT_SORT_OPTIONS,
          })}
          <DropdownMenuSeparator />
          <DropdownMenuItem
            onSelect={() => {
              navigateFromRow({ to: "/projects" });
              closeMobileIfOpen();
            }}
          >
            <HugeiconsIcon icon={ProjectIcon} strokeWidth={1.75} className="size-icon" />
            <span>{t("shell.organize.projectsHome")}</span>
          </DropdownMenuItem>
        </>
      );
    } else if (options.kind === "recents") {
      body = (
        <>
          {organizeSubmenu}
          {renderSortSubmenu({
            label: t("shell.organize.sortChatsBy"),
            value: chatSort,
            onChange: setChatSort,
            options: CHAT_SORT_OPTIONS,
          })}
          {/* Pinned always shows, as it does in ChatGPT; Recents never hides, since this menu
              lives on its header. That leaves Projects and the user's own sections. */}
          {(projectsLoaded || customSections.length > 0) && (
            <>
              <DropdownMenuSeparator />
              <DropdownMenuLabel>{t("shell.organize.show")}</DropdownMenuLabel>
              {projectsLoaded && (
                <DropdownMenuCheckboxItem
                  disabled={organizeBy !== "project"}
                  checked={organizeBy === "project" && !projectsSectionHidden}
                  onCheckedChange={(on) => setSectionHidden(PROJECTS_SECTION_KEY, !on)}
                  onSelect={stayOpen}
                >
                  {t("shell.navigation.projects")}
                </DropdownMenuCheckboxItem>
              )}
              {customSections.map((candidate) => (
                <DropdownMenuCheckboxItem
                  key={candidate.id}
                  checked={!hiddenSectionSet.has(candidate.id)}
                  onCheckedChange={(on) => setSectionHidden(candidate.id, !on)}
                  onSelect={stayOpen}
                >
                  <span className="min-w-0 truncate">{candidate.name}</span>
                </DropdownMenuCheckboxItem>
              ))}
            </>
          )}
          <DropdownMenuSeparator />
          <DropdownMenuItem onSelect={() => setSectionDialog({ mode: "create" })}>
            <HugeiconsIcon icon={PlusSignIcon} strokeWidth={1.75} className="size-icon" />
            <span>{t("shell.organize.newSection")}</span>
          </DropdownMenuItem>
          <DropdownMenuSeparator />
          <DropdownMenuItem
            className="text-destructive focus:text-destructive"
            onSelect={() => openDeleteDialog({ kind: "clearAll" })}
          >
            <HugeiconsIcon icon={TrashIcon} strokeWidth={1.75} className="size-icon" />
            <span>{t("settings.chat.clearAllChats")}</span>
          </DropdownMenuItem>
        </>
      );
    } else if (options.kind === "section") {
      const { section } = options;
      const chats = (customSectionRows.get(section.id) ?? []).flatMap((row) =>
        row.kind === "chat" ? [row.item] : [],
      );
      // the whole section, not its loaded pages: unread by membership, archive after a full read
      const inSection = (rowId: string) =>
        sectionByChatId[rowId] === section.id && !pinnedIdSet.has(rowId);
      const unreadInSection = [...unreadThreadIds].filter((threadId) =>
        inSection(unreadRowIds[threadId] ?? threadId),
      );
      const sectionPages = chatRowLists[`section:${section.id}`];
      const sectionQuery = chatRowSlots[`section:${section.id}`]?.query;
      const archiveSection = async () => {
        const awake =
          sectionPages?.hasMore && sectionQuery ? await readAllSidebarRows(sectionQuery) : chats;
        const all = sectionQuery ? [...awake, ...(await readSleepingRows(sectionQuery))] : awake;
        await archiveChatItems(all);
      };
      body = (
        <>
          <DropdownMenuItem onSelect={() => setSectionDialog({ mode: "rename", section })}>
            <HugeiconsIcon icon={Settings01Icon} strokeWidth={1.75} className="size-icon" />
            <span>{t("shell.sections.edit")}</span>
          </DropdownMenuItem>
          <DropdownMenuSeparator />
          <DropdownMenuItem
            disabled={unreadInSection.length === 0}
            onSelect={() => clearThreadsUnread(unreadInSection)}
          >
            <HugeiconsIcon icon={Tick02Icon} strokeWidth={1.75} className="size-icon" />
            <span>{t("shell.sections.markAllRead")}</span>
          </DropdownMenuItem>
          <DropdownMenuItem
            disabled={chats.length === 0}
            onSelect={() => void archiveSection().catch(() => undefined)}
          >
            <HugeiconsIcon icon={ArchiveIcon} strokeWidth={1.75} className="size-icon" />
            <span>{t("shell.selection.archiveChats")}</span>
          </DropdownMenuItem>
          <DropdownMenuSeparator />
          <DropdownMenuItem onSelect={() => removeCustomSection(section)}>
            <HugeiconsIcon icon={Cancel01Icon} strokeWidth={1.75} className="size-icon" />
            <span>{t("shell.sections.remove")}</span>
          </DropdownMenuItem>
        </>
      );
    }
    return (
      // Opens out to the right from the "...", over the chat, as ChatGPT's does, rather than
      // squeezed back inside the sidebar.
      <NonModalDropdownMenu
        side="bottom"
        align="start"
        alignOffset={-6}
        sideOffset={4}
        className={cn("unsloth-plus-menu sidebar-row-menu sidebar-menu", options.kind === "pinned" ? "w-40" : "w-48")}
        trigger={(triggerRef) => (
          <button
            ref={triggerRef}
            type="button"
            aria-label={options.ariaLabel}
            className="sidebar-header-action"
          >
            {/* Share the circle's viewport; the expanded viewBox preserves the original icon size. */}
            <HugeiconsIcon icon={MoreHorizontalCenteredIcon} strokeWidth={1.75} viewBox="-4 -4 32 32" className="size-full" />
          </button>
        )}
      >
        {body}
      </NonModalDropdownMenu>
    );
  }

  function renderOrderedSection(key: string): ReactNode {
    let content: ReactNode = null;
    if (key === PINNED_SECTION_KEY) content = renderPinnedSection();
    else if (key === PROJECTS_SECTION_KEY) content = renderProjectsSection();
    else {
      const section = customSections.find((candidate) => candidate.id === key);
      if (section) content = renderCustomSection(section);
    }
    if (content === null) return null;
    return (
      <div
        data-sidebar-section={key}
        onPointerDown={(event) => startSectionDrag(event, key)}
        // Alt + arrow moves the section: keyboards never start a pointer drag.
        onKeyDown={(event) => {
          const landing = sectionKeyLanding(event, key);
          if (!landing) return;
          event.preventDefault();
          moveSection(key, landing.target, landing.edge);
        }}
        className="relative"
      >
        {content}
      </div>
    );
  }

  // The sections above Recents, each drawn by its own function so the order the user dragged
  // them into decides where it goes.
  // Pinned: folders and chats in one list, in the order they were dropped into.
  function renderPinnedSection(): ReactNode {
    // Kept while pages are filed elsewhere, so they can be dragged back.
    if (isStudioRoute || showTrainingRecents || (pinnedRows.length === 0 && pinnedPages.length === 0)) return null;
    const firstPinnedRow = pinnedRows[0];
    return (
      <Collapsible open={pinnedOpen} onOpenChange={setPinnedOpen} asChild>
        {/* While open, the next section rides up over the tail strip below, so the strip adds
            no space. */}
        <SidebarGroup className="group/sb-section group-data-[collapsible=icon]:hidden px-0 py-0 data-[state=open]:-mb-[calc(8px*var(--ui-space-scale,1))]">
          <SidebarGroupLabel
            className={cn(
              "sidebar-sticky-label sidebar-sticky-label-following group/sidebar-header gap-1",
              headerInset,
              scrolled && "is-scrolled",
            )}
            {...dnd.dropZoneProps(
              {
                section: "pinned",
                header: true,
                row: firstPinnedRow
                  ? { id: firstPinnedRow.id, kind: firstPinnedRow.kind, scope: PINNED_ORDER_SCOPE }
                  : undefined,
              },
              { closed: !pinnedOpen },
            )}
          >
            <CollapsibleTrigger className="cursor-pointer flex min-w-0 flex-1 items-center gap-1 group/sb-collap">
              Pinned
              <HugeiconsIcon icon={ChevronDownStandardIcon} className="size-3.5 opacity-0 transition-[transform,opacity] duration-200 group-hover/sb-section:opacity-100 group-hover/sb-collap:opacity-100 group-focus-visible/sb-collap:opacity-100 data-[state=open]:rotate-0 [[data-state=closed]_&]:rotate-[-90deg] [[data-state=closed]_&]:opacity-100" />
            </CollapsibleTrigger>
            {renderSidebarHeaderMenu({
              ariaLabel: t("shell.organize.sortPinnedChats"),
              kind: "pinned",
            })}
          </SidebarGroupLabel>
          <CollapsibleContent>
            {/* The space under the rows lands a drop last. */}
            <SidebarGroupContent
              className={cn(
                unrailedRowPadding,
                "relative",
                dnd.ringLit(sectionRingKey("pinned")) && DROP_INTO_CUE,
              )}
              {...dnd.dropZoneProps({ section: "pinned" })}
            >
              <SidebarMenu>
                <ProgressiveRows
                  items={pinnedRows}
                  pageSize={SIDEBAR_PAGE_SIZE}
                  mountAll
                  hasMore={chatRowLists.pinned?.hasMore}
                  onReachEnd={chatRowLists.pinned?.loadMore}
                  renderItem={(row) =>
                  row.kind === "project"
                    ? renderProjectFolderRow(row.project, {
                        scope: PINNED_ORDER_SCOPE,
                        orderedIds: pinnedRowIds,
                        selectionIds: pinnedProjectRowIds,
                        section: "pinned",
                        sort: { value: pinnedSort, set: setPinnedSort },
                      })
                    : row.kind === "page"
                      ? renderPinnedPageRow(row.page, {
                          scope: PINNED_ORDER_SCOPE,
                          orderedIds: pinnedRowIds,
                          section: "pinned",
                          sort: { value: pinnedSort, set: setPinnedSort },
                        })
                      : renderChatSidebarItem(row.item, "recent", {
                          scope: PINNED_ORDER_SCOPE,
                          ids: pinnedChatRowIds,
                          orderIds: pinnedRowIds,
                          section: "pinned",
                          sort: { value: pinnedSort, set: setPinnedSort },
                        })
                  }
                />
                {pinnedRows.length === 0 ? (
                  // Every pinned page is filed elsewhere: somewhere to drag them back to.
                  <SidebarMenuItem>
                    <p className="flex h-[calc(30px*var(--ui-space-scale,1))] items-center pl-3 pr-4 text-ui-13 leading-ui-18 tracking-nav text-nav-fg-muted">
                      {t("shell.sections.empty")}
                    </p>
                  </SidebarMenuItem>
                ) : null}
                {/* The end of the list, as somewhere to aim. A folder last in Pinned runs its
                    block to the bottom of the section, so every pixel down there is inside it
                    and a chat meant to go after the folder was filed into it instead.
                    Always drawn, never only while a row is carried: a row appearing at drag
                    start shifts every section under it after the pointer was sampled.
                    It draws its own line, since the line under the folder's last chat already
                    means "into the folder, last" and the same pixels cannot mean both. */}
                <SidebarMenuItem
                  aria-hidden
                  className={cn(
                    // z-[1]: above the next section's header, which overlaps it.
                    "relative z-[1] h-[calc(8px*var(--ui-space-scale,1))]",
                    dropCueClass(SIDEBAR_TAIL_SCOPE, "pinned"),
                  )}
                  {...dnd.dropZoneProps({
                    section: "pinned",
                    blockEnd: { scope: SIDEBAR_TAIL_SCOPE, id: "pinned" },
                  })}
                />
              </SidebarMenu>
            </SidebarGroupContent>
          </CollapsibleContent>
        </SidebarGroup>
      </Collapsible>
    );
  }

  // Drawn empty too: a new section is somewhere to drag to.
  function renderCustomSection(section: SidebarCustomSection): ReactNode {
    if (isStudioRoute || showTrainingRecents || hiddenSectionSet.has(section.id)) return null;
    const scope = customSectionScope(section.id);
    const rows = customSectionRows.get(section.id) ?? [];
    const ids = customSectionIds.get(section.id) ?? {
      rows: [],
      chats: [],
      folders: [],
    };
    const open = !collapsedSectionIds.has(section.id);
    const sort: RowSort = {
      value: section.sort,
      set: (next) => setCustomSectionSort(section.id, next),
    };
    return (
      <Collapsible
        key={section.id}
        open={open}
        onOpenChange={(next) => setCustomSectionOpen(section.id, next)}
        asChild
      >
        {/* As Pinned: while open, the next section rides up over the tail strip. */}
        <SidebarGroup
          className={cn(
            "group/sb-section group-data-[collapsible=icon]:hidden px-0 py-0",
            rows.length > 0 &&
              "data-[state=open]:-mb-[calc(8px*var(--ui-space-scale,1))]",
          )}
        >
          <SidebarGroupLabel
            className={cn(
              "sidebar-sticky-label sidebar-sticky-label-following group/sidebar-header gap-1",
              headerInset,
              scrolled && "is-scrolled",
              !open &&
                dnd.ringLit(sectionRingKey(scope)) &&
                DROP_INTO_HEADER_CUE,
            )}
            {...dnd.dropZoneProps(
              {
                section: scope,
                header: true,
                row: rows[0]
                  ? { id: rows[0].id, kind: rows[0].kind, scope }
                  : undefined,
              },
              { closed: !open },
            )}
          >
            <CollapsibleTrigger className="cursor-pointer flex min-w-0 flex-1 items-center gap-1 group/sb-collap">
              <span className="min-w-0 truncate">{section.name}</span>
              <HugeiconsIcon icon={ChevronDownStandardIcon} className="size-3.5 shrink-0 opacity-0 transition-[transform,opacity] duration-200 group-hover/sb-section:opacity-100 group-hover/sb-collap:opacity-100 group-focus-visible/sb-collap:opacity-100 data-[state=open]:rotate-0 [[data-state=closed]_&]:rotate-[-90deg] [[data-state=closed]_&]:opacity-100" />
            </CollapsibleTrigger>
            <button
              type="button"
              aria-label={t("shell.sections.newChatInSection", { name: section.name })}
              onClick={() => openNewChatInSection(section.id)}
              className="sidebar-header-action"
            >
              <HugeiconsIcon icon={PencilEdit02Icon} strokeWidth={1.75} className="size-icon" />
            </button>
            {renderSidebarHeaderMenu({
              ariaLabel: t("shell.sections.sectionOptions"),
              kind: "section",
              section,
            })}
          </SidebarGroupLabel>
          <CollapsibleContent>
            <SidebarGroupContent
              className={cn(
                unrailedRowPadding,
                "relative",
                dnd.ringLit(sectionRingKey(scope)) && DROP_INTO_CUE,
              )}
              {...dnd.dropZoneProps({ section: scope })}
            >
              <SidebarMenu>
                <ProgressiveRows
                  items={rows}
                  pageSize={SIDEBAR_PAGE_SIZE}
                  mountAll
                  hasMore={chatRowLists[`section:${section.id}`]?.hasMore}
                  onReachEnd={chatRowLists[`section:${section.id}`]?.loadMore}
                  renderItem={(row) =>
                  row.kind === "project"
                    ? renderProjectFolderRow(row.project, {
                        scope,
                        orderedIds: ids.rows,
                        selectionIds: ids.folders,
                        section: scope,
                        sort,
                      })
                    : row.kind === "page"
                      ? renderPinnedPageRow(row.page, { scope, orderedIds: ids.rows, section: scope, sort })
                      : renderChatSidebarItem(row.item, "recent", {
                          scope,
                          ids: ids.chats,
                          orderIds: ids.rows,
                          section: scope,
                          sort,
                        })
                  }
                />
                {rows.length === 0 ? (
                  <SidebarMenuItem>
                    <p className="flex h-[calc(30px*var(--ui-space-scale,1))] items-center pl-3 pr-4 text-ui-13 leading-ui-18 tracking-nav text-nav-fg-muted">
                      {t("shell.sections.empty")}
                    </p>
                  </SidebarMenuItem>
                ) : (
                  <SidebarMenuItem
                    aria-hidden
                    className={cn(
                      "relative z-[1] h-[calc(8px*var(--ui-space-scale,1))]",
                      dropCueClass(SIDEBAR_TAIL_SCOPE, scope),
                    )}
                    {...dnd.dropZoneProps({
                      section: scope,
                      blockEnd: { scope: SIDEBAR_TAIL_SCOPE, id: scope },
                    })}
                  />
                )}
              </SidebarMenu>
            </SidebarGroupContent>
          </CollapsibleContent>
        </SidebarGroup>
      </Collapsible>
    );
  }

  function renderChatListStatus(pages: SidebarRowPages | undefined, empty?: string) {
    if (!pages?.loaded || (pages.error && pages.loading)) {
      return t("chatExtras.projectSwitcher.loadingRow");
    }
    if (!pages.error) return empty;
    return (
      <button type="button" className="cursor-pointer underline" onClick={pages.retry}>
        {t("projectsPage.loadChatsFailed")}
      </button>
    );
  }

  function renderProjectsSection(): ReactNode {
    if (!projectsSectionRendered) return null;
    return (
      <Collapsible
        open={projectsOpen}
        onOpenChange={setProjectsOpen}
        asChild
      >
        <SidebarGroup className="group/sb-section group-data-[collapsible=icon]:hidden px-0 py-0">
          {/* Trigger takes the free space; the actions reveal beside it. The header also
              takes a pinned folder dragged back while the section is closed. */}
          <SidebarGroupLabel
            className={cn(
              "sidebar-sticky-label sidebar-sticky-label-following group/sidebar-header gap-1",
              headerInset,
              scrolled && "is-scrolled",
              !projectsOpen &&
                dnd.ringLit(sectionRingKey("projects")) &&
                DROP_INTO_HEADER_CUE,
            )}
            {...dnd.dropZoneProps(
              {
                section: "projects",
                header: true,
                row: visibleProjectRecords[0]
                  ? {
                      id: visibleProjectRecords[0].id,
                      kind: "project",
                      scope: PROJECT_ORDER_SCOPE,
                    }
                  : undefined,
              },
              { closed: !projectsOpen },
            )}
          >
            <CollapsibleTrigger className="cursor-pointer flex min-w-0 flex-1 items-center gap-1 group/sb-collap">
              {t("shell.navigation.projects")}
              <HugeiconsIcon icon={ChevronDownStandardIcon} className="size-3.5 opacity-0 transition-[transform,opacity] duration-200 group-hover/sb-section:opacity-100 group-hover/sb-collap:opacity-100 group-focus-visible/sb-collap:opacity-100 data-[state=open]:rotate-0 [[data-state=closed]_&]:rotate-[-90deg] [[data-state=closed]_&]:opacity-100" />
            </CollapsibleTrigger>
            <button
              type="button"
              aria-label="New project"
              onClick={() => {
                setProjectCreateMoveTarget(null);
                setCreatingProject(true);
              }}
              className="sidebar-header-action"
            >
              <HugeiconsIcon icon={PlusSignIcon} strokeWidth={1.75} className="size-icon" />
            </button>
            {renderSidebarHeaderMenu({
              ariaLabel: t("shell.organize.organizeProjects"),
              kind: "projects",
            })}
          </SidebarGroupLabel>
          <CollapsibleContent>
            <SidebarGroupContent
              className={cn(
                unrailedRowPadding,
                "relative",
                dnd.ringLit(sectionRingKey("projects")) && DROP_INTO_CUE,
              )}
              {...dnd.dropZoneProps({ section: "projects" })}
            >
              <SidebarMenu>
                <ProgressiveRows
                  items={visibleProjectRecords}
                  pageSize={SIDEBAR_PAGE_SIZE}
                  hasMore={moreProjectsUnlisted}
                  onReachEnd={listMoreProjects}
                  renderItem={(project) =>
                    renderProjectFolderRow(project, {
                      scope: PROJECT_ORDER_SCOPE,
                      orderedIds: projectRowIds,
                      section: "projects",
                      sort: { value: projectSort, set: setProjectSort },
                    })
                  }
                />
                {/* Keep an empty drop target for pinned folders. */}
                {projects.length === 0 && (projectsFailed || projectsLoading) ? (
                  <SidebarMenuItem>
                    <SidebarMenuButton
                      disabled={projectsLoading}
                      onClick={retryProjects}
                      className="h-auto px-3 text-ui-13"
                    >
                      {projectsLoading
                        ? t("chatExtras.projectSwitcher.loadingRow")
                        : `${t("chatExtras.projectSwitcher.loadFailed")}. ${t("picker.retry")}`}
                    </SidebarMenuButton>
                  </SidebarMenuItem>
                ) : visibleProjectRecords.length === 0 && (
                  <SidebarMenuItem>
                    <p className="flex h-[calc(30px*var(--ui-space-scale,1))] items-center pl-3 pr-4 text-ui-13 leading-ui-18 tracking-nav text-nav-fg-muted">
                      {t(
                        projects.length === 0
                          ? "shell.navigation.noProjects"
                          : projects.some((project) => sectionByProjectId[project.id])
                            ? "shell.navigation.allProjectsFiled"
                            : "shell.navigation.allProjectsPinned",
                      )}
                    </p>
                  </SidebarMenuItem>
                )}
                {sidebarProjectRecords.length > SIDEBAR_PROJECT_LIMIT && (
                  <SidebarMenuItem>
                    <SidebarMenuButton
                      onClick={() => {
                        setShowAllProjects((prev) => !prev);
                        setProjectPageLimit(SIDEBAR_PAGE_SIZE);
                      }}
                      className="sidebar-nav-btn h-[calc(30px*var(--ui-space-scale,1))] rounded-full pl-3 pr-4 font-medium text-nav-fg-muted!"
                    >
                      <span className="text-ui-13 leading-ui-18 tracking-nav">
                        {t(
                          showAllProjects
                            ? "shell.navigation.showLess"
                            : "shell.navigation.showMore",
                        )}
                      </span>
                    </SidebarMenuButton>
                  </SidebarMenuItem>
                )}
              </SidebarMenu>
            </SidebarGroupContent>
          </CollapsibleContent>
        </SidebarGroup>
      </Collapsible>
    );
  }

  function fileSectionTarget(target: SectionTarget, sectionId: string | null) {
    fileChatsInSection(target.chatIds ?? [], sectionId);
    fileProjectsInSection(target.projectIds ?? [], sectionId);
    if (target.selection) clearSelection();
  }

  function renderSectionItems(
    P: RowMenuParts,
    config: {
      target: SectionTarget;
      /** A pinned row reports none: filing it back into its section is how it returns. */
      current: string | null;
      anyFiled: boolean;
      heading?: boolean;
    },
  ) {
    const { target } = config;
    const leaving = config.current
      ? customSections.find((section) => section.id === config.current)
      : undefined;
    const destinations = recentSections.filter((section) => section.id !== config.current);
    return (
      <>
        {config.heading && <P.Label>{t("shell.sections.sectionsHeading")}</P.Label>}
        <P.Item
          onSelect={() =>
            setSectionDialog({
              mode: "create",
              chatIds: target.chatIds,
              projectIds: target.projectIds,
            })
          }
        >
          <HugeiconsIcon icon={PlusSignIcon} strokeWidth={1.75} className="size-icon" />
          <span>{t("shell.sections.newSection")}</span>
        </P.Item>
        {destinations.length > 0 && (
          <div className={MOVE_TO_LIST}>
            {destinations.map((section) => (
              <P.Item
                key={section.id}
                onSelect={() => fileSectionTarget(target, section.id)}
              >
                <HugeiconsIcon icon={LayerIcon} strokeWidth={1.75} className="size-icon" />
                <span className="truncate">{section.name}</span>
              </P.Item>
            ))}
          </div>
        )}
        {/* An action, so only where there is something to undo: greyed out it read as a label.
            It names the section, unless a selection is spread over several. */}
        {config.anyFiled && (
          <P.Item onSelect={() => fileSectionTarget(target, null)}>
            <HugeiconsIcon icon={Cancel01Icon} strokeWidth={1.75} className="size-icon" />
            <span className="truncate">
              {leaving
                ? t("shell.sections.removeFrom", { name: leaving.name })
                : t("shell.sections.removeFromSection")}
            </span>
          </P.Item>
        )}
      </>
    );
  }

  /** "Section" for rows that only sections take: a folder, or a selection. A chat's own menu
   *  has "Move to", which adds its projects. */
  function renderSectionSubmenu(
    P: RowMenuParts,
    config: {
      target: SectionTarget;
      current: string | null;
      anyFiled: boolean;
    },
  ) {
    return (
      <P.Sub>
        <P.SubTrigger>
          <HugeiconsIcon icon={LayerIcon} strokeWidth={1.75} className="size-icon" />
          <span>{t("shell.sections.section")}</span>
        </P.SubTrigger>
        <P.SubContent
          {...sidebarSubmenuOffsets}
          className={cn("unsloth-plus-menu sidebar-row-menu sidebar-menu w-52", MOVE_TO_MENU)}
        >
          {renderSectionItems(P, config)}
        </P.SubContent>
      </P.Sub>
    );
  }

  function renderBulkSectionSubmenu(kind: "chat" | "project", ids: string[]) {
    const assignments = kind === "chat" ? sectionByChatId : sectionByProjectId;
    const pinned = kind === "chat" ? pinnedIdSet : pinnedProjectIdSet;
    const sections = new Set(ids.map((id) => (pinned.has(id) ? null : assignments[id] ?? null)));
    return renderSectionSubmenu(CONTEXT_ROW_MENU, {
      target:
        kind === "chat"
          ? { chatIds: ids, selection: true }
          : { projectIds: ids, selection: true },
      current: sections.size === 1 ? [...sections][0] : null,
      anyFiled: ids.some((id) => !pinned.has(id) && Boolean(assignments[id])),
    });
  }

  function renderProjectContextMenu(project: ProjectRecord) {
    if (projectSelectionCount <= 1) {
      return (
        <ContextMenuContent className="unsloth-plus-menu sidebar-row-menu sidebar-menu menu-flat-destructive w-52">
          {renderProjectRowMenuItems(project, CONTEXT_ROW_MENU)}
        </ContextMenuContent>
      );
    }
    return (
      <ContextMenuContent className="unsloth-plus-menu sidebar-row-menu sidebar-menu menu-flat-destructive w-48">
        {projectSelectionCount > 1 && (
          <ContextMenuLabel>
            {t("shell.selection.countSelected", {
              count: projectSelectionCount,
            })}
          </ContextMenuLabel>
        )}
        <ContextMenuItem
          onSelect={() => pinSelectedProjects(!allSelectedProjectsPinned)}
        >
          <HugeiconsIcon icon={allSelectedProjectsPinned ? PinOffIcon : PinIcon} strokeWidth={1.75} className="size-icon" />
          <span>
            {allSelectedProjectsPinned
              ? t("shell.selection.unpinProjects")
              : t("shell.selection.pinProjects")}
          </span>
        </ContextMenuItem>
        {renderBulkSectionSubmenu(
          "project",
          selectedProjectRecords.map((selected) => selected.id),
        )}
        <ContextMenuSeparator />
        <ContextMenuItem
          variant="destructive"
          onSelect={() => deleteSelectedProjects()}
        >
          <HugeiconsIcon icon={TrashIcon} strokeWidth={1.75} className="size-icon" />
          <span>{t("shell.selection.deleteProjects")}</span>
        </ContextMenuItem>
      </ContextMenuContent>
    );
  }

  /** A chat row's right-click menu, on the same terms as a folder's: the row's own menu for
   *  one row, the bulk actions for a selection of several. */
  function renderChatContextMenu(item: SidebarItem) {
    if (selectionCount <= 1) {
      return (
        <ContextMenuContent className="unsloth-plus-menu sidebar-row-menu sidebar-menu menu-flat-destructive w-52">
          {renderChatRowMenuItems(item, CONTEXT_ROW_MENU)}
        </ContextMenuContent>
      );
    }
    return (
      <ContextMenuContent className="unsloth-plus-menu sidebar-row-menu sidebar-menu menu-flat-destructive w-48">
        {selectionCount > 1 && (
          <ContextMenuLabel>
            {t("shell.selection.countSelected", { count: selectionCount })}
          </ContextMenuLabel>
        )}
        <ContextMenuItem onSelect={() => pinSelected(!allSelectedPinned)}>
          <HugeiconsIcon icon={allSelectedPinned ? PinOffIcon : PinIcon} strokeWidth={1.75} className="size-icon" />
          <span>
            {allSelectedPinned
              ? t("shell.selection.unpinChats")
              : t("shell.selection.pinChats")}
          </span>
        </ContextMenuItem>
        {renderBulkSectionSubmenu(
          "chat",
          selectedChatItems.map((selected) => selected.id),
        )}
        {renderSleepSubmenu(CONTEXT_ROW_MENU, selectedChatItems)}
        <ContextMenuItem onSelect={() => void archiveSelected()}>
          <HugeiconsIcon icon={ArchiveIcon} strokeWidth={1.75} className="size-icon" />
          <span>{t("shell.selection.archiveChats")}</span>
        </ContextMenuItem>
        <ContextMenuItem
          onSelect={() =>
            allSelectedUnread ? markSelectedRead() : markSelectedUnread()
          }
        >
          <HugeiconsIcon icon={allSelectedUnread ? ViewIcon : ViewOffSlashIcon} strokeWidth={1.75} className="size-icon" />
          <span>
            {allSelectedUnread
              ? t("shell.selection.markRead")
              : t("shell.selection.markUnread")}
          </span>
        </ContextMenuItem>
        <ContextMenuSeparator />
        <ContextMenuItem variant="destructive" onSelect={() => deleteSelected()}>
          <HugeiconsIcon icon={TrashIcon} strokeWidth={1.75} className="size-icon" />
          <span>{t("shell.selection.deleteChats")}</span>
        </ContextMenuItem>
      </ContextMenuContent>
    );
  }

  /** Every action a chat row offers. Rendered into the 3-dot dropdown and, unchanged, into
   *  the row's right-click menu, so the two never drift apart. */
  function renderChatRowMenuItems(item: SidebarItem, P: RowMenuParts) {
    const threadIds = getSidebarItemThreadIds(item);
    const isPinned = pinnedIdSet.has(item.id);
    const moveProjects = recentProjects
      .filter((project) => project.id !== item.projectId)
      .slice(0, MOVE_TO_PROJECT_MAX);
    // A compare row outside a project spans two sandboxes: no single folder to offer.
    const sandboxSessionId =
      item.type === "single" || item.projectId
        ? sandboxSessionIdFor(threadIds[0] ?? item.id, item.projectId)
        : undefined;
    const alreadyUnread = threadIds.some((threadId) =>
      unreadThreadIds.has(threadId),
    );
    // A compare row's id is the pair id while runningByThreadId is per pane thread; aggregate.
    const isGenerating =
      item.type === "compare"
        ? (item.threadIds ?? []).some((id) => Boolean(runningByThreadId[id]))
        : Boolean(runningByThreadId[item.id]);
    return (
      <>
            <P.Item
              onSelect={() => openRenameChat(item)}
            >
              <HugeiconsIcon icon={Edit03Icon} strokeWidth={1.75} className="size-icon" />
              <span>Rename</span>
            </P.Item>
            <P.Item onSelect={() => togglePinnedChat(item.id)}>
              <HugeiconsIcon icon={isPinned ? PinOffIcon : PinIcon} strokeWidth={1.75} className="size-icon" />
              <span>{isPinned ? "Unpin" : "Pin"}</span>
            </P.Item>
            <P.Item
              onSelect={() =>
                alreadyUnread
                  ? clearThreadsUnread(threadIds)
                  : markThreadsUnread(threadIds, rowIdByThreadId)
              }
            >
              <HugeiconsIcon icon={alreadyUnread ? ViewIcon : ViewOffSlashIcon} strokeWidth={1.75} className="size-icon" />
              <span>
                {alreadyUnread
                  ? t("shell.selection.markRead")
                  : t("shell.selection.markUnread")}
              </span>
            </P.Item>
            {/* Above: edits the row. Below: copies or moves the chat. */}
            <P.Separator />
            <P.Item
              disabled={!canForkChatRow(item) || isGenerating || forkInFlight}
              title="Copy this chat into a new one, from its last message"
              onSelect={() => void forkChatFromRow(item)}
            >
              <HugeiconsIcon icon={ForkIcon} strokeWidth={1.75} className="size-icon" />
              <span>{t("library.chats.menu.fork")}</span>
            </P.Item>
            {/* Projects and sections in one place: both are where the chat is kept. */}
            <P.Sub>
              <P.SubTrigger>
                <HugeiconsIcon icon={FolderExportIcon} strokeWidth={1.75} className="size-icon" />
                <span>{t("shell.sections.moveTo")}</span>
              </P.SubTrigger>
              <P.SubContent
                {...sidebarSubmenuOffsets}
                className={cn("unsloth-plus-menu sidebar-row-menu sidebar-menu w-52", MOVE_TO_MENU)}
              >
                <P.Label>{t("shell.navigation.projects")}</P.Label>
                <P.Item
                  onSelect={() => {
                    setProjectCreateMoveTarget(item);
                    setCreatingProject(true);
                  }}
                >
                  <HugeiconsIcon icon={PlusSignIcon} strokeWidth={1.75} className="size-icon" />
                  <span>New project</span>
                </P.Item>
                {moveProjects.length > 0 && (
                  <div className={MOVE_TO_LIST}>
                    {moveProjects.map((project) => (
                      <P.Item
                        key={project.id}
                        onSelect={() => void moveChatToProjectFromMenu(item, project.id)}
                      >
                        <HugeiconsIcon icon={ProjectIcon} strokeWidth={1.75} className="size-icon" />
                        <span className="truncate">{project.name}</span>
                      </P.Item>
                    ))}
                  </div>
                )}
                {/* An action, as the section's Remove is: only where there is a project to leave,
                    and named after it. */}
                {item.projectId && (
                  <P.Item onSelect={() => void moveChatToProject(item, null)}>
                    <HugeiconsIcon icon={Cancel01Icon} strokeWidth={1.75} className="size-icon" />
                    <span className="truncate">
                      {(() => {
                        const leaving = projects.find((project) => project.id === item.projectId);
                        return leaving
                          ? t("shell.sections.removeFrom", { name: leaving.name })
                          : t("shell.sections.removeFromProject");
                      })()}
                    </span>
                  </P.Item>
                )}
                <P.Separator />
                {renderSectionItems(P, {
                  target: { chatIds: [item.id] },
                  current: pinnedIdSet.has(item.id) ? null : sectionByChatId[item.id] ?? null,
                  anyFiled: !pinnedIdSet.has(item.id) && Boolean(sectionByChatId[item.id]),
                  heading: true,
                })}
              </P.SubContent>
            </P.Sub>
            {renderSleepSubmenu(P, [item])}
            {renderChatMoreSubmenu(P, item)}
            <P.Separator />
            <P.Item onSelect={() => void handleArchiveThread(item)}>
              <HugeiconsIcon icon={ArchiveIcon} strokeWidth={1.75} className="size-icon" />
              <span>Archive</span>
            </P.Item>
            <P.Item
              variant="destructive"
              onSelect={() =>
                confirmDeleteChats
                  ? openDeleteDialog({ kind: "chat", item })
                  : void deleteChatWithCleanup(item, {
                      deleteFiles: alwaysDeleteChatFiles,
                    })
              }
            >
              <HugeiconsIcon icon={TrashIcon} strokeWidth={1.75} className="size-icon" />
              <span>Delete</span>
            </P.Item>
      </>
    );
  }

  /** A pinned page row, draggable and keyboard-reorderable like a chat row. */
  function renderPinnedPageRow(
    page: PinnedPage,
    list: { scope: string; orderedIds: string[]; section: SidebarSection; sort?: RowSort },
  ): ReactNode {
    return (
      <PinnedPageRow
        key={page.id}
        page={page}
        className={cn(
          DROP_ROW_HIT,
          draggingRow?.id === page.id && "opacity-40",
          dropCueClass(list.scope, page.id),
        )}
        rowProps={{
          ...rowDragProps({
            item: { kind: "page", id: page.id, section: list.section, scope: list.scope, projectId: null },
            orderedIds: list.orderedIds,
            sort: list.sort,
          }),
          ...dnd.dropZoneProps({
            section: list.section,
            row: { id: page.id, kind: "page", scope: list.scope },
          }),
        }}
      />
    );
  }

  function renderChatSidebarItem(
    item: SidebarItem,
    variant: "project" | "recent",
    list: ChatListContext,
  ) {
    const threadIds = getSidebarItemThreadIds(item);
    const isPinned = pinnedIdSet.has(item.id);
    // A compare row outside a project spans two sandboxes: no single folder to offer.
    const sandboxSessionId =
      item.type === "single" || item.projectId
        ? sandboxSessionIdFor(threadIds[0] ?? item.id, item.projectId)
        : undefined;
    // A compare row's id is the pair id while runningByThreadId is per pane thread; aggregate.
    const isGenerating =
      item.type === "compare"
        ? (item.threadIds ?? []).some((id) => Boolean(runningByThreadId[id]))
        : Boolean(runningByThreadId[item.id]);
    // A paused queue is not activity: its entry outlives Stop, so the row would spin on.
    const hasQueuedActivity = threadIds.some((threadId) => {
      const entry = queueByThreadId[threadId];
      return Boolean(entry) && !entry.paused;
    });
    const showQueuedActivity = hasQueuedActivity && !isGenerating;
    const showWorkSpinner = isGenerating || showQueuedActivity;
    const awaitingApproval =
      isGenerating &&
      threadIds.some((threadId) => approvalWaitingElsewhere.has(threadId));
    const alreadyUnread = threadIds.some((threadId) =>
      unreadThreadIds.has(threadId),
    );
    const hasUnreadActivity =
      !isGenerating && !hasQueuedActivity && alreadyUnread;
    // A scheduled task's chat carries a clock in the same slot, once there is no news to show.
    const showScheduledMark = Boolean(item.isScheduled) && !showWorkSpinner && !hasUnreadActivity;
    const showForkMark =
      Boolean(item.isFork) && !showWorkSpinner && !hasUnreadActivity && !showScheduledMark;
    const itemClass = cn(
      variant === "project"
        ? "group/project-chat-item relative"
        : "group/recent-item relative",
      DROP_ROW_HIT,
    );
    const actionClass =
      variant === "project"
        ? "sidebar-row-action sidebar-touch-reveal group-hover/project-chat-item:opacity-100 group-hover/project-chat-item:pointer-events-auto focus-visible:opacity-100 focus-visible:pointer-events-auto"
        : "sidebar-row-action sidebar-touch-reveal group-hover/recent-item:opacity-100 group-hover/recent-item:pointer-events-auto focus-visible:opacity-100 focus-visible:pointer-events-auto";
    const buttonClass = cn(
      "sidebar-nav-btn h-[calc(30px*var(--ui-space-scale,1))] cursor-pointer rounded-full py-0 pr-4 text-ui-14p5 leading-ui-19 tracking-nav font-medium",
      variant === "project" ? "pl-[calc(39px*var(--ui-space-scale,1))]" : "pl-3",
      isPinned && variant !== "project" && "gap-[calc(8.5px*var(--ui-space-scale,1))]",
      // A spinner glyph cannot truncate, and the pin and the kebab overlay that same edge, so a
      // working row holds their room open whether or not it is hovered.
      showWorkSpinner ? "pr-16" : hasUnreadActivity || showForkMark ? "pr-9" : showScheduledMark ? "pr-7" : undefined,
      // Coarse pointers reveal the actions permanently, so the spinner drops back beside
      // them (right-16, ending 78px in) and the title has to clear that, not just pr-16.
      showWorkSpinner && "[@media(pointer:coarse)]:pr-[calc(78px*var(--ui-space-scale,1))]",
      variant === "project"
        ? showWorkSpinner
          ? undefined
          : // Room for the pin quick-action plus the kebab, and the same room with the menu open:
            // a narrower gutter there let the title run under them.
            "group-hover/project-chat-item:pr-14 [&:has(~.sidebar-row-action[data-state=open])]:pr-14 [@media(pointer:coarse)]:pr-14"
        : showWorkSpinner
          ? undefined
          : // A chat row carries a pin and a kebab, so reserve the room for both on hover and
            // while the menu is open.
            "group-hover/recent-item:pr-16 [&:has(~.sidebar-row-action[data-state=open])]:pr-16 [@media(pointer:coarse)]:pr-16",
      variant === "project"
        ? "[&:has(~.sidebar-row-action:focus-visible)]:pr-14"
        : "[&:has(~.sidebar-row-action:focus-visible)]:pr-16",
    );

    return (
      <ContextMenu key={item.id}>
        <ContextMenuTrigger asChild>
          <SidebarMenuItem
            className={cn(
              itemClass,
              draggingRow?.id === item.id && "opacity-40",
              dropCueClass(list.scope, item.id),
            )}
            onContextMenu={() => list && selectForContextMenu(item, list)}
            {...rowDragProps({
              item: {
                kind: "chat",
                id: item.id,
                section: list.section,
                scope: list.scope,
                projectId: item.projectId ?? null,
              },
              orderedIds: list.orderIds ?? list.ids,
              sort: list.sort,
            })}
            {...dnd.dropZoneProps({
              section: list.section,
              row: { id: item.id, kind: "chat", scope: list.scope },
              folderId: list.folderId,
              blockEnd: list.blockEnd,
              block: list.folderId
                ? { index: list.ids.indexOf(item.id), count: list.ids.length }
                : undefined,
            })}
          >
            <SidebarMenuButton
              data-testid="recent-thread"
              data-thread-type={item.type}
              data-thread-id={item.id}
              data-generating={isGenerating ? "true" : undefined}
              // Waiting on the user is not busy.
              aria-busy={(isGenerating && !awaitingApproval) || undefined}
              isActive={activeThreadId === item.id}
              data-selected={selectedChatIds.has(item.id) ? "true" : undefined}
              className={buttonClass}
              onClick={(event) => {
                if (list && handleSelectionClick(event, item, list)) return;
                openChatItem(item);
              }}
              // The chat opens on the first click and the rename dialog on the second.
              onDoubleClick={(event) => {
                event.preventDefault();
                event.stopPropagation();
                openRenameChat(item);
              }}
            >
              {isPinned && variant !== "project" && (
                <HugeiconsIcon icon={MessageCircleIcon} strokeWidth={1.75} className="size-icon! shrink-0" />
              )}
              {item.type !== "compare" && !(isPinned && variant !== "project") ? (
                <Suspense fallback={null}>
                  <CharacterChatMark threadId={item.id} />
                </Suspense>
              ) : null}
              <span className="truncate">
                {pendingRename?.id === item.id ? pendingRename.title : item.title}
              </span>
              {/* The mark and the dot sit outside the button, so its name carries them. */}
              {awaitingApproval ? (
                <span className="sr-only"> {translate("shell.navigation.chatAwaitingApproval")}</span>
              ) : hasUnreadActivity ? (
                <span className="sr-only"> {translate("shell.navigation.chatUnread")}</span>
              ) : null}
            </SidebarMenuButton>
            {showWorkSpinner ? (
              // Anchored, not laid out: right-4 matches the nav spinner column regardless of pr-16.
              <span
                className={cn(
                  "pointer-events-none absolute right-4 top-1/2 z-10 -translate-y-1/2 transition-opacity",
                  // Touch reveals the pin and kebab for good, so there is nothing to fade
                  // behind: sit left of them instead, where this used to be.
                  "[@media(pointer:coarse)]:right-16",
                  variant === "project"
                    ? "group-hover/project-chat-item:opacity-0 [&:has(~.sidebar-row-action[data-state=open])]:opacity-0 [&:has(~.sidebar-row-action:focus-visible)]:opacity-0"
                    : "group-hover/recent-item:opacity-0 [&:has(~.sidebar-row-action[data-state=open])]:opacity-0 [&:has(~.sidebar-row-action:focus-visible)]:opacity-0",
                )}
              >
                {awaitingApproval ? (
                  <ApprovalMark testId="chat-row-approval" className="size-3.5" />
                ) : (
                  <Spinner
                    data-testid="chat-row-spinner"
                    // role="status" + label: announced, not motion-only.
                    label={
                      isGenerating
                        ? translate("shell.navigation.chatGenerating")
                        : "Queued"
                    }
                    className="size-3.5 shrink-0 text-muted-foreground"
                  />
                )}
              </span>
            ) : null}
            {hasUnreadActivity ? (
              // Same box and anchor as the spinner, so both share one column.
              <span
                className={cn(
                  "pointer-events-none absolute right-4 top-1/2 z-10 flex size-3.5 -translate-y-1/2 items-center justify-center text-muted-foreground transition-opacity",
                  variant === "project"
                    ? "group-hover/project-chat-item:opacity-0 [&:has(~.sidebar-row-action[data-state=open])]:opacity-0 [&:has(~.sidebar-row-action:focus-visible)]:opacity-0"
                    : "group-hover/recent-item:opacity-0 [&:has(~.sidebar-row-action[data-state=open])]:opacity-0 [&:has(~.sidebar-row-action:focus-visible)]:opacity-0",
                )}
                aria-hidden
              >
                {/* Accent, not a warning colour: a finished reply is news, not a fault. */}
                <span className="size-2 rounded-full bg-primary" />
              </span>
            ) : null}
            {showScheduledMark ? (
              <span
                role="img"
                aria-label={translate("scheduledTasks.chatMark")}
                className={cn(
                  "pointer-events-none absolute right-2 top-1/2 z-10 flex size-4 -translate-y-1/2 items-center justify-center text-muted-foreground transition-opacity",
                  variant === "project"
                    ? "group-hover/project-chat-item:opacity-0 [&:has(~.sidebar-row-action[data-state=open])]:opacity-0 [&:has(~.sidebar-row-action:focus-visible)]:opacity-0"
                    : "group-hover/recent-item:opacity-0 [&:has(~.sidebar-row-action[data-state=open])]:opacity-0 [&:has(~.sidebar-row-action:focus-visible)]:opacity-0",
                )}
              >
                <HugeiconsIcon icon={Clock01Icon} strokeWidth={1.75} className="size-3.5" />
              </span>
            ) : null}
            {showForkMark ? (
              // In the trailing column the spinner uses, and yields it to the pin and kebab like the unread dot.
              <span
                role="img"
                aria-label="Forked chat"
                className={cn(
                  "pointer-events-none absolute right-4 top-1/2 z-10 flex -translate-y-1/2 text-muted-foreground transition-opacity [@media(pointer:coarse)]:hidden",
                  variant === "project"
                    ? "group-hover/project-chat-item:opacity-0 [&:has(~.sidebar-row-action[data-state=open])]:opacity-0 [&:has(~.sidebar-row-action:focus-visible)]:opacity-0"
                    : "group-hover/recent-item:opacity-0 [&:has(~.sidebar-row-action[data-state=open])]:opacity-0 [&:has(~.sidebar-row-action:focus-visible)]:opacity-0",
                )}
              >
                <GitBranchIcon aria-hidden={true} strokeWidth={1.75} className="size-3.5" />
              </span>
            ) : null}
            {variant === "project" && (
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  togglePinnedChat(item.id);
                }}
                aria-label={isPinned ? "Unpin chat" : "Pin chat"}
                className={cn(
                  "sidebar-row-action sidebar-touch-reveal is-unpin-action group-hover/project-chat-item:opacity-100 group-hover/project-chat-item:pointer-events-auto focus-visible:opacity-100 focus-visible:pointer-events-auto",
                  REVEAL_WITH_OPEN_MENU_PROJECT_CHAT,
                )}
              >
                <span className="sidebar-row-action-glyph">
                  <HugeiconsIcon icon={isPinned ? PinSolidIcon : PinIcon} strokeWidth={1.75} className="size-icon" />
                </span>
              </button>
            )}
            {/* Pinning is a one-click action on every chat row, not one the pinned rows alone
                offer: finding it in the menu is the slow way to do the sidebar's commonest edit. */}
            {variant === "recent" && (
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  togglePinnedChat(item.id);
                }}
                aria-label={isPinned ? "Unpin chat" : "Pin chat"}
                className={cn(
                  "sidebar-row-action sidebar-touch-reveal is-unpin-action group-hover/recent-item:opacity-100 group-hover/recent-item:pointer-events-auto focus-visible:opacity-100 focus-visible:pointer-events-auto",
                  REVEAL_WITH_OPEN_MENU_RECENT,
                )}
              >
                <span className="sidebar-row-action-glyph">
                  <HugeiconsIcon icon={isPinned ? PinSolidIcon : PinIcon} strokeWidth={1.75} className="size-icon" />
                </span>
              </button>
            )}
            <NonModalDropdownMenu
              side="bottom"
              align="start"
              sideOffset={0}
              className="unsloth-plus-menu sidebar-row-menu sidebar-menu menu-flat-destructive w-52"
              trigger={(triggerRef) => (
                <button
                  ref={triggerRef}
                  type="button"
                  onClick={(e) => e.stopPropagation()}
                  aria-label="Chat options"
                  className={actionClass}
                >
                  <span className="sidebar-row-action-glyph">
                    <HugeiconsIcon icon={MoreVerticalCenteredIcon} strokeWidth={1.75} className="size-icon" />
                  </span>
                </button>
              )}
            >
              {renderChatRowMenuItems(item, DROPDOWN_ROW_MENU)}
            </NonModalDropdownMenu>
          </SidebarMenuItem>
        </ContextMenuTrigger>
        {renderChatContextMenu(item)}
      </ContextMenu>
    );
  }

  /** One folder row and the chats under it. `order` is the list it drags within: Projects for an
   *  unpinned folder, Pinned for a pinned one, so neither renumbers the other. */
  function renderProjectRowMenuItems(
    project: ProjectRecord,
    P: RowMenuParts,
  ) {
    const isProjectPinned = pinnedProjectIdSet.has(project.id);
    // Read in full: the sidebar holds one page per folder, and none while it is collapsed.
    const archiveProjectChats = async () => {
      let all: SidebarItem[];
      try {
        all = await readAllSidebarRows(sidebarRowQuery({ projectId: project.id }));
        all.push(...(await readSleepingRows(sidebarRowQuery({ projectId: project.id }))));
      } catch (err) {
        toast.error(translate("settings.data.failedToArchiveChats"), {
          description: err instanceof Error ? err.message : undefined,
        });
        return;
      }
      await archiveChatItems(all);
    };
    return (
      <>
          <P.Item onSelect={() => openProject(project.id)}>
            <HugeiconsIcon icon={ProjectIcon} strokeWidth={1.75} className="size-icon" />
            <span>Project home</span>
          </P.Item>
          <P.Item onSelect={() => toggleProjectPin(project.id)}>
            <HugeiconsIcon icon={isProjectPinned ? PinOffIcon : PinIcon} strokeWidth={1.75} className="size-icon" />
            <span>{isProjectPinned ? "Unpin" : "Pin"}</span>
          </P.Item>
          <P.Item onSelect={() => setEditingProject(project)}>
            <HugeiconsIcon icon={Settings01Icon} strokeWidth={1.75} className="size-icon" />
            <span>Edit</span>
          </P.Item>
          <P.Separator />
          {renderSectionSubmenu(P, {
            target: { projectIds: [project.id] },
            current: pinnedProjectIdSet.has(project.id) ? null : sectionByProjectId[project.id] ?? null,
            anyFiled: !pinnedProjectIdSet.has(project.id) && Boolean(sectionByProjectId[project.id]),
          })}
          <P.Item onSelect={() => void archiveProjectChats()}>
            <HugeiconsIcon icon={ArchiveIcon} strokeWidth={1.75} className="size-icon" />
            <span>Archive chats</span>
          </P.Item>
          <P.Separator />
          <P.Item
            variant="destructive"
            onSelect={() => {
              // Start each delete with the file toggle off: Cancel closes programmatically and skips the
              openDeleteDialog({ kind: "project", project });
            }}
          >
            <HugeiconsIcon icon={TrashIcon} strokeWidth={1.75} className="size-icon" />
            <span>Delete project</span>
          </P.Item>
      </>
    );
  }

  function renderProjectFolderRow(
    project: ProjectRecord,
    order: ProjectOrderContext,
  ) {
    const projectChats =
      sortedChatsByProjectId.get(project.id) ?? [];
    const projectChatIds =
      projectChatRowIds.get(project.id) ?? [];
    // In one list the chats are already Recents rows, so the folder opens instead of toggling.
    const listsChats = organizeBy === "project";
    const expanded = listsChats && !collapsedProjectIds.has(project.id);
    const showAll = expandedChatProjectIds.has(project.id);
    const visibleChats =
      expanded && !showAll
        ? projectChats.slice(0, PROJECT_CHAT_LIMIT)
        : projectChats;
    const isProjectPinned = pinnedProjectIdSet.has(
      project.id,
    );
    const blockEnd =
      expanded && visibleChats.length > 0
        ? {
            scope: projectOrderScope(project.id),
            id: visibleChats[visibleChats.length - 1].id,
          }
        : { scope: order.scope, id: project.id };
    return (
    <Fragment key={project.id}>
    <ContextMenu>
      <ContextMenuTrigger asChild>
        <SidebarMenuItem
          className={cn(
            "group/recent-item relative",
            DROP_ROW_HIT,
            draggingRow?.id === project.id && "opacity-40",
            dropCueClass(order.scope, project.id),
            dnd.ringLit(folderRingKey(project.id)) && DROP_INTO_ROW_CUE,
          )}
          onContextMenu={() =>
            selectProjectForContextMenu(project.id)
          }
          {...rowDragProps({
            item: {
              kind: "project",
              id: project.id,
              section: order.section,
              scope: order.scope,
              projectId: null,
            },
            orderedIds: order.orderedIds,
            sort: order.sort,
          })}
          {...dnd.dropZoneProps(
            {
              section: order.section,
              row: { id: project.id, kind: "project", scope: order.scope },
              folderId: project.id,
              blockEnd,
            },
            { closed: !expanded },
          )}
        >
          <SidebarMenuButton
            isActive={activeProjectId === project.id && !activeThreadId}
            data-selected={
            selectedProjectIds.has(project.id)
              ? "true"
              : undefined
          }
          onClick={(event) => {
            if (
              handleProjectSelectionClick(
                event,
                project.id,
                order.selectionIds ?? order.orderedIds,
              )
            )
              return;
            clearSelection();
            if (listsChats) toggleProjectCollapsed(project.id);
            else openProject(project.id);
          }}
            className="sidebar-nav-btn h-[calc(33px*var(--ui-space-scale,1))] rounded-full gap-[calc(8.5px*var(--ui-space-scale,1))] pl-3 pr-2.5 font-medium group-hover/recent-item:pr-16 [&:has(~.sidebar-row-action[data-state=open])]:pr-16 [@media(pointer:coarse)]:pr-16"
          >
            <HugeiconsIcon
              icon={expanded ? Folder02Icon : ProjectIcon}
              strokeWidth={1.75}
              className="size-icon! shrink-0"
            />
            <span className="truncate text-ui-14p5 leading-ui-19 tracking-nav">{project.name}</span>
          </SidebarMenuButton>
          <button
            type="button"
            aria-label="New chat"
            onClick={(e) => {
              e.stopPropagation();
              openNewChat(project.id);
            }}
            className={cn(
              "sidebar-row-action sidebar-touch-reveal is-unpin-action group-hover/recent-item:opacity-100 group-hover/recent-item:pointer-events-auto focus-visible:opacity-100 focus-visible:pointer-events-auto",
              REVEAL_WITH_OPEN_MENU_RECENT,
            )}
          >
            <span className="sidebar-row-action-glyph">
              <HugeiconsIcon icon={PencilEdit02Icon} strokeWidth={1.75} className="size-icon" />
            </span>
          </button>
          <NonModalDropdownMenu
            side="bottom"
            align="start"
            sideOffset={0}
            className="unsloth-plus-menu sidebar-row-menu sidebar-menu menu-flat-destructive w-52"
            trigger={(triggerRef) => (
              <button
                ref={triggerRef}
                type="button"
                onClick={(e) => e.stopPropagation()}
                aria-label="Project options"
                className="sidebar-row-action sidebar-touch-reveal group-hover/recent-item:opacity-100 group-hover/recent-item:pointer-events-auto focus-visible:opacity-100 focus-visible:pointer-events-auto"
              >
                <span className="sidebar-row-action-glyph">
                  <HugeiconsIcon icon={MoreVerticalCenteredIcon} strokeWidth={1.75} className="size-icon" />
                </span>
              </button>
            )}
          >
            {renderProjectRowMenuItems(project, DROPDOWN_ROW_MENU)}
          </NonModalDropdownMenu>
        </SidebarMenuItem>
      </ContextMenuTrigger>
      {renderProjectContextMenu(project)}
    </ContextMenu>
    <MountedFolder id={project.id} onChange={setFolderMounted} />
    {expanded && (
      <ProgressiveRows
        items={visibleChats}
        pageSize={SIDEBAR_PAGE_SIZE}
        hasMore={showAll && folderPages(project.id)?.hasMore}
        onReachEnd={folderPages(project.id)?.loadMore}
        renderItem={(chat) =>
          renderChatSidebarItem(chat, "project", {
            scope: projectOrderScope(project.id),
            ids: projectChatIds,
            section: order.section,
            folderId: project.id,
            blockEnd,
            sort: { value: chatSort, set: setChatSort },
          })
        }
      />
    )}
    {expanded && projectChats.length === 0 && (
      <SidebarMenuItem
        {...dnd.dropZoneProps({ section: order.section, folderId: project.id, blockEnd })}
      >
        <p className="flex min-h-[calc(30px*var(--ui-space-scale,1))] items-center pl-9 pr-4 text-ui-13 leading-ui-18 tracking-nav text-nav-fg-muted">
          {renderChatListStatus(folderPages(project.id), t("shell.navigation.noChats"))}
        </p>
      </SidebarMenuItem>
    )}
    {expanded &&
      projectChats.length > PROJECT_CHAT_LIMIT && (
        <SidebarMenuItem
          {...dnd.dropZoneProps({ section: order.section, folderId: project.id, blockEnd })}
        >
          <SidebarMenuButton
            onClick={() => {
              if (!showAll) void folderPages(project.id)?.loadMore();
              toggleProjectShowAll(project.id);
            }}
            // Force the muted token: .sidebar-nav-btn's own color rule outweighs a plain text utility,
            // so Show more would otherwise match the chat rows.
            className="sidebar-nav-btn h-[calc(30px*var(--ui-space-scale,1))] rounded-full pl-9 pr-4 font-medium text-nav-fg-muted!"
          >
            <span className="text-ui-13 leading-ui-18 tracking-nav">
              {t(
                showAll
                  ? "shell.navigation.showLess"
                  : "shell.navigation.showMore",
              )}
            </span>
          </SidebarMenuButton>
        </SidebarMenuItem>
      )}
    </Fragment>
    );
  }

  return (
    <>
      {slotShortcuts}
    <TooltipProvider {...NAV_TOOLTIP_INTENT}>
    <Sidebar
      collapsible="icon"
      collapseToZero={isTauri}
      data-windows-glass-frame={(pinned && usesCustomTitlebar) || undefined}
      variant="sidebar"
      className={cn(
        "font-heading group-data-[collapsible=icon]:[&_[data-sidebar=sidebar]]:bg-[var(--sidebar-surface)]",
        !(usesCustomTitlebar && pinned) &&
          "[&_[data-sidebar=sidebar]]:border-r [&_[data-sidebar=sidebar]]:border-sidebar-edge dark:[&_[data-sidebar=sidebar]]:border-r-0",
      )}
    >
      <HolidayFireside />
      <SidebarHeader
        className={cn(
          "relative",
          holidayLights && "mb-[calc(6px*var(--ui-space-scale,1))] group-data-[collapsible=icon]:mb-0",
          usesCustomTitlebar
            ? "shrink-0 p-0 pt-[calc(var(--studio-content-top-inset,0px)+var(--studio-chat-header-padding-top,11px))]"
            : usesNativeMacTitlebar
              ? "shrink-0 p-0 pt-[calc(var(--studio-desktop-titlebar-height,34px)+calc(17px*var(--ui-space-scale,1)))]"
              : // The chat header's top padding, so the two rows line up.
                "pl-3 pr-3 pt-[var(--studio-chat-header-padding-top,11px)] pb-[calc(8px*var(--ui-space-scale,1))] group-data-[collapsible=icon]:px-0",
        )}
      >
        {showSidebarBrand && (
          <>
            {usesNativeMacTitlebar && !isMobile && (
              <div
                data-tauri-drag-region
                className="absolute inset-x-0 top-0 z-10 flex h-[var(--studio-desktop-titlebar-height,34px)] items-start pt-px pl-[calc(var(--studio-mac-traffic-light-inset,78px)+calc(6px*var(--ui-space-scale,1)))] select-none group-data-[collapsible=icon]:hidden"
              >
                <DesktopTitlebarNavigation
                  expanded={pinned}
                  onToggleSidebar={togglePinned}
                />
              </div>
            )}
            <div
              data-tauri-drag-region={usesNativeMacTitlebar || undefined}
              className={cn(
                "relative z-10 flex items-center gap-[calc(8.5px*var(--ui-space-scale,1))] group-data-[collapsible=icon]:hidden",
                usesDesktopTitlebar
                  ? "justify-between pl-4 pr-3"
                  : "justify-between",
                usesCustomTitlebar && "h-[var(--studio-chat-control-height,34px)]",
              )}
            >
                <Link
                  to="/chat"
                  onClick={(event) => {
                    event.preventDefault();
                    if (chatDisabled) return;
                    openNewChat(null);
                  }}
                  onPointerEnter={prefetchChatPage}
                  onFocus={prefetchChatPage}
                  className={cn(
                    "relative flex min-w-0 items-center gap-[calc(6px*var(--ui-space-scale,1))] select-none transition-opacity",
                    chatDisabled && "pointer-events-none",
                  )}
                  aria-label={t("shell.aria.home")}
                  aria-disabled={chatDisabled}
                  tabIndex={chatDisabled ? -1 : undefined}
                >
                  {/* Logo lockup follows the UI font size at half rate:
                      base + (root scale - 1) * 8px. Exact base sizes at 16px. */}
                  <img
                    src="/circle-logo-small.png"
                    alt="Unsloth"
                    className={cn(
                      "relative top-px -left-px shrink-0 rounded-full object-cover",
                      // Web Studio only; the desktop header keeps its own sizes.
                      usesDesktopTitlebar
                        ? "h-[calc(22px+0.5rem*var(--ui-font-scale,1))] w-[calc(22px+0.5rem*var(--ui-font-scale,1))]"
                        : "h-[calc(20.5px+0.5rem*var(--ui-font-scale,1))] w-[calc(20.5px+0.5rem*var(--ui-font-scale,1))]",
                    )}
                  />
                  <span className="relative -top-px truncate font-heading text-[calc(13px+0.5rem*var(--ui-font-scale,1))] font-semibold tracking-[0em] leading-tight text-black dark:text-foreground dark:tracking-[0.02em]">
                    unsloth
                  </span>
                  <span className="nav-badge ml-0.5 inline-flex shrink-0 items-center justify-center rounded-full border border-nav-beta-border px-[calc(5px*var(--ui-space-scale,1))] pt-[calc(3px*var(--ui-space-scale,1))] pb-[calc(2px*var(--ui-space-scale,1))] text-[calc(0.5rem*var(--ui-font-scale,1))] font-medium leading-none tracking-[0.04em] text-nav-fg-muted antialiased subpixel-antialiased shadow-[0_1px_2px_rgba(0,0,0,0.06)] dark:shadow-[0_1px_2px_var(--background)]">
                    {t("shell.beta")}
                  </span>
                  {holidayLights && <HolidayLights />}
                </Link>
              <div className="flex shrink-0 items-center gap-0.25">
                <Tooltip>
                  <TooltipPrimitive.Trigger asChild>
                    <button
                      type="button"
                      onClick={() => {
                        useChatSearchStore.getState().open();
                        closeMobileIfOpen();
                      }}
                      className={cn(
                        "inline-flex size-[calc(30px*var(--ui-space-scale,1))] cursor-pointer items-center justify-center rounded-[10px] text-nav-fg transition-colors hover:bg-nav-surface-hover hover:text-black dark:hover:text-white focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
                        usesDesktopTitlebar && "relative top-px",
                      )}
                      aria-label={t("shell.navigation.search")}
                    >
                      <HugeiconsIcon
                        icon={Search01Icon}
                        strokeWidth={1.75}
                        className={usesDesktopTitlebar ? "size-4" : "size-icon"}
                      />
                    </button>
                  </TooltipPrimitive.Trigger>
                  <TooltipContent
                    side="bottom"
                    sideOffset={6}
                    className="tooltip-compact flex items-center gap-1.5"
                    hidden={isMobile}
                  >
                    {t("shell.navigation.search")}
                    {searchShortcutLabel && (
                      <ShortcutKbd>
                        {searchShortcutLabel}
                      </ShortcutKbd>
                    )}
                  </TooltipContent>
                </Tooltip>
                {(isMobile || !usesDesktopTitlebar) && (
                  <Tooltip>
                    <TooltipPrimitive.Trigger asChild>
                      <button
                        type="button"
                        onClick={isMobile ? () => setOpenMobile(false) : togglePinned}
                        className="inline-flex size-[calc(30px*var(--ui-space-scale,1))] cursor-pointer items-center justify-center rounded-[10px] text-nav-icon-idle dark:text-nav-fg-muted transition-colors hover:bg-nav-surface-hover hover:text-black dark:hover:text-white focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
                        aria-label={t("shell.aria.closeSidebar")}
                      >
                        <HugeiconsIcon icon={PanelLeftIcon} strokeWidth={1.75} className="size-icon" />
                      </button>
                    </TooltipPrimitive.Trigger>
                    <TooltipContent
                      side="bottom"
                      sideOffset={6}
                      className="tooltip-compact"
                      hidden={isMobile}
                    >
                      {t("shell.aria.closeSidebar")}
                    </TooltipContent>
                  </Tooltip>
                )}
              </div>
            </div>
            {!isMobile && (!usesDesktopTitlebar || usesNativeMacTitlebar) && (
              <div className="relative z-10 hidden group-data-[collapsible=icon]:flex h-[calc(33px*var(--ui-space-scale,1))] items-start justify-center w-full pt-[calc(1px*var(--ui-space-scale,1))]">
                <Tooltip>
                  <TooltipPrimitive.Trigger asChild>
                    <button
                      type="button"
                      onClick={togglePinned}
                      className="inline-flex size-[calc(28px*var(--ui-space-scale,1))] cursor-pointer items-center justify-center rounded-full text-nav-fg transition-colors hover:bg-nav-surface-hover hover:text-black dark:hover:text-white focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
                      aria-label={t("shell.aria.openSidebar")}
                    >
                      <HugeiconsIcon icon={LayoutAlignLeftIcon} strokeWidth={1.75} className="size-icon" />
                    </button>
                  </TooltipPrimitive.Trigger>
                  <TooltipContent
                    side="right"
                    sideOffset={8}
                    className="tooltip-compact"
                  >
                    {t("shell.aria.openSidebar")}
                  </TooltipContent>
                </Tooltip>
              </div>
            )}
          </>
        )}
      </SidebarHeader>

      <SidebarGroup
        className={cn(
          "group-data-[collapsible=icon]:px-0 shrink-0 transition-[padding]",
          rowPadding,
          usesDesktopTitlebar ? "pt-[calc(11px*var(--ui-space-scale,1))]" : "pt-[calc(5px*var(--ui-space-scale,1))]",
          scrolled ? "pb-[calc(5px*var(--ui-space-scale,1))]" : "pb-px",
        )}
      >
        <SidebarGroupContent>
          <SidebarMenu>
            <NavItem
              icon={PencilEdit02Icon}
              label={
                showReturnToChat
                  ? runningChatCount > 1
                    ? t("shell.navigation.returnToChats", {
                        count: runningChatCount,
                      })
                    : t("shell.navigation.returnToChat")
                  : t("shell.navigation.newChat")
              }
              spinner={anyChatRunning && !isChatRoute}
              onIntent={prefetchChatPage}
              // On every route: the waiting row can be folded away, behind Show more, or scrolled off.
              waiting={
                anyChatWaiting
                  ? t("shell.navigation.chatAwaitingApproval")
                  : undefined
              }
              // An action, not a destination, so it never marks itself active: the active pill is the
              // hover pill, and on a blank new chat it left the row looking permanently hovered.
              active={false}
              to="/chat"
              search={
                showReturnToChat && runningTarget
                  ? runningTarget.compare
                    ? { compare: runningTarget.id }
                    : { thread: runningTarget.id }
                  : undefined
              }
              onClick={() => {
                if (showReturnToChat) {
                  if (runningTarget) {
                    navigate({
                      to: "/chat",
                      search: runningTarget.compare
                        ? { compare: runningTarget.id }
                        : { thread: runningTarget.id },
                    });
                  } else {
                    navigate({ to: "/chat" });
                  }
                  closeMobileIfOpen();
                  return;
                }
                openNewChat(null);
              }}
            />
            {/* Search sits in the header when the brand row is shown (mac/web).
                Hide this row there, but keep it in the collapsed rail. On custom
                titlebars (win/linux) there's no header button, so keep the row. */}
            <NavItem
              icon={Search01Icon}
              label={t("shell.navigation.search")}
              active={false}
              className={
                showSidebarBrand
                  ? "hidden group-data-[collapsible=icon]:block"
                  : undefined
              }
              onClick={() => {
                useChatSearchStore.getState().open();
                closeMobileIfOpen();
              }}
            />
          </SidebarMenu>
        </SidebarGroupContent>
      </SidebarGroup>

      <SidebarContent
        ref={attachScroller}
        onScroll={(e) => syncScrollState(e.currentTarget)}
        onAnimationEnd={(e) => {
          if (
            e.animationName === "collapsible-down" ||
            e.animationName === "collapsible-up"
          ) {
            syncScrollState(e.currentTarget);
          }
        }}
        className={cn(
          // pb-2 keeps the last row's rounded highlight clear of the overflow clip edge.
          "sidebar-scroll-fade gap-0 overflow-y-auto overscroll-contain min-h-0 pb-2",
          scrolled && "is-scrolled",
        )}
      >
        <SidebarGroup
          data-tour="navbar"
          className={cn(
            "group-data-[collapsible=icon]:px-0 py-0 shrink-0",
            unrailedRowPadding,
          )}
        >

          <SidebarGroupContent>
            <SidebarMenu>
              {/* Order and pin state come from Settings -> Appearance ->
                  Sidebar navigation. */}
              {inlineNavIds.map((id) => {
                const row = navRows[id];
                const rowState = resolveNavRowState(row);
                return (
                  <NavItem
                    key={id}
                    icon={row.icon}
                    label={row.label}
                    badge={row.badge}
                    active={
                      (id === "images" && imagesWorkflowsListed) ||
                      (id === "audio" && audioWorkflowsListed)
                        ? false
                        : row.active
                    }
                    disabled={rowState.disabled}
                    tooltip={
                      rowState.tooltip ??
                      (sidebarRowsLabelled ? row.description : undefined)
                    }
                    tooltipAction={rowState.pending ? undefined : row.tooltipAction}
                    alwaysTooltip={
                      rowState.pending ||
                      Boolean(row.dimmed) ||
                      (sidebarRowsLabelled && Boolean(row.description))
                    }
                    spinner={rowState.spinner}
                    testId={`nav-row-${id}`}
                    to={row.to}
                    onClick={row.onClick}
                    onIntent={row.onIntent}
                    className={cn(
                      row.className,
                      row.dimmed && "opacity-50",
                      id === "images" && "group/images-item",
                      id === "audio" && "group/audio-item",
                    )}
                    flyout={
                      sidebarRowsLabelled ||
                      rowState.disabled ||
                      rowState.pending
                        ? undefined
                        : id === "images"
                          ? (navRow) => (
                              <ImagesRailFlyout
                                label={row.label}
                                active={row.active}
                                onPick={pickImagesWorkflow}
                              >
                                {navRow}
                              </ImagesRailFlyout>
                            )
                          : id === "audio"
                            ? (navRow) => (
                                <AudioRailFlyout
                                  label={row.label}
                                  active={row.active}
                                  onPick={pickAudioWorkflow}
                                >
                                  {navRow}
                                </AudioRailFlyout>
                              )
                            : undefined
                    }
                    // Off the Images page the list is folded, so the row offers a way to open it.
                    overlay={
                      id === "images" &&
                      !row.active &&
                      sidebarRowsLabelled ? (
                        <ImagesNavDisclosure />
                      ) : id === "audio" &&
                        !row.active &&
                        sidebarRowsLabelled ? (
                        <AudioNavDisclosure />
                      ) : undefined
                    }
                  >
                    {id === "images" ? (
                      <ImagesWorkflowList
                        active={row.active}
                        collapsed={!sidebarRowsLabelled}
                        onPick={pickImagesWorkflow}
                      />
                    ) : id === "audio" ? (
                      <AudioWorkflowList
                        active={row.active}
                        collapsed={!sidebarRowsLabelled}
                        onPick={pickAudioWorkflow}
                      />
                    ) : (
                      row.children
                    )}
                  </NavItem>
                );
              })}
              {showHolidayRow && holidayPhase && (
                <NavItem
                  icon={holidayPhase === "christmas" ? GiftIcon : SnowflakeIcon}
                  label={t(
                    holidayPhase === "christmas"
                      ? "holiday.christmasNav"
                      : "holiday.winterNav",
                  )}
                  active={holidayOpen === true}
                  testId="nav-row-holiday"
                  className={cn(
                    "group/holiday-item relative",
                    holidayPhase === "christmas" && "holiday-nav-christmas",
                  )}
                  onClick={() => setHolidayOpen(true)}
                >
                  <button
                    type="button"
                    aria-label={t("holiday.hideFromSidebar")}
                    data-testid="nav-row-holiday-hide"
                    onClick={(e) => {
                      e.stopPropagation();
                      hideHolidayRow();
                    }}
                    className="sidebar-row-action pr-2.5! group-hover/holiday-item:opacity-100 group-hover/holiday-item:pointer-events-auto focus-visible:opacity-100 focus-visible:pointer-events-auto group-data-[collapsible=icon]:hidden"
                  >
                    <span className="sidebar-row-action-glyph">
                      <HugeiconsIcon
                        icon={Cancel01Icon}
                        strokeWidth={1.75}
                        className="size-4"
                      />
                    </span>
                  </button>
                </NavItem>
              )}
              {/* Unpinned destinations, behind one row. */}
              {overflowNavIds.length > 0 && (
                <SidebarMenuItem>
                  <DropdownMenu
                    open={moreOpen}
                    onOpenChange={setMoreOpen}
                    modal={false}
                  >
                    {/* Tooltip wraps the trigger: the `tooltip` prop returns a Tooltip root that asChild would miss. */}
                    <Tooltip
                      open={moreTooltipOpen && !moreOpen}
                      onOpenChange={handleMoreTooltipOpenChange}
                    >
                      <TooltipPrimitive.Trigger asChild>
                        <DropdownMenuTrigger asChild>
                          <SidebarMenuButton
                            ref={moreTriggerRef}
                            {...moreHover.trigger}
                            // Not data-state: the tooltip and menu triggers both write that one.
                            data-menu-open={moreOpen ? "true" : undefined}
                            onPointerDown={(event) => {
                              if (event.pointerType !== "mouse" || event.button !== 0 || event.ctrlKey) return;
                              event.preventDefault();
                              // An open preview never mounts again, so focus it as a click-open would.
                              if (!morePinnedOpen && moreHover.open) {
                                moreContentRef.current?.focus({ preventScroll: true });
                              }
                              setMoreOpen(!morePinnedOpen);
                            }}
                            className="sidebar-nav-btn h-[calc(33px*var(--ui-space-scale,1))] rounded-full gap-[calc(8.5px*var(--ui-space-scale,1))] pl-3 pr-2.5 font-medium group-data-[collapsible=icon]:!p-0 group-data-[collapsible=icon]:!size-[calc(28px*var(--ui-space-scale,1))] group-data-[collapsible=icon]:my-[calc(2.5px*var(--ui-space-scale,1))] group-data-[collapsible=icon]:mx-auto"
                          >
                            <HugeiconsIcon
                              icon={
                                overflowNavIds.some((id) => navRows[id].dot)
                                  ? MORE_DOTS_NOTICE_ICON
                                  : MORE_DOTS_ICON
                              }
                              strokeWidth={1.75}
                              className="size-icon! shrink-0 translate-x-0.5 group-data-[collapsible=icon]:translate-x-0 group-hover/menu-button:animate-icon-pop"
                            />
                            <span className="text-ui-14p5 leading-ui-19 tracking-nav">
                              {t("shell.navigation.more")}
                            </span>
                          </SidebarMenuButton>
                        </DropdownMenuTrigger>
                      </TooltipPrimitive.Trigger>
                      <TooltipContent
                        side="right"
                        align="center"
                        className="tooltip-compact"
                        hidden={isMobile || sidebarState !== "collapsed"}
                      >
                        {t("shell.navigation.more")}
                      </TooltipContent>
                    </Tooltip>
                    <DropdownMenuContent
                      ref={moreContentRef}
                      side="right"
                      align="start"
                      sideOffset={6}
                      className="sidebar-more-menu w-max min-w-48 max-w-72 p-1 [--icon-dot-ring:var(--popover)] dark:[--icon-dot-ring:var(--sidebar)]"
                      {...moreHover.content}
                      onPointerDownOutside={(event) => {
                        if (moreTriggerRef.current?.contains(event.target as Node)) event.preventDefault();
                      }}
                      {...moreContentFocusProps}
                      onCloseAutoFocus={(event) => {
                        const chosen = moreChosen.current;
                        moreChosen.current = false;
                        if (!chosen) {
                          event.preventDefault();
                          return;
                        }
                        moreFocusReturning.current = true;
                        queueMicrotask(() => {
                          moreFocusReturning.current = false;
                        });
                      }}
                    >
                      {overflowNavIds.map((id) => {
                        const row = navRows[id];
                        const rowState = resolveNavRowState(row);
                        if (id === "images" || id === "audio") {
                          const submenu = {
                            icon: row.icon,
                            label: row.label,
                            badge: row.badge,
                            active: row.active,
                            disabled: rowState.disabled,
                            tooltip: rowState.tooltip,
                            description: row.description,
                            spinner: rowState.spinner,
                            onIntent: row.onIntent,
                            onOpen: () => {
                              setMoreOpen(false);
                              row.onClick();
                            },
                            contentProps: {
                              ...sidebarSubmenuOffsets,
                              // portaled outside the flyout, so its hover grace must include the submenu.
                              ...moreHover.content,
                            },
                          };
                          return id === "images" ? (
                            <ImagesMoreSubmenu
                              key={id}
                              {...submenu}
                              onPick={pickImagesWorkflow}
                            />
                          ) : (
                            <AudioMoreSubmenu
                              key={id}
                              {...submenu}
                              onPick={pickAudioWorkflow}
                            />
                          );
                        }
                        return (
                          <MoreMenuItem
                            key={id}
                            icon={row.icon}
                            label={row.label}
                            badge={row.badge}
                            active={row.active}
                            disabled={rowState.disabled}
                            dimmed={row.dimmed}
                            // A menu item holds no button, but selecting it runs the same action.
                            tooltip={
                              row.tooltipAction && !rowState.pending
                                ? `${rowState.tooltip} Click to install it.`
                                : rowState.tooltip
                            }
                            description={row.description}
                            spinner={rowState.spinner}
                            newAction={row.newAction}
                            onSelect={row.onClick}
                            onIntent={row.onIntent}
                          />
                        );
                      })}
                      {/* Way out of the flyout: jump straight to the control that
                          decides what lives here vs. on the sidebar itself.
                          my-1 matches the menu's own p-1, so the gap either side
                          of the rule equals the one under the last row. */}
                      <DropdownMenuSeparator className="mx-1! my-1! h-0! border-t border-border/70 bg-transparent! dark:border-[rgb(255_255_255_/_calc(0.15*var(--contrast-edge-gain,1)))]" />
                      <DropdownMenuItem
                        onSelect={() =>
                          useSettingsDialogStore
                            .getState()
                            .openDialog("appearance", {
                              scrollTarget: "appearance-sidebar-nav",
                            })
                        }
                      >
                        <HugeiconsIcon icon={FilterHorizontalCircleIcon} strokeWidth={1.75} />
                        <span className="min-w-0 flex-1 truncate">
                          {t("shell.navigation.customizeSidebar")}
                        </span>
                      </DropdownMenuItem>
                    </DropdownMenuContent>
                  </DropdownMenu>
                </SidebarMenuItem>
              )}
            </SidebarMenu>
          </SidebarGroupContent>
        </SidebarGroup>
        {holidayOpen !== null && holidayPhase && (
          <Suspense fallback={null}>
            <HolidayDialog
              open={holidayOpen}
              onOpenChange={setHolidayOpen}
              phase={holidayPhase}
            />
          </Suspense>
        )}

        {/* Pinned, the user's sections and Projects, in the order they were dragged into.
            Recents stays last, under them all. */}
        {orderedSectionKeys.map((key) => (
          <Fragment key={key}>{renderOrderedSection(key)}</Fragment>
        ))}

        {!isStudioRoute && !showTrainingRecents && (
          <Collapsible open={chatOpen} onOpenChange={setChatOpen} asChild>
            <SidebarGroup className="group/sb-section group-data-[collapsible=icon]:hidden px-0 py-0">
              <SidebarGroupLabel
                className={cn(
                  "sidebar-sticky-label sidebar-sticky-label-following group/sidebar-header gap-1",
                  headerInset,
                  scrolled && "is-scrolled",
                  !chatOpen &&
                    dnd.ringLit(sectionRingKey("recents")) &&
                    DROP_INTO_HEADER_CUE,
                )}
                {...dnd.dropZoneProps(
                  {
                    section: "recents",
                    header: true,
                    row: sortedRecentChatItems[0]
                      ? {
                          id: sortedRecentChatItems[0].id,
                          kind: "chat",
                          scope: RECENTS_ORDER_SCOPE,
                        }
                      : undefined,
                  },
                  { closed: !chatOpen },
                )}
              >
                <CollapsibleTrigger className="cursor-pointer flex min-w-0 flex-1 items-center gap-1 group/sb-collap">
                  {t("shell.navigation.recents")}
                  <HugeiconsIcon icon={ChevronDownStandardIcon} className="size-3.5 opacity-0 transition-[transform,opacity] duration-200 group-hover/sb-section:opacity-100 group-hover/sb-collap:opacity-100 group-focus-visible/sb-collap:opacity-100 data-[state=open]:rotate-0 [[data-state=closed]_&]:rotate-[-90deg] [[data-state=closed]_&]:opacity-100" />
                </CollapsibleTrigger>
                <button
                  type="button"
                  aria-label={t("shell.navigation.newChat")}
                  onClick={() => openNewChat(null)}
                  className="sidebar-header-action"
                >
                  <HugeiconsIcon icon={PencilEdit02Icon} strokeWidth={1.75} className="size-icon" />
                </button>
                {renderSidebarHeaderMenu({
                  ariaLabel: t("shell.organize.organizeChats"),
                  kind: "recents",
                })}
              </SidebarGroupLabel>
              <CollapsibleContent>
                {/* Recents accepts drops so chats can leave folders when empty. */}
                <SidebarGroupContent
                  className={cn(
                    unrailedRowPadding,
                    "relative",
                    dnd.ringLit(sectionRingKey("recents")) && DROP_INTO_CUE,
                  )}
                  {...dnd.dropZoneProps({ section: "recents" })}
                >
                  <SidebarMenu>
                    {/* only Recents pages unfiled chats; mount its end drop after the last row. */}
                    <ProgressiveRows
                      items={sortedRecentChatItems}
                      pageSize={RECENTS_PAGE_SIZE}
                      hasMore={recentsPages?.hasMore}
                      onReachEnd={recentsPages?.loadMore}
                      renderItem={(item) =>
                        renderChatSidebarItem(item, "recent", {
                          scope: RECENTS_ORDER_SCOPE,
                          ids: recentRowIds,
                          section: "recents",
                          sort: { value: chatSort, set: setChatSort },
                        })
                      }
                      end={
                        sortedRecentChatItems.length > 0 && (
                          // the end drop matches Pinned and receives empty-sidebar drops.
                          <SidebarMenuItem
                            aria-hidden
                            className={cn(
                              "relative z-[1] h-[calc(8px*var(--ui-space-scale,1))]",
                              dropCueClass(SIDEBAR_TAIL_SCOPE, "recents"),
                            )}
                            {...dnd.dropZoneProps({
                              section: "recents",
                              blockEnd: { scope: SIDEBAR_TAIL_SCOPE, id: "recents" },
                            })}
                          />
                        )
                      }
                    />
                  </SidebarMenu>
                  {sortedRecentChatItems.length === 0 && !chatItemsLoaded && (
                    <p className="px-3 py-2 text-xs text-muted-foreground">
                      {renderChatListStatus(recentsPages)}
                    </p>
                  )}
                  {sidebarLooksEmpty &&
                    hasUnlistedChats === false && (
                      <p className="px-3 py-2 text-xs text-muted-foreground">
                        {t("shell.navigation.noChatsYet")}
                      </p>
                    )}
                </SidebarGroupContent>
              </CollapsibleContent>
            </SidebarGroup>
          </Collapsible>
        )}

        {!isStudioRoute && !showTrainingRecents && sleepingRows.length > 0 && (
          <Collapsible open={sleepingOpen} onOpenChange={setSleepingOpen} asChild>
            <SidebarGroup className="group/sb-section group-data-[collapsible=icon]:hidden px-0 py-0">
              <SidebarGroupLabel className={cn("sidebar-sticky-label sidebar-sticky-label-following", headerInset, scrolled && "is-scrolled")} asChild>
                <CollapsibleTrigger
                  data-testid="sleeping-chats-toggle"
                  aria-label={t("shell.sleep.sleepingCount", { count: sleepingRows.length })}
                  className="cursor-pointer flex w-full items-center gap-1 group/sb-collap"
                >
                  {t("shell.sleep.sleeping")}
                  <span aria-hidden className="tabular-nums opacity-70">
                    {sleepingRows.length}
                  </span>
                  <HugeiconsIcon icon={ChevronDownStandardIcon} className="size-3.5 opacity-0 transition-[transform,opacity] duration-200 group-hover/sb-section:opacity-100 group-hover/sb-collap:opacity-100 group-focus-visible/sb-collap:opacity-100 data-[state=open]:rotate-0 [[data-state=closed]_&]:rotate-[-90deg] [[data-state=closed]_&]:opacity-100" />
                </CollapsibleTrigger>
              </SidebarGroupLabel>
              <CollapsibleContent>
                <SidebarGroupContent className={unrailedRowPadding}>
                  <SidebarMenu>
                    {sleepingRows.map((item) => (
                      <SidebarMenuItem key={item.id} className="group/recent-item relative">
                        <SidebarMenuButton
                          data-testid="sleeping-thread"
                          data-thread-id={item.id}
                          isActive={activeThreadId === item.id}
                          // pr-9 holds the Wake button's room, hovered or not, so the time never sits under it.
                          className="sidebar-nav-btn h-[calc(30px*var(--ui-space-scale,1))] cursor-pointer rounded-full py-0 pl-3 pr-9 text-ui-14p5 leading-ui-19 tracking-nav font-medium"
                          onClick={() => openChatItem(item)}
                        >
                          <span className="truncate">{item.title}</span>
                          <span className="ms-auto shrink-0 ps-2 text-xs font-normal tabular-nums text-muted-foreground">
                            {item.sleepUntil
                              ? formatWakeTime(item.sleepUntil, Date.now(), locale)
                              : t("shell.sleep.untilFinished")}
                          </span>
                        </SidebarMenuButton>
                        <button
                          type="button"
                          data-testid="wake-thread"
                          title={t("shell.sleep.wake")}
                          aria-label={t("shell.sleep.wakeChat", { title: item.title })}
                          onClick={(event) => {
                            event.stopPropagation();
                            void wakeChats([item]);
                          }}
                          className="sidebar-row-action sidebar-touch-reveal group-hover/recent-item:opacity-100 group-hover/recent-item:pointer-events-auto focus-visible:opacity-100 focus-visible:pointer-events-auto"
                        >
                          <span className="sidebar-row-action-glyph">
                            <HugeiconsIcon icon={Sun03Icon} strokeWidth={1.75} className="size-icon" />
                          </span>
                        </button>
                      </SidebarMenuItem>
                    ))}
                  </SidebarMenu>
                </SidebarGroupContent>
              </CollapsibleContent>
            </SidebarGroup>
          </Collapsible>
        )}
        {sleepDialogItems !== undefined && (
          <Suspense fallback={null}>
            <SleepUntilDialog
              open={sleepDialogItems !== null}
              onOpenChange={(open) => {
                if (!open) setSleepDialogItems(null);
              }}
              onConfirm={(until) => {
                if (sleepDialogItems) void sleepChats(sleepDialogItems, { until });
              }}
            />
          </Suspense>
        )}

        {taskChat && (
          <Suspense fallback={null}>
            <TaskDialog
              task={null}
              initialProjectId={taskChat.projectId ?? null}
              chat={{ id: taskChat.id, title: taskChat.title }}
              onClose={() => setTaskChat(null)}
            />
          </Suspense>
        )}

        {showTrainingRecents && (
          <Collapsible open={runsOpen} onOpenChange={setRunsOpen} asChild>
          <SidebarGroup className="group/sb-section group-data-[collapsible=icon]:hidden px-0 py-0">
            <SidebarGroupLabel className={cn("sidebar-sticky-label sidebar-sticky-label-following", headerInset, scrolled && "is-scrolled")} asChild>
              <CollapsibleTrigger className="cursor-pointer flex w-full items-center gap-1 group/sb-collap">
                {t("shell.navigation.recents")}
                <HugeiconsIcon icon={ChevronDownStandardIcon} className="size-3.5 opacity-0 transition-[transform,opacity] duration-200 group-hover/sb-section:opacity-100 group-hover/sb-collap:opacity-100 group-focus-visible/sb-collap:opacity-100 data-[state=open]:rotate-0 [[data-state=closed]_&]:rotate-[-90deg] [[data-state=closed]_&]:opacity-100" />
              </CollapsibleTrigger>
            </SidebarGroupLabel>
            <CollapsibleContent>
              <SidebarGroupContent className={unrailedRowPadding}>
                <SidebarMenu>
                  <ProgressiveRows
                    items={runItems}
                    pageSize={SIDEBAR_PAGE_SIZE}
                    hasMore={runsHaveMore}
                    onReachEnd={loadMoreRuns}
                    renderItem={(run) => {
                    // Explicit selection wins. Otherwise highlight the active job only while the "Current Run"
                    // tab is the view, keeping Configure unhighlighted even though activeJobId stays pinned.
                    const isActiveRun =
                      selectedHistoryRunId != null
                        ? run.id === selectedHistoryRunId
                        : currentRunViewActive && run.id === activeJobId;
                    return (
                      <SidebarMenuItem
                        key={run.id}
                        className="group/run-item relative"
                      >
                        <SidebarMenuButton
                          isActive={isActiveRun}
                          className="sidebar-nav-btn h-auto flex-col items-start gap-0.5 py-[calc(5px*var(--ui-space-scale,1))] rounded-[14px] pl-3 pr-7 text-ui-14p5 tracking-nav font-medium"
                          onClick={() => {
                            setSelectedHistoryRunId(run.id);
                            if (!isStudioRoute) navigate({ to: "/studio" });
                            closeMobileIfOpen();
                          }}
                        >
                          <div className="flex w-full items-center gap-[calc(8.5px*var(--ui-space-scale,1))]">
                            <span
                              className={cn(
                                "size-1.5 shrink-0 rounded-full",
                                runStatusDotClass(run.status),
                              )}
                              aria-hidden
                            />
                            <span className="truncate">
                              {getTrainingRunDisplayTitle(run)}
                            </span>
                            <span className="ml-auto mr-0.5 shrink-0 text-ui-10 text-muted-foreground">
                              {formatRelativeShort(run.started_at)}
                            </span>
                          </div>
                          <span className="w-full truncate pl-3.5 text-xs text-muted-foreground">
                            {run.dataset_name}
                          </span>
                        </SidebarMenuButton>
                        <NonModalDropdownMenu
                          side="bottom"
                          align="end"
                          sideOffset={0}
                          className="app-user-menu menu-soft-surface menu-flat-destructive ring-0 w-44 font-heading rounded-full border-0"
                          trigger={(triggerRef) => (
                            <button
                              ref={triggerRef}
                              type="button"
                              onClick={(e) => e.stopPropagation()}
                              aria-label={t("shell.aria.runOptions")}
                              className="sidebar-row-action group-hover/run-item:opacity-100 group-hover/run-item:pointer-events-auto focus-visible:opacity-100 focus-visible:pointer-events-auto"
                            >
                              <span className="sidebar-row-action-glyph">
                                <HugeiconsIcon icon={MoreVerticalCenteredIcon} strokeWidth={1.75} className="size-icon" />
                              </span>
                            </button>
                          )}
                        >
                          <DropdownMenuItem
                            disabled={duplicateTrainingRunDisabled}
                            onSelect={() => {
                              void duplicateTrainingRun(run.id);
                              closeMobileIfOpen();
                            }}
                          >
                            <HugeiconsIcon icon={Copy01Icon} className="size-icon" />
                            <span>{t("common.duplicate")}</span>
                          </DropdownMenuItem>
                          <DropdownMenuItem onSelect={() => openRenameRun(run)}>
                            <HugeiconsIcon icon={Edit03Icon} strokeWidth={1.75} className="size-icon" />
                            <span>{t("common.rename")}</span>
                          </DropdownMenuItem>
                          <DropdownMenuItem
                            variant="destructive"
                            disabled={run.status === "running"}
                            onSelect={() =>
                              openDeleteDialog({ kind: "run", run })
                            }
                          >
                            <HugeiconsIcon icon={TrashIcon} strokeWidth={1.75} className="size-icon" />
                            <span>{t("common.delete")}</span>
                          </DropdownMenuItem>
                        </NonModalDropdownMenu>
                      </SidebarMenuItem>
                    );
                    }}
                  />
                </SidebarMenu>
              </SidebarGroupContent>
            </CollapsibleContent>
          </SidebarGroup>
          </Collapsible>
        )}
      </SidebarContent>

      <SidebarFooter
        className={cn(
          "relative pb-[calc(11px*var(--ui-space-scale,1))] group-data-[collapsible=icon]:px-0",
          unrailedRowPadding,
          // Cancels the profile button's -3px margin so 8px sits above and below it.
          showUpdateCard ? "pt-1" : "pt-[calc(3px*var(--ui-space-scale,1))] [html.client-windows_&]:pt-0",
        )}
      >
        {/* Fade above the profile box, shown only when there's more list below
            the fold; at the bottom (or short lists) it fades so the last row
            shows fully (Gemini-style). Stops at the rail: the thumb ends its
            travel in this band and a full-width gradient washed it out. */}
        <div
          ref={attachFade}
          data-slot="sidebar-footer-fade"
          aria-hidden="true"
          className={cn(
            "pointer-events-none absolute start-0 end-[var(--sidebar-rail,0px)] bottom-full transition-opacity duration-200",
            showUpdateCard ? "h-7" : "h-12",
            // data-visible is written by syncFade, not React.
            "opacity-0 data-[visible=true]:opacity-100",
          )}
        />
        <SidebarMenu className="gap-3 group-data-[collapsible=icon]:gap-1">
          {showUpdateCard && (
            <SidebarMenuItem>
              <button
                type="button"
                aria-label={t("shell.updateAvailable")}
                onClick={() => {
                  useSettingsDialogStore
                    .getState()
                    .openDialog("about", { scrollTarget: "about-updates" });
                  closeMobileIfOpen();
                }}
                className="btn-fill flex h-[calc(44px*var(--ui-space-scale,1))] w-full items-center gap-[calc(9px*var(--ui-space-scale,1))] rounded-[14px] px-2 py-[calc(3px*var(--ui-space-scale,1))] text-left transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring group-data-[collapsible=icon]:mx-auto group-data-[collapsible=icon]:h-[calc(34px*var(--ui-space-scale,1))] group-data-[collapsible=icon]:w-[calc(34px*var(--ui-space-scale,1))] group-data-[collapsible=icon]:justify-center group-data-[collapsible=icon]:gap-0 group-data-[collapsible=icon]:rounded-full group-data-[collapsible=icon]:p-0"
              >
                <span
                  aria-hidden="true"
                  className="flex size-[calc(32px*var(--ui-space-scale,1))] shrink-0 items-center justify-center group-data-[collapsible=icon]:size-full"
                >
                  <HugeiconsIcon
                    icon={BadgeInfoIcon}
                    strokeWidth={1.75}
                    className="size-[calc(21px*var(--ui-space-scale,1))] text-nav-fg"
                  />
                </span>
                <div className="flex min-w-0 flex-col gap-px leading-tight group-data-[collapsible=icon]:hidden">
                  <span className="truncate font-heading text-ui-13p5 font-semibold text-nav-fg">
                    {t("shell.updateAvailable")}
                  </span>
                  {updateVersion && (
                    <span className="truncate text-ui-11p5 text-muted-foreground">
                      v{updateVersion}
                    </span>
                  )}
                </div>
                <span
                  aria-hidden="true"
                  className="ml-auto flex size-[calc(32px*var(--ui-space-scale,1))] shrink-0 items-center justify-center text-muted-foreground group-data-[collapsible=icon]:hidden"
                >
                  <ArrowRightIcon
                    className="size-[calc(17px*var(--ui-space-scale,1))]"
                    strokeWidth={1.75}
                  />
                </span>
              </button>
            </SidebarMenuItem>
          )}
          {/* Collapsed rail has no room for the cog on the profile row, so it
              sits above the avatar instead. */}
          <NavItem
            className="hidden group-data-[collapsible=icon]:block"
            icon={Settings01Icon}
            label={t("shell.navigation.settings")}
            active={false}
            onClick={() => {
              useSettingsDialogStore.getState().openDialog();
              closeMobileIfOpen();
            }}
          />
          <SidebarMenuItem>
            <NonModalDropdownMenu
              side="top"
              align="center"
              sideOffset={8}
              className="app-user-menu sidebar-menu menu-soft-surface-up ring-0 w-[round(calc(16rem*var(--ui-space-scale,1)),1px)] rounded-xl border border-[rgb(0_0_0_/_calc(0.05*var(--contrast-edge-gain,1)))] px-2.5 py-2.5 font-heading dark:border-transparent"
              trigger={(triggerRef) => (
                <SidebarMenuButton
                  ref={triggerRef}
                  size="lg"
                  aria-label={t("shell.accountMenu", { name: displayTitle })}
                  className="sidebar-nav-btn app-user-trigger !h-[calc(44px*var(--ui-space-scale,1))] -my-[calc(3px*var(--ui-space-scale,1))] gap-[calc(9px*var(--ui-space-scale,1))] pl-2 pr-[calc(45px*var(--ui-space-scale,1))] py-[calc(3px*var(--ui-space-scale,1))] rounded-[14px] group-data-[collapsible=icon]:!size-[calc(34px*var(--ui-space-scale,1))] group-data-[collapsible=icon]:!rounded-full group-data-[collapsible=icon]:!p-0 group-data-[collapsible=icon]:mx-auto group-data-[collapsible=icon]:justify-center"
                >
                  <div className="flex shrink-0 items-center">
                    <UserAvatar
                      name={displayTitle}
                      imageUrl={avatarDataUrl}
                      size="sm"
                      className="!size-[calc(32px*var(--ui-space-scale,1))] group-data-[collapsible=icon]:!rounded-full"
                    />
                  </div>
                  {/* min-w-0 so long names truncate instead of overflowing;
                      pr on the button reserves room for the settings cog */}
                  <div className="flex min-w-0 flex-1 flex-col gap-px leading-tight group-data-[collapsible=icon]:hidden">
                    <span className="truncate font-heading text-ui-13p5 tracking-[0.025em] dark:tracking-[0.04em] font-semibold text-nav-fg">{displayTitle}</span>
                    <span className="truncate text-ui-11p5 tracking-nav text-muted-foreground">Unsloth</span>
                  </div>
                </SidebarMenuButton>
              )}
            >
              <DropdownMenuGroup>
                <DropdownMenuItem
                  onSelect={() => useSettingsDialogStore.getState().openDialog()}
                >
                  <HugeiconsIcon icon={Settings01Icon} strokeWidth={1.75} className="size-icon" />
                  <span>{t("shell.navigation.settings")}</span>
                  {settingsShortcutLabel && (
                    <DropdownMenuShortcut>
                      {settingsShortcutLabel}
                    </DropdownMenuShortcut>
                  )}
                </DropdownMenuItem>
                {/* Optional items follow the order and visibility set in
                    Appearance settings; Settings above and the block after
                    the separator are pinned. */}
                {sidebarMenu.map((item) => {
                  if (!item.visible) return null;
                  if (item.id === "api") {
                    return (
                      <DropdownMenuItem
                        key={item.id}
                        onSelect={() => {
                          navigateFromRow({ to: "/api-monitor" });
                          closeMobileIfOpen();
                        }}
                      >
                        <HugeiconsIcon icon={ApiIcon} strokeWidth={1.75} className="size-[calc(18px*var(--ui-space-scale,1))]" />
                        <span>{t("shell.navigation.api")}</span>
                      </DropdownMenuItem>
                    );
                  }
                  if (item.id === "darkMode") {
                    return (
                      <DropdownMenuItem
                        key={item.id}
                        ref={anchorRef as React.Ref<HTMLDivElement>}
                        onSelect={(e) => { e.preventDefault(); toggleTheme(); }}
                      >
                        {isDark ? <HugeiconsIcon icon={Sun03Icon} strokeWidth={1.75} className="size-icon" /> : <HugeiconsIcon icon={Moon02Icon} strokeWidth={1.75} className="size-icon" />}
                        <span>
                          {isDark
                            ? t("shell.navigation.lightMode")
                            : t("shell.navigation.darkMode")}
                        </span>
                      </DropdownMenuItem>
                    );
                  }
                  if (item.id === "guidedTour") {
                    if (!routeTourId || !tourAvailable) return null;
                    return (
                      <DropdownMenuItem
                        key={item.id}
                        onSelect={() => {
                          window.dispatchEvent(
                            new CustomEvent(TOUR_OPEN_EVENT, {
                              detail: { id: routeTourId },
                            }),
                          );
                        }}
                      >
                        <HugeiconsIcon icon={CursorInfo02Icon} strokeWidth={1.75} className="size-icon" />
                        <span>{t("shell.navigation.guidedTour")}</span>
                      </DropdownMenuItem>
                    );
                  }
                  const settingsTabId = item.id;
                  const tab = SETTINGS_TAB_MENU_ITEMS[settingsTabId];
                  return (
                    <DropdownMenuItem
                      key={item.id}
                      onSelect={() => useSettingsDialogStore.getState().openDialog(settingsTabId)}
                    >
                      <HugeiconsIcon icon={tab.icon} strokeWidth={1.75} className="size-icon" />
                      <span>{t(tab.labelKey)}</span>
                    </DropdownMenuItem>
                  );
                })}
              </DropdownMenuGroup>
              <DropdownMenuSeparator className="mx-1! my-2.5! h-0! border-t border-border/70 bg-transparent! dark:border-[rgb(255_255_255_/_calc(0.15*var(--contrast-edge-gain,1)))]" />
              <DropdownMenuSub>
                <DropdownMenuSubTrigger>
                  <HugeiconsIcon icon={HelpCircleIcon} strokeWidth={1.75} className="size-icon" />
                  <span>{t("common.help")}</span>
                </DropdownMenuSubTrigger>
                <DropdownMenuSubContent
                  {...accountSubmenuOffsets}
                  alignEnd={true}
                  className="unsloth-plus-menu sidebar-row-menu sidebar-menu w-56"
                >
                  {/* Pinned here rather than among the shortcuts above, which it can hide. */}
                  <DropdownMenuItem
                    onSelect={() =>
                      useSettingsDialogStore.getState().openDialog("appearance", {
                        scrollTarget: "appearance-profile-menu",
                      })
                    }
                  >
                    <HugeiconsIcon icon={FilterHorizontalCircleIcon} strokeWidth={1.75} className="size-icon" />
                    <span>{t("shell.navigation.customizeProfileMenu")}</span>
                  </DropdownMenuItem>
                  <DropdownMenuSeparator />
                  {HELP_GROUPS.map((group, index) => (
                    <DropdownMenuGroup key={group[0]}>
                      {index > 0 && <DropdownMenuSeparator />}
                      {group
                        .filter((action) => helpActionAvailable(action, isOwner))
                        .map((action) => (
                        <DropdownMenuItem key={action} onSelect={() => runHelpAction(action)}>
                          <HugeiconsIcon
                            icon={HELP_ITEMS[action].icon}
                            strokeWidth={1.75}
                            className="size-icon"
                          />
                          <span>{t(HELP_ITEMS[action].label)}</span>
                          {action === "help-keyboard-shortcuts" && keyboardShortcutsLabel && (
                            <DropdownMenuShortcut>{keyboardShortcutsLabel}</DropdownMenuShortcut>
                          )}
                        </DropdownMenuItem>
                      ))}
                    </DropdownMenuGroup>
                  ))}
                  <DropdownMenuSeparator />
                  <DropdownMenuItem
                    onSelect={() => useSettingsDialogStore.getState().openDialog("about")}
                  >
                    <HugeiconsIcon icon={InformationCircleIcon} strokeWidth={1.75} className="size-icon" />
                    <span>{t("shell.helpMenu.about")}</span>
                  </DropdownMenuItem>
                </DropdownMenuSubContent>
              </DropdownMenuSub>
              <DropdownMenuItem onSelect={() => void signOut()}>
                <HugeiconsIcon icon={Logout05Icon} strokeWidth={1.75} className="size-icon" />
                <span>{t("shell.navigation.logOut")}</span>
              </DropdownMenuItem>
              {!isTauri && (
                <DropdownMenuItem onSelect={() => setShutdownOpen(true)}>
                  <HugeiconsIcon icon={PowerIcon} strokeWidth={1.75} className="size-icon" />
                  <span>{t("common.shutdown")}</span>
                </DropdownMenuItem>
              )}
            </NonModalDropdownMenu>
            {/* settings cog; sibling of the trigger (buttons cannot nest),
                overlaid on the row's right edge, opens settings directly */}
            <button
              type="button"
              aria-label={t("shell.navigation.settings")}
              onClick={() => useSettingsDialogStore.getState().openDialog()}
              className="absolute right-2 top-1/2 flex size-[calc(32px*var(--ui-space-scale,1))] -translate-y-1/2 items-center justify-center rounded-[10px] text-muted-foreground transition-colors hover:bg-[rgb(0_0_0_/_calc(0.1*var(--contrast-wash-gain,1)))] hover:text-foreground dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring group-data-[collapsible=icon]:hidden"
            >
              <HugeiconsIcon
                icon={Settings01Icon}
                strokeWidth={1.5}
                className="!size-[calc(18px*var(--ui-space-scale,1))]"
              />
            </button>
          </SidebarMenuItem>
        </SidebarMenu>
      </SidebarFooter>
    </Sidebar>
    </TooltipProvider>
    <ChatSearchDialog />
    {fullInstall && (
      <FullInstallDialog
        open={fullInstallOpen}
        onOpenChange={setFullInstallOpen}
        onConfirm={() => void fullInstall.repairInstall()}
      />
    )}
    {!isTauri && (
      <ShutdownDialog
        open={shutdownOpen}
        onOpenChange={setShutdownOpen}
        onAfterShutdown={removeTrainingUnloadGuard}
      />
    )}
    <Dialog
      open={confirmingDelete !== null}
      onOpenChange={(open) => {
        if (!open && !clearingAll) {
          setConfirmingDelete(null);
          setDeleteFilesOnDelete(false);
        }
      }}
    >
      <DialogContent className="menu-flat-destructive corner-squircle dialog-soft-surface sm:max-w-md">
        <DialogHeader>
          <DialogTitle>
            {confirmingDelete?.kind === "run"
              ? t("shell.dialog.deleteRun.title")
              : confirmingDelete?.kind === "project"
                ? t("projectsPage.deleteProject")
                : confirmingDelete?.kind === "chats"
                  ? t("shell.selection.deleteTitle")
                  : confirmingDelete?.kind === "projects"
                    ? t("shell.selection.deleteProjectsTitle")
                    : confirmingDelete?.kind === "clearAll"
                      ? t("settings.chat.clearAllChats")
                      : t("shell.dialog.deleteChat.title")}
          </DialogTitle>
          <DialogDescription>
            {confirmingDelete?.kind === "run" ? (
              t("shell.dialog.deleteRun.description", {
                name: getTrainingRunDisplayTitle(confirmingDelete.run),
              })
            ) : confirmingDelete?.kind === "chat" ? (
              t("shell.dialog.deleteChat.description", {
                name: confirmingDelete.item.title,
              })
            ) : confirmingDelete?.kind === "chats" ? (
              t("shell.selection.deleteDescription", {
                count: confirmingDelete.items.length,
              })
            ) : confirmingDelete?.kind === "projects" ? (
              t("shell.selection.deleteProjectsDescription", {
                count: confirmingDelete.projects.length,
              })
            ) : confirmingDelete?.kind === "clearAll" ? (
              t("settings.chat.clearChatsConfirmDescription")
            ) : confirmingDelete?.kind === "project" ? (
              t("projectsPage.deleteProjectDescription", {
                name: confirmingDelete.project.name,
              })
            ) : null}
          </DialogDescription>
        </DialogHeader>
        {deleteTargetHasFiles(confirmingDelete) ? (
          <div className="flex items-start justify-between gap-4 rounded-lg border border-border/60 bg-muted/35 px-3 py-2.5 dark:border-transparent">
            <label htmlFor="delete-files-on-delete" className="min-w-0 space-y-1">
              <span className="block text-sm font-medium text-foreground">
                {t("shell.selection.deleteFilesLabel")}
              </span>
              <span className="block break-words text-xs leading-5 text-muted-foreground">
                {confirmingDelete?.kind === "project"
                  ? (confirmingDelete.project.rootPath ??
                    "The project workspace folder will be removed from disk.")
                  : confirmingDelete?.kind === "projects"
                    ? t("shell.selection.deleteProjectsFilesDescription")
                    : confirmingDelete?.kind === "chats" ||
                        confirmingDelete?.kind === "clearAll"
                      ? t("shell.selection.deleteFilesDescription")
                    : t("shell.selection.deleteChatFilesDescription")}
              </span>
            </label>
            <Switch
              className="mt-[var(--ui-title-cap-inset)]"
              id="delete-files-on-delete"
              checked={deleteFilesOnDelete}
              onCheckedChange={setDeleteFilesOnDelete}
              disabled={clearingAll}
              aria-label={t("shell.selection.deleteFilesLabel")}
            />
          </div>
        ) : null}
        <DialogFooter className="flex-wrap gap-2 sm:justify-end">
          <Button
            type="button"
            variant="ghost"
            disabled={clearingAll}
            onClick={() => setConfirmingDelete(null)}
          >
            {t("common.cancel")}
          </Button>
          <Button
            type="button"
            variant="destructive"
            disabled={clearingAll}
            onClick={() => void commitDelete()}
          >
            {clearingAll
              ? t("settings.chat.clearingAction")
              : deleteTargetHasFiles(confirmingDelete) && deleteFilesOnDelete
                ? "Delete all"
                : t("common.delete")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
    <Dialog
      open={renamingTarget !== null}
      onOpenChange={(open) => {
        if (!open) setRenamingTarget(null);
      }}
    >
      <DialogContent
        className="corner-squircle dialog-soft-surface sm:max-w-md"
        // Radix handles Escape before the input; don't close on IME dismissal.
        onEscapeKeyDown={(event) => {
          if (event.isComposing || event.keyCode === 229) event.preventDefault();
        }}
      >
        <DialogHeader>
          <DialogTitle>
            {renamingTarget?.kind === "run"
              ? t("shell.dialog.renameRun.title")
              : t("shell.dialog.renameChat.title")}
          </DialogTitle>
        </DialogHeader>
        <Input
          value={renameDraft}
          onChange={(event) => setRenameDraft(event.target.value)}
          {...inputImeHandlers(renameImeRef.current)}
          // Selected on open, so typing replaces the title; still ends any lost composition (#5546).
          onFocus={(event) => {
            resetInputIme(renameImeRef.current);
            event.currentTarget.select();
          }}
          onKeyDown={(event) => {
            if (imeOwnsInputKeydown(event, renameImeRef.current)) return;
            if (event.key === "Enter") {
              event.preventDefault();
              void commitRename();
            }
          }}
          autoFocus
          maxLength={120}
          placeholder={
            renamingTarget?.kind === "run"
              ? t("shell.dialog.renameRun.placeholder")
              : t("shell.dialog.renameChat.placeholder")
          }
          aria-label={
            renamingTarget?.kind === "run"
              ? t("shell.dialog.renameRun.placeholder")
              : t("shell.dialog.renameChat.placeholder")
          }
          className="focus-visible:border-input focus-visible:ring-0"
        />
        <DialogFooter className="flex-wrap gap-2 sm:justify-end">
          {renamingTarget?.kind === "chat" && (
            <Button
              type="button"
              variant="outline"
              className="sm:mr-auto"
              onClick={() => regenerateRenamingChatTitle(renamingTarget.item)}
              disabled={getSidebarItemThreadIds(renamingTarget.item).some((id) =>
                Boolean(runningByThreadId[id]),
              )}
            >
              <HugeiconsIcon icon={Refresh01Icon} strokeWidth={1.75} className="size-icon" />
              {t("library.menu.regenerateTitle")}
            </Button>
          )}
          <Button
            type="button"
            variant="ghost"
            onClick={() => setRenamingTarget(null)}
          >
            {t("common.cancel")}
          </Button>
          <Button
            type="button"
            variant="dark"
            onClick={() => void commitRename()}
            disabled={!renameDirty}
          >
            {t("common.save")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
    <NewProjectDialog
      open={creatingProject}
      onOpenChange={(open) => {
        setCreatingProject(open);
        if (!open) setProjectCreateMoveTarget(null);
      }}
      title={
        projectCreateMoveTarget
          ? t("projectDialog.create.moveTitle")
          : t("projectDialog.create.title")
      }
      submitLabel={
        projectCreateMoveTarget
          ? t("projectDialog.create.createAndMove")
          : t("projectDialog.create.title")
      }
      onCreated={afterCreateProject}
    />
    <SectionNameDialog
      open={sectionDialog !== null}
      mode={sectionDialog?.mode ?? "create"}
      initialName={sectionDialog?.mode === "rename" ? sectionDialog.section.name : ""}
      onOpenChange={(open) => {
        if (!open) setSectionDialog(null);
      }}
      onSubmit={(name) => {
        if (!sectionDialog) return;
        if (sectionDialog.mode === "rename") {
          renameCustomSection(sectionDialog.section.id, name);
          return;
        }
        const sectionId = createCustomSection(name);
        if (!sectionId) return;
        fileSectionTarget(
          {
            chatIds: sectionDialog.chatIds,
            projectIds: sectionDialog.projectIds,
            selection: Boolean(
              sectionDialog.chatIds?.length || sectionDialog.projectIds?.length,
            ),
          },
          sectionId,
        );
      }}
    />
    <EditProjectDialog
      project={editingProject}
      onOpenChange={(open) => {
        if (!open) setEditingProject(null);
      }}
      onDelete={(project) => openDeleteDialog({ kind: "project", project })}
    />
    </>
  );
}
