// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { formatDate as formatCachedDate } from "@/lib/intl-cache";
import { displayDay, useTimeFormat, withTimeFormat } from "@/lib/time-format";
import { Checkbox } from "@/components/ui/checkbox";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import {
  BulkExportItems,
  ExportFormatItems,
  type ConvExportFormat,
  type ConversationExportFormat,
  chatExportOptions,
  type ProjectRecord,
  type SidebarCustomSection,
  type SidebarItem,
  OpenChatFolderItem,
  OpenProjectFolderItem,
  canForkChatRow,
  pickAndImportChats,
  useChatNavigationStore,
  useChatRuntimeStore,
  useForkInFlight,
  compareModelDisplayName,
} from "@/features/chat";
import { useSteadyActions } from "@/hooks/use-steady-actions";
import { type TranslationKey, useLocale, useT } from "@/i18n";
import {
  ChevronDownStandardIcon,
  ChevronRightStandardIcon,
} from "@/lib/chevron-icons";
import { MessageCircleIcon, PinSolidIcon, Settings01Icon, StarPointedIcon, TrashIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";
import {
  ArchiveIcon,
  ArchiveRestoreIcon,
  Cancel01Icon,
  Download01Icon,
  Edit03Icon,
  LayerIcon,
  LayoutTwoColumnIcon,
  MoreHorizontalIcon,
  PencilEdit02Icon,
  PinIcon,
  PinOffIcon,
  PlusSignIcon,
  Refresh01Icon,
  Upload01Icon,
  ViewIcon,
  ViewOffSlashIcon,
} from "@hugeicons/core-free-icons";
import { FolderAddIcon, FolderExportIcon } from "@/lib/folder-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { ProjectIcon } from "@/lib/project-icon";
import { ForkIcon } from "@/lib/fork-icon";
import {
  ArrowDownIcon,
  ArrowUpIcon,
  GitBranchIcon,
} from "lucide-react";
import {
  type ReactNode,
  createContext,
  memo,
  useContext,
  useMemo,
} from "react";
import { useCardSelection } from "../components/card-selection";
import { formatActivityTime, formatCardTime } from "../format";
import {
  CARD_ICON_CLASS as FILE_CARD_ICON_CLASS,
  CARD_SURFACE as FILE_CARD_SURFACE,
} from "../components/library-cards";
import { FILE_LIST_COLUMNS } from "../components/library-list";
import { useLibrarySettingsStore } from "../settings-store";
import { SortRadio } from "../components/library-toolbar";
import { CARD_SHADOW, OVERLAY_CONTROL, RAISED_SURFACE } from "../surface";

const CARD = cn(
  RAISED_SURFACE,
  CARD_SHADOW,
  // min-h-0 min-w-0: content must not size the card, or one long card grows its whole tab.
  "group/chat relative flex min-h-0 min-w-0 cursor-pointer flex-col gap-2.5 self-stretch rounded-xl px-5 pt-5 pb-4.5 transition hover:bg-neutral-100 hover:shadow-none dark:hover:bg-accent/60",
);

// Fits the fullest card; rows grow past it, never to a square.
export const CHAT_CARD_ROW_MIN =
  "calc(var(--spacing) * 20 + 2.75 * var(--text-ui-12p5) + 3 * var(--text-ui-11p5))";
import {
  type ChatContents,
  type ChatSort,
  type ChatSortKey,
  type DateBucket,
  type DateField,
  type ProjectStats,
  type SectionStats,
  chatTime,
  projectTime,
  sectionTime,
} from "./model";

const ICON = "size-icon";
const MENU = "library-actions-menu";
const MOVE_TO_MENU =
  "max-h-[var(--radix-dropdown-menu-content-available-height)] overflow-y-auto";
const MOVE_TO_LIST =
  "no-scrollbar -my-0.5 max-h-[calc(260px*var(--ui-space-scale,1))] overflow-y-auto overscroll-contain";
const MENU_LABEL = "px-3 pb-1 pt-2 font-normal text-muted-foreground";

export type ChatExportChoice =
  | { kind: "chat"; format: ConversationExportFormat }
  | { kind: "bulk"; format: ConvExportFormat; merged: boolean };

export type ChatDestination =
  | { kind: "project"; id: string | null }
  | { kind: "section"; id: string | null }
  | { kind: "newProject" }
  | { kind: "newSection" };

export interface ChatsActions {
  /** Changes with the minute, to redraw rows that say "5 minutes ago". */
  clock: string;
  projects: ProjectRecord[];
  projectNames: ReadonlyMap<string, string>;
  pinned: ReadonlySet<string>;
  pinnedProjects: ReadonlySet<string>;
  favorites: ReadonlySet<string>;
  favoriteProjects: ReadonlySet<string>;
  favoriteSections: ReadonlySet<string>;
  favoriteMarks: boolean;
  selectable: boolean;
  sections: readonly SidebarCustomSection[];
  sectionOf: ReadonlyMap<string, string>;
  projectSectionOf: ReadonlyMap<string, string>;
  dateField: DateField;
  open: (chat: SidebarItem) => void;
  rename: (chat: SidebarItem) => void;
  regenerateTitle: (chat: SidebarItem) => void;
  togglePin: (chat: SidebarItem) => void;
  setFavorite: (chats: SidebarItem[], favorite: boolean) => void;
  toggleFavoriteProject: (projectId: string) => void;
  toggleFavoriteSection: (sectionId: string) => void;
  fork: (chat: SidebarItem) => void;
  move: (chats: SidebarItem[], destination: ChatDestination) => void;
  moveProject: (project: ProjectRecord, destination: ChatDestination) => void;
  viewSection: (sectionId: string) => void;
  newChatInSection: (sectionId: string) => void;
  newProjectInSection: (sectionId: string) => void;
  renameSection: (section: SidebarCustomSection) => void;
  removeSection: (section: SidebarCustomSection) => void;
  exportSection: (section: SidebarCustomSection, choice: ChatExportChoice) => void;
  archive: (chats: SidebarItem[]) => void;
  unarchive: (chats: SidebarItem[]) => void;
  exportChats: (chats: SidebarItem[], choice: ChatExportChoice) => void;
  remove: (chats: SidebarItem[]) => void;
  viewProject: (projectId: string) => void;
  filterProject: (projectId: string) => void;
  newChatIn: (projectId: string | null) => void;
  editProject: (project: ProjectRecord) => void;
  togglePinProject: (projectId: string) => void;
  exportProject: (project: ProjectRecord, choice: ChatExportChoice) => void;
  deleteProject: (project: ProjectRecord) => void;
}

const ChatsActionsContext = createContext<ChatsActions | null>(null);

/** One object until the data the rows read changes, so a typed letter or a click does not redraw every row. */
export function ChatsActionsProvider({ value, children }: { value: ChatsActions; children?: ReactNode }) {
  const steady = useSteadyActions(value);
  const data = Object.values(value).filter((entry) => typeof entry !== "function");
  // biome-ignore lint/correctness/useExhaustiveDependencies: the functions in value are read when they run
  // eslint-disable-next-line react-hooks/exhaustive-deps, react-hooks/use-memo
  const shared = useMemo<ChatsActions>(() => ({ ...value, ...steady }), [steady, ...data]);
  return <ChatsActionsContext.Provider value={shared}>{children}</ChatsActionsContext.Provider>;
}

function useChatsActions(): ChatsActions {
  const actions = useContext(ChatsActionsContext);
  if (!actions) throw new Error("useChatsActions outside ChatsActionsProvider");
  return actions;
}

function MenuItem({
  icon,
  label,
  onSelect,
  destructive,
  disabled,
}: {
  icon: IconSvgElement;
  label: string;
  onSelect: () => void;
  destructive?: boolean;
  disabled?: boolean;
}) {
  return (
    <DropdownMenuItem
      onSelect={onSelect}
      disabled={disabled}
      variant={destructive ? "destructive" : "default"}
    >
      <HugeiconsIcon icon={icon} strokeWidth={1.75} className={ICON} />
      <span className="truncate">{label}</span>
    </DropdownMenuItem>
  );
}

export function ExportSubmenu({
  onExport,
  bulk = false,
  disabled = false,
}: {
  onExport: (choice: ChatExportChoice) => void;
  bulk?: boolean;
  disabled?: boolean;
}) {
  const t = useT();
  return (
    <DropdownMenuSub>
      <DropdownMenuSubTrigger className="gap-2.5" disabled={disabled}>
        <HugeiconsIcon
          icon={Download01Icon}
          strokeWidth={1.75}
          className={ICON}
        />
        {t("common.export")}
      </DropdownMenuSubTrigger>
      <DropdownMenuSubContent className={cn(MENU, bulk ? "w-56" : "w-48")}>
        {bulk ? (
          <BulkExportItems
            onExport={(format, merged) => onExport({ kind: "bulk", format, merged })}
            subContentClassName={cn(MENU, "w-48")}
          />
        ) : (
          <ExportFormatItems
            options={chatExportOptions().map(({ label, format }) => ({ key: format, label }))}
            onSelect={(format) => onExport({ kind: "chat", format })}
            subContentClassName={cn(MENU, "w-48")}
          />
        )}
      </DropdownMenuSubContent>
    </DropdownMenuSub>
  );
}

export function MoveSubmenu({
  project,
  section,
  onMove,
  sectionsOnly = false,
}: {
  /** Undefined when the moved chats differ. */
  project?: string | null;
  section?: string | null;
  onMove: (destination: ChatDestination) => void;
  sectionsOnly?: boolean;
}) {
  const t = useT();
  const { projects, projectNames, sections } = useChatsActions();
  const projectTargets = projects.filter((entry) => entry.id !== project);
  const sectionTargets = sections.filter((entry) => entry.id !== section);
  const leavingSection = section
    ? sections.find((entry) => entry.id === section)
    : undefined;
  return (
    <DropdownMenuSub>
      <DropdownMenuSubTrigger className="gap-2.5">
        <HugeiconsIcon
          icon={FolderExportIcon}
          strokeWidth={1.75}
          className={ICON}
        />
        {t("shell.sections.moveTo")}
      </DropdownMenuSubTrigger>
      <DropdownMenuSubContent className={cn(MENU, MOVE_TO_MENU, "w-56")}>
        {!sectionsOnly && (
          <>
            <DropdownMenuLabel className={MENU_LABEL}>
              {t("shell.navigation.projects")}
            </DropdownMenuLabel>
            <MenuItem
              icon={PlusSignIcon}
              label={t("library.chats.toolbar.newProject")}
              onSelect={() => onMove({ kind: "newProject" })}
            />
            {projectTargets.length > 0 && (
              <div className={MOVE_TO_LIST}>
                {projectTargets.map((entry) => (
                  <MenuItem
                    key={entry.id}
                    icon={ProjectIcon}
                    label={entry.name}
                    onSelect={() => onMove({ kind: "project", id: entry.id })}
                  />
                ))}
              </div>
            )}
            {project !== null && (
              <MenuItem
                icon={Cancel01Icon}
                label={
                  project && projectNames.has(project)
                    ? t("shell.sections.removeFrom", {
                        name: projectNames.get(project) ?? "",
                      })
                    : t("shell.sections.removeFromProject")
                }
                onSelect={() => onMove({ kind: "project", id: null })}
              />
            )}
            <DropdownMenuSeparator className="mx-3" />
          </>
        )}
        <DropdownMenuLabel className={MENU_LABEL}>
          {t("shell.sections.sectionsHeading")}
        </DropdownMenuLabel>
        <MenuItem
          icon={PlusSignIcon}
          label={t("shell.sections.newSection")}
          onSelect={() => onMove({ kind: "newSection" })}
        />
        {sectionTargets.length > 0 && (
          <div className={MOVE_TO_LIST}>
            {sectionTargets.map((entry) => (
              <MenuItem
                key={entry.id}
                icon={LayerIcon}
                label={entry.name}
                onSelect={() => onMove({ kind: "section", id: entry.id })}
              />
            ))}
          </div>
        )}
        {section !== null && (
          <MenuItem
            icon={Cancel01Icon}
            label={
              leavingSection
                ? t("shell.sections.removeFrom", { name: leavingSection.name })
                : t("shell.sections.removeFromSection")
            }
            onSelect={() => onMove({ kind: "section", id: null })}
          />
        )}
      </DropdownMenuSubContent>
    </DropdownMenuSub>
  );
}

/** Off while any of its threads generates; a comparison's id is its pair's. */
function RegenerateTitleItem({ chat }: { chat: SidebarItem }) {
  const t = useT();
  const actions = useChatsActions();
  const generating = useChatRuntimeStore((s) =>
    (chat.threadIds?.length ? chat.threadIds : [chat.id]).some((id) => Boolean(s.runningByThreadId[id])),
  );
  return (
    <MenuItem
      icon={Refresh01Icon}
      label={t("library.menu.regenerateTitle")}
      disabled={generating}
      onSelect={() => actions.regenerateTitle(chat)}
    />
  );
}

/** Off while generating or forking, as in the sidebar. Mounts only when the menu opens. */
function ForkItem({ chat }: { chat: SidebarItem }) {
  const t = useT();
  const actions = useChatsActions();
  const generating = useChatRuntimeStore((s) => Boolean(s.runningByThreadId[chat.id]));
  const forking = useForkInFlight((s) => s.forking);
  return (
    <DropdownMenuItem
      disabled={!canForkChatRow(chat) || generating || forking}
      onSelect={() => actions.fork(chat)}
    >
      <HugeiconsIcon icon={ForkIcon} strokeWidth={1.75} className={ICON} />
      {t("library.chats.menu.fork")}
    </DropdownMenuItem>
  );
}

function MenuTrigger({ variant }: { variant: "row" | "card" }) {
  const t = useT();
  return (
    <DropdownMenuTrigger asChild>
      <button
        type="button"
        aria-label={t("library.menu.moreActions")}
        className={cn(
          "flex size-8 shrink-0 items-center justify-center rounded-full outline-none transition-opacity focus-visible:opacity-100 data-[state=open]:opacity-100",
          variant === "row"
            ? "text-muted-foreground opacity-0 hover:bg-accent hover:text-foreground group-hover/chat:opacity-100 pointer-coarse:opacity-100"
            : cn(
                OVERLAY_CONTROL,
                "text-muted-foreground opacity-0 hover:text-foreground group-hover/chat:opacity-100 pointer-coarse:opacity-100 dark:text-white dark:hover:bg-neutral-600",
              ),
        )}
      >
        <HugeiconsIcon
          icon={MoreHorizontalIcon}
          strokeWidth={1.75}
          className="size-5"
        />
      </button>
    </DropdownMenuTrigger>
  );
}

function FavoriteItem({
  favorite,
  onToggle,
}: {
  favorite: boolean;
  onToggle: () => void;
}) {
  const t = useT();
  return (
    <DropdownMenuItem onSelect={onToggle}>
      <HugeiconsIcon
        icon={StarPointedIcon}
        strokeWidth={1.75}
        className={cn(ICON, favorite && "[&_path]:fill-current")}
      />
      {t(
        favorite
          ? "library.menu.removeFromFavorites"
          : "library.menu.addToFavorites",
      )}
    </DropdownMenuItem>
  );
}

function FavoriteMark() {
  const t = useT();
  if (!useChatsActions().favoriteMarks) return null;
  return (
    <HugeiconsIcon
      icon={StarPointedIcon}
      role="img"
      aria-label={t("library.list.favorite")}
      strokeWidth={1.75}
      className="size-3.5 shrink-0 text-muted-foreground [&_path]:fill-current"
    />
  );
}

/** Stops clicks here (portals included) from opening the chat underneath. */
function Isolate({
  children,
  className,
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    // biome-ignore lint/a11y/useKeyWithClickEvents: only swallows bubbling clicks
    <span className={className} onClick={(event) => event.stopPropagation()}>
      {children}
    </span>
  );
}

function ChatMenu({
  chat,
  archived,
  variant,
}: {
  chat: SidebarItem;
  archived: boolean;
  variant: "row" | "card";
}) {
  const t = useT();
  const actions = useChatsActions();
  const pinned = actions.pinned.has(chat.id);
  const threadIds = chat.threadIds?.length ? chat.threadIds : [chat.id];
  const unread = useChatNavigationStore((s) =>
    threadIds.some((id) => s.unreadThreadIds.has(id)),
  );
  return (
    <Isolate
      className={cn(variant === "card" && "absolute end-2 top-2 z-10")}
    >
      <DropdownMenu>
        <MenuTrigger variant={variant} />
        <DropdownMenuContent align="end" className={cn(MENU, "w-52")}>
          <MenuItem
            icon={Edit03Icon}
            label={t("common.rename")}
            onSelect={() => actions.rename(chat)}
          />
          <RegenerateTitleItem chat={chat} />
          {!archived && (
            <>
              <MenuItem
                icon={pinned ? PinOffIcon : PinIcon}
                label={t(
                  pinned
                    ? "settings.data.library.unpin"
                    : "settings.data.library.pin",
                )}
                onSelect={() => actions.togglePin(chat)}
              />
              <FavoriteItem
                favorite={actions.favorites.has(chat.id)}
                onToggle={() =>
                  actions.setFavorite([chat], !actions.favorites.has(chat.id))
                }
              />
              <MenuItem
                icon={unread ? ViewIcon : ViewOffSlashIcon}
                label={t(
                  unread
                    ? "shell.selection.markRead"
                    : "shell.selection.markUnread",
                )}
                onSelect={() => {
                  const store = useChatNavigationStore.getState();
                  if (unread) store.clearThreadsUnread(threadIds);
                  else
                    store.markThreadsUnread(
                      threadIds,
                      Object.fromEntries(threadIds.map((id) => [id, chat.id])),
                    );
                }}
              />
            </>
          )}
          <DropdownMenuSeparator className="mx-3" />
          {!archived && (
            <>
              {chat.type === "single" && <ForkItem chat={chat} />}
              <MoveSubmenu
                project={chat.projectId ?? null}
                section={actions.sectionOf.get(chat.id) ?? null}
                onMove={(destination) => actions.move([chat], destination)}
              />
            </>
          )}
          <ExportSubmenu onExport={(choice) => actions.exportChats([chat], choice)} />
          {!archived && <OpenChatFolderItem item={chat} />}
          <DropdownMenuSeparator className="mx-3" />
          {archived ? (
            <MenuItem
              icon={ArchiveRestoreIcon}
              label={t("settings.data.library.unarchive")}
              onSelect={() => actions.unarchive([chat])}
            />
          ) : (
            <MenuItem
              icon={ArchiveIcon}
              label={t("settings.data.library.archive")}
              onSelect={() => actions.archive([chat])}
            />
          )}
          <MenuItem
            icon={TrashIcon}
            label={t("common.delete")}
            destructive
            onSelect={() => actions.remove([chat])}
          />
        </DropdownMenuContent>
      </DropdownMenu>
    </Isolate>
  );
}

const TILE =
  "flex size-9 shrink-0 items-center justify-center rounded-md bg-muted text-foreground/70 transition-colors group-hover/chat:bg-primary/10 group-hover/chat:text-primary";
const TILE_ICON = "size-5";
const CARD_ICON =
  "size-4.5 shrink-0 text-foreground/70 transition-colors group-hover/chat:text-primary";

function ChatTile({
  chat,
  className,
  bare = false,
}: {
  chat: SidebarItem;
  className?: string;
  bare?: boolean;
}) {
  const iconClass = bare ? CARD_ICON : TILE_ICON;
  const icon =
    chat.type === "compare" ? (
      <HugeiconsIcon icon={LayoutTwoColumnIcon} strokeWidth={1.75} className={iconClass} />
    ) : chat.isFork ? (
      <GitBranchIcon strokeWidth={1.75} className={iconClass} />
    ) : (
      <HugeiconsIcon icon={MessageCircleIcon} strokeWidth={1.75} className={iconClass} />
    );
  if (bare) return icon;
  return <div className={cn(TILE, className)}>{icon}</div>;
}

function Badge({ children }: { children: ReactNode }) {
  return (
    <span className="shrink-0 rounded-full bg-muted px-2 py-0.5 text-ui-11 font-medium text-muted-foreground">
      {children}
    </span>
  );
}

function PinMark() {
  const t = useT();
  return (
    <HugeiconsIcon
      icon={PinSolidIcon}
      role="img"
      aria-label={t("library.chats.badges.pinned")}
      strokeWidth={1.75}
      className="size-3.5 shrink-0 text-muted-foreground"
    />
  );
}

function ChatBadges({ chat, marksOnly = false }: { chat: SidebarItem; marksOnly?: boolean }) {
  const t = useT();
  const { pinned, favorites } = useChatsActions();
  return (
    <>
      {favorites.has(chat.id) && <FavoriteMark />}
      {pinned.has(chat.id) && <PinMark />}
      {!marksOnly && chat.isFork && <Badge>{t("library.chats.badges.fork")}</Badge>}
      {!marksOnly && chat.type === "compare" && (
        <Badge>{t("library.chats.badges.compare")}</Badge>
      )}
    </>
  );
}

function chatTitle(chat: SidebarItem, t: ReturnType<typeof useT>): string {
  return chat.title?.trim() || t("settings.data.library.untitled");
}

function modelLabel(chat: SidebarItem): string {
  return (chat.modelIds ?? []).map(compareModelDisplayName).join(" · ");
}

const CHIP =
  "inline-flex min-w-0 max-w-full items-center gap-1.5 rounded-full text-left outline-none transition-colors hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring";

function ChatLocation({
  chat,
  showProject,
  showSection,
  plain = false,
}: {
  chat: SidebarItem;
  showProject: boolean;
  showSection: boolean;
  plain?: boolean;
}) {
  const t = useT();
  const { projectNames, filterProject, sectionOf, sections, viewSection } =
    useChatsActions();
  const projectId = showProject ? chat.projectId : null;
  const sectionId = showSection ? sectionOf.get(chat.id) : undefined;
  const section = sectionId
    ? sections.find((entry) => entry.id === sectionId)
    : undefined;
  if (!projectId && !section) return null;
  const projectName = projectId
    ? (projectNames.get(projectId) ??
      t("settings.data.library.unavailableProject"))
    : "";
  if (plain) {
    return (
      <button
        type="button"
        onClick={(event) => {
          event.stopPropagation();
          if (projectId) filterProject(projectId);
          else if (section) viewSection(section.id);
        }}
        className={cn(CHIP, "max-w-full")}
      >
        <HugeiconsIcon
          icon={projectId ? ProjectIcon : LayerIcon}
          strokeWidth={1.75}
          className="size-3.5 shrink-0"
        />
        <span className="truncate">{projectId ? projectName : section?.name}</span>
      </button>
    );
  }
  return (
    <span className="flex min-w-0 items-center gap-3">
      {projectId && (
        <button
          type="button"
          onClick={(event) => {
            event.stopPropagation();
            filterProject(projectId);
          }}
          className={cn(CHIP, "shrink")}
        >
          <HugeiconsIcon
            icon={ProjectIcon}
            strokeWidth={1.75}
            className="size-3.5 shrink-0"
          />
          <span className="truncate">{projectName}</span>
        </button>
      )}
      {section && (
        <SectionChip
          section={section}
          onView={viewSection}
          className={projectId ? "max-w-[55%] shrink-0" : "shrink"}
        />
      )}
    </span>
  );
}

function SectionChip({
  section,
  onView,
  className,
}: {
  section: SidebarCustomSection;
  onView: (sectionId: string) => void;
  className?: string;
}) {
  return (
    <button
      type="button"
      onClick={(event) => {
        event.stopPropagation();
        onView(section.id);
      }}
      className={cn(CHIP, className)}
    >
      <HugeiconsIcon
        icon={LayerIcon}
        strokeWidth={1.75}
        className="size-3.5 shrink-0"
      />
      <span className="truncate">{section.name}</span>
    </button>
  );
}

export type CollectionRowLayout = "own" | "files" | "location";

function FileColumns({ modified }: { modified: number }) {
  const locale = useLocale();
  useTimeFormat();
  return (
    <>
      <span className={cn(FILE_LIST_COLUMNS.modified, FILE_LIST_COLUMNS.cell)}>
        {modified ? formatCardTime(modified, locale) : ""}
      </span>
      <span className={cn(FILE_LIST_COLUMNS.size, FILE_LIST_COLUMNS.cell)} />
    </>
  );
}

function CollectionCount({ children }: { children: ReactNode }) {
  return (
    <span className="shrink-0 text-ui-13 text-muted-foreground">
      {children}
    </span>
  );
}

function groupedTime(
  ts: number,
  bucket: DateBucket["kind"],
  locale: string,
): string {
  if (bucket === "today" || bucket === "yesterday") {
    return formatCachedDate(
      new Date(ts),
      locale,
      withTimeFormat({ hour: "numeric", minute: "2-digit" }, locale),
    );
  }
  const date = displayDay(ts);
  if (bucket === "week") {
    return formatCachedDate(date, locale, { weekday: "long" });
  }
  return formatCachedDate(date, locale, {
    month: "short",
    day: "numeric",
    year:
      date.getFullYear() === displayDay(Date.now()).getFullYear() ? undefined : "numeric",
  });
}

function formatDate(
  ts: number,
  field: DateField,
  bucket: DateBucket["kind"] | undefined,
  locale: ReturnType<typeof useLocale>,
  t: ReturnType<typeof useT>,
): string {
  if (!ts) return "";
  if (bucket) return groupedTime(ts, bucket, locale);
  return field === "created"
    ? formatCardTime(ts, locale)
    : formatActivityTime(ts, locale, t);
}

function countLabel(
  count: number,
  one: TranslationKey,
  many: TranslationKey,
  t: ReturnType<typeof useT>,
): string {
  return count === 1 ? t(one) : t(many, { count });
}

function chatContentsLabel(
  contents: ChatContents | undefined,
  t: ReturnType<typeof useT>,
): string {
  if (!contents) return "";
  return countLabel(
    contents.messages,
    "library.chats.list.oneMessage",
    "library.chats.list.messageCount",
    t,
  );
}

const DATE_LABELS: Record<DateField, TranslationKey> = {
  created: "library.chats.list.created",
  updated: "library.chats.list.lastActive",
  modified: "library.chats.list.lastModified",
};

export function DateHeader({
  fields,
  field,
  sortKey,
  desc,
  onFieldChange,
  onToggle,
}: {
  fields: readonly DateField[];
  field: DateField;
  sortKey: string;
  desc: boolean;
  onFieldChange: (field: DateField) => void;
  onToggle: () => void;
}) {
  const t = useT();
  const active = sortKey === field;
  const Arrow = active && !desc ? ArrowUpIcon : ArrowDownIcon;
  const label = t(DATE_LABELS[field]);
  return (
    <span className={cn(DATE_COLUMN, "group/datecol items-center gap-1 @xl:flex")}>
      {fields.length > 1 ? (
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <button
              type="button"
              className={cn(
                "group/date flex items-center gap-1 outline-none transition-colors hover:text-foreground focus-visible:text-foreground data-[state=open]:text-foreground",
                active && "text-foreground",
              )}
            >
              {label}
              <HugeiconsIcon
                icon={ChevronDownStandardIcon}
                strokeWidth={2}
                className="size-3 opacity-0 transition-opacity group-hover/datecol:opacity-100 group-focus-visible/date:opacity-100 group-data-[state=open]/date:opacity-100"
              />
            </button>
          </DropdownMenuTrigger>
          <DropdownMenuContent
            align="start"
            className={cn(MENU, "w-44")}
            onCloseAutoFocus={(event) => event.preventDefault()}
          >
            {fields.map((option) => (
              <SortRadio
                key={option}
                label={t(DATE_LABELS[option])}
                checked={option === field}
                onSelect={() => onFieldChange(option)}
              />
            ))}
          </DropdownMenuContent>
        </DropdownMenu>
      ) : (
        <span className={cn(active && "text-foreground")}>{label}</span>
      )}
      <button
        type="button"
        onClick={onToggle}
        aria-label={t(
          active && desc
            ? "library.toolbar.sortAscending"
            : "library.toolbar.sortDescending",
        )}
        className={cn(
          "flex size-5 items-center justify-center rounded-full outline-none transition-colors hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring",
          active ? "text-foreground" : "opacity-50",
        )}
      >
        <Arrow className="size-3.5" strokeWidth={2} />
      </button>
    </span>
  );
}

export interface DateColumn {
  fields: readonly DateField[];
  sortKey: string;
  desc: boolean;
  onFieldChange: (field: DateField) => void;
  onToggle: () => void;
}

/** Null where chats are not selectable: among Favorites the selection around them is the files'. */
function useChatSelection(chat: SidebarItem) {
  const { selectable } = useChatsActions();
  const selection = useCardSelection(chat.id);
  return selectable ? selection : null;
}

function SelectBox({
  chat,
  selection,
  className,
}: {
  chat: SidebarItem;
  selection: ReturnType<typeof useChatSelection>;
  className?: string;
}) {
  const t = useT();
  if (!selection) return null;
  return (
    <Isolate className={className}>
      <Checkbox
        checked={selection.selected}
        onClick={(event) => {
          event.preventDefault();
          selection.toggle(event.shiftKey);
        }}
        aria-label={t("settings.data.library.selectItem", {
          title: chatTitle(chat, t),
        })}
        className={cn(
          "rounded-full border-neutral-300 opacity-0 transition-opacity focus-visible:opacity-100 group-hover/chat:opacity-100 dark:border-input",
          selection.selecting && "opacity-100",
        )}
      />
    </Isolate>
  );
}

const ROW_INSET = "pl-4 pr-6";
const CELL = "truncate text-ui-12p5 text-muted-foreground";
const DATE_COLUMN = "hidden w-32 shrink-0 @xl:block";
const CONTENTS_COLUMN = "hidden w-36 shrink-0 @3xl:block";
const LOCATION_COLUMN = "hidden w-40 shrink-0 @4xl:block";

function SortHeader({
  column,
  label,
  sort,
  onSortChange,
  className,
}: {
  column: ChatSortKey;
  label: string;
  sort: ChatSort;
  onSortChange: (key: ChatSortKey) => void;
  className?: string;
}) {
  const t = useT();
  const active = sort.key === column;
  const Arrow = sort.desc ? ArrowDownIcon : ArrowUpIcon;
  // aria-sort needs a columnheader, so the state goes in the label.
  const direction = t(sort.desc ? "library.toolbar.sortDescending" : "library.toolbar.sortAscending");
  return (
    <button
      type="button"
      onClick={() => onSortChange(column)}
      aria-pressed={active}
      aria-label={active ? `${label}, ${direction}` : undefined}
      className={cn(
        "flex items-center gap-1 text-left transition-colors hover:text-foreground",
        active && "text-foreground",
        className,
      )}
    >
      {label}
      {active && <Arrow className="size-3.5" strokeWidth={2} />}
    </button>
  );
}

export function ChatListHeader({
  sort,
  onSortChange,
  date,
  showLocation,
  allSelected,
  selecting,
  onToggleAll,
}: {
  sort: ChatSort;
  onSortChange: (key: ChatSortKey) => void;
  date: DateColumn;
  showLocation: boolean;
  allSelected: boolean;
  selecting: boolean;
  onToggleAll: () => void;
}) {
  const t = useT();
  const { selectable, dateField } = useChatsActions();
  return (
    <div className="pb-2">
      <div
        className={cn(
          "group/chat relative flex items-center gap-4 text-ui-12p5 text-muted-foreground",
          ROW_INSET,
        )}
      >
        {selectable && (
          <div className="absolute end-full top-1/2 me-3 flex -translate-y-1/2">
            <Checkbox
              checked={allSelected}
              onCheckedChange={onToggleAll}
              aria-label={t("settings.data.library.selectAll")}
              className={cn(
                "rounded-full border-neutral-300 opacity-0 transition-opacity focus-visible:opacity-100 group-hover/chat:opacity-100 dark:border-input",
                selecting && "opacity-100",
              )}
            />
          </div>
        )}
        <span className="min-w-0 flex-1">
          <SortHeader
            column="name"
            label={t("library.list.name")}
            sort={sort}
            onSortChange={onSortChange}
          />
        </span>
        {showLocation && (
          <span className={LOCATION_COLUMN}>
            {t("library.chats.list.location")}
          </span>
        )}
        <span className={CONTENTS_COLUMN}>
          {t("library.chats.list.contents")}
        </span>
        <DateHeader {...date} field={dateField} />
        <span className="w-8 shrink-0" />
      </div>
    </div>
  );
}

export const ChatRow = memo(function ChatRow({
  chat,
  archived,
  showProject,
  showSection,
  locationColumn = showProject || showSection,
  fileColumns = false,
  contents,
  bucket,
  showTile = true,
}: {
  chat: SidebarItem;
  archived: boolean;
  showProject: boolean;
  showSection: boolean;
  locationColumn?: boolean;
  fileColumns?: boolean;
  contents?: ChatContents;
  bucket?: DateBucket["kind"];
  showTile?: boolean;
}) {
  const t = useT();
  const locale = useLocale();
  useTimeFormat();
  const actions = useChatsActions();
  const selection = useChatSelection(chat);
  const model = modelLabel(chat);
  return (
    // biome-ignore lint/a11y/useKeyWithClickEvents: the title button is the keyboard target
    <div
      onClick={(event) =>
        selection?.selecting ? selection.toggle(event.shiftKey) : actions.open(chat)
      }
      className={cn(
        "group/chat relative flex cursor-pointer items-center gap-4 rounded-md transition-colors hover:bg-muted dark:hover:bg-muted/60",
        ROW_INSET,
        selection?.selected && "bg-muted dark:bg-muted/60",
      )}
    >
      <SelectBox
        chat={chat}
        selection={selection}
        className="absolute end-full top-1/2 me-3 flex -translate-y-1/2"
      />
      <div className={cn("flex min-w-0 flex-1 items-center gap-4 py-2", !showTile && TILELESS_ROW_NAME)}>
        {showTile && <ChatTile chat={chat} />}
        <div className="flex min-w-0 flex-col">
          <span className="flex min-w-0 items-center gap-2">
            <button
              type="button"
              onClick={(event) => {
                event.stopPropagation();
                if (selection?.selecting) selection.toggle(event.shiftKey);
                else actions.open(chat);
              }}
              className="truncate rounded-full text-left text-ui-13 text-foreground outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              {chatTitle(chat, t)}
            </button>
            <ChatBadges chat={chat} />
          </span>
          {model && (
            <span className="truncate text-ui-11p5 text-muted-foreground">
              {model}
            </span>
          )}
        </div>
      </div>
      {fileColumns ? (
        <FileColumns modified={chatTime(chat, "modified")} />
      ) : (
        <>
          {locationColumn && (
            <span className={cn(LOCATION_COLUMN, CELL)}>
              <ChatLocation
                chat={chat}
                showProject={showProject}
                showSection={showSection}
              />
            </span>
          )}
          <span className={cn(CONTENTS_COLUMN, CELL)}>
            {chatContentsLabel(contents, t)}
          </span>
          <span className={cn(DATE_COLUMN, CELL)}>
            {formatDate(
              chatTime(chat, actions.dateField),
              actions.dateField,
              bucket,
              locale,
              t,
            )}
          </span>
        </>
      )}
      <ChatMenu chat={chat} archived={archived} variant="row" />
    </div>
  );
});

export const ChatCard = memo(function ChatCard({
  chat,
  archived,
  showProject,
  showSection,
  bucket,
  showTile = true,
}: {
  chat: SidebarItem;
  archived: boolean;
  showProject: boolean;
  showSection: boolean;
  bucket?: DateBucket["kind"];
  showTile?: boolean;
}) {
  const t = useT();
  const locale = useLocale();
  useTimeFormat();
  const actions = useChatsActions();
  const selection = useChatSelection(chat);
  const selecting = selection?.selecting ?? false;
  const location =
    (showProject && chat.projectId) ||
    (showSection && actions.sections.some((entry) => entry.id === actions.sectionOf.get(chat.id))) ? (
      <ChatLocation chat={chat} showProject={showProject} showSection={showSection} plain />
    ) : undefined;
  return (
    // biome-ignore lint/a11y/useKeyWithClickEvents: the title button is the keyboard target
    <div
      onClick={(event) =>
        selecting ? selection?.toggle(event.shiftKey) : actions.open(chat)
      }
      className={cn(CARD, selection?.selected && "ring-2 ring-foreground")}
    >
      <div className={cn("flex items-center gap-2", !showTile && TILELESS_ROW)}>
        {showTile && <ChatTile chat={chat} bare />}
        <ChatBadges chat={chat} marksOnly={showTile} />
      </div>
      <ChatMenu chat={chat} archived={archived} variant="card" />
      <SelectBox chat={chat} selection={selection} className="absolute bottom-5 end-4 flex" />
      <button
        type="button"
        onClick={(event) => {
          event.stopPropagation();
          if (selecting) selection?.toggle(event.shiftKey);
          else actions.open(chat);
        }}
        className={CARD_TITLE}
      >
        {/* Buttons ignore line-clamp, so clamp an inner span. */}
        <span className="line-clamp-2">{chatTitle(chat, t)}</span>
      </button>
      <CardFooter
        meta={location}
        date={formatDate(chatTime(chat, actions.dateField), actions.dateField, bucket, locale, t)}
        className={selecting ? "pe-7" : undefined}
      />
    </div>
  );
});

function CardFooter({ meta, date, className }: { meta?: ReactNode; date: string; className?: string }) {
  return (
    <div
      className={cn(
        "mt-auto flex min-w-0 flex-col items-start gap-1 text-ui-11p5 text-muted-foreground",
        className,
      )}
    >
      {meta && <span className="w-full min-w-0 truncate">{meta}</span>}
      <span className="truncate text-ui-10p5">{date}</span>
    </div>
  );
}

// The hover menu overlays the full-width title.
const TILELESS_ROW = "empty:hidden pe-8";
const TILELESS_ROW_NAME = "min-h-10";

const CARD_TITLE =
  "block w-full rounded-md text-left font-medium text-ui-12p5 leading-snug text-foreground outline-none [overflow-wrap:anywhere] focus-visible:ring-2 focus-visible:ring-ring";

export function GroupHeading({
  children,
  count,
  countLabel,
  divider = true,
}: {
  children: ReactNode;
  count: number;
  countLabel?: string;
  divider?: boolean;
}) {
  const t = useT();
  return (
    <h3
      className={cn(
        "mb-2 mt-3 flex items-baseline gap-2 pb-2 pl-4 font-sans text-ui-12",
        divider && "border-b border-border",
      )}
    >
      <span className="font-medium text-muted-foreground">{children}</span>
      <span className="text-ui-11 text-muted-foreground/70">
        {countLabel ?? chatCount(count, t)}
      </span>
    </h3>
  );
}

function CollectionTile({ icon, bare = false }: { icon: IconSvgElement; bare?: boolean }) {
  if (bare) return <HugeiconsIcon icon={icon} strokeWidth={1.75} className={CARD_ICON} />;
  return (
    <span className={TILE}>
      <HugeiconsIcon icon={icon} strokeWidth={1.75} className={TILE_ICON} />
    </span>
  );
}

export function CollectionHeader({
  icon,
  name,
  parent,
  onParent,
  marks,
  description,
  actions,
}: {
  icon: IconSvgElement;
  name: string;
  parent: string;
  onParent: () => void;
  marks?: ReactNode;
  description?: string;
  actions: ReactNode;
}) {
  const t = useT();
  return (
    <div className="flex flex-col gap-4">
      <nav
        aria-label={t("library.breadcrumb")}
        className="flex items-center gap-1.5 text-ui-14"
      >
        <button
          type="button"
          onClick={onParent}
          className="rounded-full text-muted-foreground outline-none transition-colors hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
        >
          {parent}
        </button>
        <HugeiconsIcon
          icon={ChevronRightStandardIcon}
          strokeWidth={2}
          className="size-3.5 shrink-0 text-muted-foreground rtl:rotate-180"
        />
        <span aria-current="page" className="truncate text-foreground">
          {name}
        </span>
      </nav>
      <div className="flex items-center gap-4">
        <span className="flex size-13 shrink-0 items-center justify-center rounded-lg bg-muted text-foreground/80">
          <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-6.5" />
        </span>
        <div className="flex min-w-0 flex-1 flex-col gap-1">
          <h2 className="flex min-w-0 items-center gap-2.5 text-ui-30 font-medium leading-tight text-foreground">
            <span className="truncate">{name}</span>
            {marks}
          </h2>
          {description && (
            <p className="line-clamp-2 max-w-3xl text-ui-14 text-muted-foreground">
              {description}
            </p>
          )}
        </div>
        <div className="flex shrink-0 items-center gap-2">{actions}</div>
      </div>
    </div>
  );
}

export const HEADER_MORE_BUTTON =
  "inline-flex size-9 shrink-0 items-center justify-center rounded-full text-muted-foreground outline-none transition-colors hover:bg-muted hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring data-[state=open]:bg-muted data-[state=open]:text-foreground";

function ProjectMenu({
  project,
  stats,
  variant,
}: {
  project: ProjectRecord;
  stats?: ProjectStats;
  variant: "row" | "card";
}) {
  const t = useT();
  const actions = useChatsActions();
  const pinned = actions.pinnedProjects.has(project.id);
  return (
    <Isolate
      className={cn(variant === "card" && "absolute end-2 top-2 z-10")}
    >
      <DropdownMenu>
        <MenuTrigger variant={variant} />
        <DropdownMenuContent align="end" className={cn(MENU, "w-52")}>
          <MenuItem
            icon={PencilEdit02Icon}
            label={t("library.chats.menu.newChatInProject")}
            onSelect={() => actions.newChatIn(project.id)}
          />
          <OpenProjectFolderItem projectId={project.id} />
          <DropdownMenuSeparator className="mx-3" />
          <MenuItem
            icon={Settings01Icon}
            label={t("library.chats.menu.edit")}
            onSelect={() => actions.editProject(project)}
          />
          <MenuItem
            icon={pinned ? PinOffIcon : PinIcon}
            label={t(
              pinned
                ? "settings.data.library.unpin"
                : "settings.data.library.pin",
            )}
            onSelect={() => actions.togglePinProject(project.id)}
          />
          <FavoriteItem
            favorite={actions.favoriteProjects.has(project.id)}
            onToggle={() => actions.toggleFavoriteProject(project.id)}
          />
          <DropdownMenuSeparator className="mx-3" />
          <MoveSubmenu
            sectionsOnly
            section={actions.projectSectionOf.get(project.id) ?? null}
            onMove={(destination) => actions.moveProject(project, destination)}
          />
          <ExportSubmenu
            bulk
            disabled={!stats?.chats}
            onExport={(choice) => actions.exportProject(project, choice)}
          />
          <MenuItem
            icon={Upload01Icon}
            label={t("settings.chat.importChats")}
            onSelect={() => void pickAndImportChats({ projectId: project.id, name: project.name })}
          />
          <DropdownMenuSeparator className="mx-3" />
          <MenuItem
            icon={TrashIcon}
            label={t("library.chats.menu.deleteProject")}
            destructive
            onSelect={() => actions.deleteProject(project)}
          />
        </DropdownMenuContent>
      </DropdownMenu>
    </Isolate>
  );
}

function chatCount(count: number, t: ReturnType<typeof useT>): string {
  return count === 1
    ? t("settings.data.library.oneChat")
    : t("settings.data.library.chatCount", { count });
}

export const ProjectCard = memo(function ProjectCard({
  project,
  stats,
  showTile = true,
}: {
  project: ProjectRecord;
  stats?: ProjectStats;
  showTile?: boolean;
}) {
  const t = useT();
  const locale = useLocale();
  useTimeFormat();
  const actions = useChatsActions();
  const pinned = actions.pinnedProjects.has(project.id);
  return (
    // biome-ignore lint/a11y/useKeyWithClickEvents: the name button is the keyboard target
    <div
      onClick={() => actions.viewProject(project.id)}
      className={CARD}
    >
      <div className={cn("flex items-center gap-2", !showTile && TILELESS_ROW)}>
        {showTile && <CollectionTile icon={ProjectIcon} bare />}
        {actions.favoriteProjects.has(project.id) && <FavoriteMark />}
        {pinned && <PinMark />}
      </div>
      <ProjectMenu project={project} stats={stats} variant="card" />
      <button
        type="button"
        onClick={(event) => {
          event.stopPropagation();
          actions.viewProject(project.id);
        }}
        className={CARD_TITLE}
      >
        <span className="line-clamp-2">{project.name}</span>
      </button>
      <CardFooter
        meta={chatCount(stats?.chats ?? 0, t)}
        date={formatDate(projectTime(project, stats, actions.dateField), actions.dateField, undefined, locale, t)}
      />
    </div>
  );
});

export const ProjectRow = memo(function ProjectRow({
  project,
  stats,
  layout = "own",
  showTile = true,
}: {
  project: ProjectRecord;
  stats?: ProjectStats;
  layout?: CollectionRowLayout;
  showTile?: boolean;
}) {
  const t = useT();
  const locale = useLocale();
  useTimeFormat();
  const actions = useChatsActions();
  const pinned = actions.pinnedProjects.has(project.id);
  const sectionId = actions.projectSectionOf.get(project.id);
  const section = sectionId
    ? actions.sections.find((entry) => entry.id === sectionId)
    : undefined;
  return (
    // biome-ignore lint/a11y/useKeyWithClickEvents: the name button is the keyboard target
    <div
      onClick={() => actions.viewProject(project.id)}
      className={cn(
        "group/chat relative flex cursor-pointer items-center gap-4 rounded-md transition-colors hover:bg-muted dark:hover:bg-muted/60",
        ROW_INSET,
      )}
    >
      <div className={cn("flex min-w-0 flex-1 items-center gap-4 py-2", !showTile && TILELESS_ROW_NAME)}>
        {showTile && <CollectionTile icon={ProjectIcon} />}
        <div className="flex min-w-0 flex-col">
          <span className="flex min-w-0 items-center gap-2">
            <button
              type="button"
              onClick={(event) => {
                event.stopPropagation();
                actions.viewProject(project.id);
              }}
              className="truncate rounded-full text-left text-ui-13 text-foreground outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              {project.name}
            </button>
            {actions.favoriteProjects.has(project.id) && <FavoriteMark />}
            {pinned && (
              <HugeiconsIcon
                icon={PinSolidIcon}
                role="img"
                aria-label={t("library.chats.badges.pinned")}
                strokeWidth={1.75}
                className="size-3.5 shrink-0 text-muted-foreground"
              />
            )}
            {layout === "files" && (
              <CollectionCount>
                {chatCount(stats?.chats ?? 0, t)}
              </CollectionCount>
            )}
          </span>
          {project.instructions?.trim() && (
            <span className="truncate text-ui-11p5 text-muted-foreground">
              {project.instructions.trim()}
            </span>
          )}
        </div>
      </div>
      {layout === "location" && (
        <span className={cn(LOCATION_COLUMN, CELL)}>
          {section && (
            <SectionChip
              section={section}
              onView={actions.viewSection}
              className="shrink"
            />
          )}
        </span>
      )}
      {layout === "files" ? (
        <FileColumns modified={projectTime(project, stats, "modified")} />
      ) : (
        <>
          <span className={cn(CONTENTS_COLUMN, CELL)}>
            {chatCount(stats?.chats ?? 0, t)}
          </span>
          <span className={cn(DATE_COLUMN, CELL)}>
            {formatDate(
              projectTime(project, stats, actions.dateField),
              actions.dateField,
              undefined,
              locale,
              t,
            )}
          </span>
        </>
      )}
      <ProjectMenu project={project} stats={stats} variant="row" />
    </div>
  );
});

function SectionMenu({
  section,
  stats,
  variant,
}: {
  section: SidebarCustomSection;
  stats?: SectionStats;
  variant: "row" | "card";
}) {
  return (
    <Isolate
      className={cn(variant === "card" && "absolute end-2 top-2 z-10")}
    >
      <DropdownMenu>
        <MenuTrigger variant={variant} />
        <DropdownMenuContent align="end" className={cn(MENU, "w-52")}>
          <SectionMenuItems section={section} stats={stats} />
        </DropdownMenuContent>
      </DropdownMenu>
    </Isolate>
  );
}

export function SectionMenuItems({
  section,
  stats,
  onPage = false,
}: {
  section: SidebarCustomSection;
  stats?: SectionStats;
  onPage?: boolean;
}) {
  const t = useT();
  const actions = useChatsActions();
  return (
    <>
      {!onPage && (
        <>
          <MenuItem
            icon={PencilEdit02Icon}
            label={t("library.chats.toolbar.newChat")}
            onSelect={() => actions.newChatInSection(section.id)}
          />
          <MenuItem
            icon={FolderAddIcon}
            label={t("library.chats.toolbar.newProject")}
            onSelect={() => actions.newProjectInSection(section.id)}
          />
        </>
      )}
      <MenuItem
        icon={Settings01Icon}
        label={t("shell.sections.edit")}
        onSelect={() => actions.renameSection(section)}
      />
      <FavoriteItem
        favorite={actions.favoriteSections.has(section.id)}
        onToggle={() => actions.toggleFavoriteSection(section.id)}
      />
      <ExportSubmenu
        bulk
        disabled={!stats?.chats}
        onExport={(choice) => actions.exportSection(section, choice)}
      />
      <MenuItem
        icon={Upload01Icon}
        label={t("settings.chat.importChats")}
        onSelect={() =>
          void pickAndImportChats({ projectId: null, sectionId: section.id, name: section.name })
        }
      />
      <DropdownMenuSeparator className="mx-3" />
      <MenuItem
        icon={TrashIcon}
        label={t("shell.sections.remove")}
        destructive
        onSelect={() => actions.removeSection(section)}
      />
    </>
  );
}

function sectionCountLabel(
  stats: SectionStats | undefined,
  t: ReturnType<typeof useT>,
): string {
  const chats = chatCount(stats?.chats ?? 0, t);
  const projects = stats?.projects ?? 0;
  if (projects === 0) return chats;
  return `${countLabel(projects, "library.chats.project.oneProject", "library.chats.project.projectCount", t)} · ${chats}`;
}

export const SectionCard = memo(function SectionCard({
  section,
  stats,
  showTile = true,
}: {
  section: SidebarCustomSection;
  stats?: SectionStats;
  showTile?: boolean;
}) {
  const t = useT();
  const locale = useLocale();
  useTimeFormat();
  const actions = useChatsActions();
  return (
    // biome-ignore lint/a11y/useKeyWithClickEvents: the name button is the keyboard target
    <div
      onClick={() => actions.viewSection(section.id)}
      className={CARD}
    >
      <div className={cn("flex items-center gap-2", !showTile && TILELESS_ROW)}>
        {showTile && <CollectionTile icon={LayerIcon} bare />}
        {actions.favoriteSections.has(section.id) && <FavoriteMark />}
      </div>
      <SectionMenu section={section} stats={stats} variant="card" />
      <button
        type="button"
        onClick={(event) => {
          event.stopPropagation();
          actions.viewSection(section.id);
        }}
        className={CARD_TITLE}
      >
        <span className="line-clamp-2">{section.name}</span>
      </button>
      <CardFooter
        meta={sectionCountLabel(stats, t)}
        date={formatDate(sectionTime(section, stats, actions.dateField), actions.dateField, undefined, locale, t)}
      />
    </div>
  );
});

export const SectionRow = memo(function SectionRow({
  section,
  stats,
  layout = "own",
  showTile = true,
}: {
  section: SidebarCustomSection;
  stats?: SectionStats;
  layout?: CollectionRowLayout;
  showTile?: boolean;
}) {
  const t = useT();
  const locale = useLocale();
  useTimeFormat();
  const actions = useChatsActions();
  return (
    // biome-ignore lint/a11y/useKeyWithClickEvents: the name button is the keyboard target
    <div
      onClick={() => actions.viewSection(section.id)}
      className={cn(
        "group/chat relative flex cursor-pointer items-center gap-4 rounded-md transition-colors hover:bg-muted dark:hover:bg-muted/60",
        ROW_INSET,
      )}
    >
      <div className={cn("flex min-w-0 flex-1 items-center gap-4 py-2", !showTile && TILELESS_ROW_NAME)}>
        {showTile && <CollectionTile icon={LayerIcon} />}
        <span className="flex min-w-0 items-center gap-2">
          <button
            type="button"
            onClick={(event) => {
              event.stopPropagation();
              actions.viewSection(section.id);
            }}
            className="truncate rounded-full text-left text-ui-13 text-foreground outline-none focus-visible:ring-2 focus-visible:ring-ring"
          >
            {section.name}
          </button>
          {actions.favoriteSections.has(section.id) && <FavoriteMark />}
          {layout === "files" && (
            <CollectionCount>{sectionCountLabel(stats, t)}</CollectionCount>
          )}
        </span>
      </div>
      {layout === "files" ? (
        <FileColumns modified={sectionTime(section, stats, "modified")} />
      ) : (
        <>
          {layout === "location" && <span className={LOCATION_COLUMN} />}
          <span className={cn(CONTENTS_COLUMN, CELL)}>
            {sectionCountLabel(stats, t)}
          </span>
          <span className={cn(DATE_COLUMN, CELL)}>
            {formatDate(
              sectionTime(section, stats, actions.dateField),
              actions.dateField,
              undefined,
              locale,
              t,
            )}
          </span>
        </>
      )}
      <SectionMenu section={section} stats={stats} variant="row" />
    </div>
  );
});

export function SectionListHeader({ date }: { date: DateColumn }) {
  const t = useT();
  const { dateField } = useChatsActions();
  return (
    <div
      className={cn(
        "flex items-center gap-4 pb-2 text-ui-12p5 text-muted-foreground",
        ROW_INSET,
      )}
    >
      <span className="min-w-0 flex-1">{t("library.list.name")}</span>
      <span className={CONTENTS_COLUMN}>
        {t("library.chats.list.contents")}
      </span>
      <DateHeader {...date} field={dateField} />
      <span className="w-8 shrink-0" />
    </div>
  );
}

function FavoriteTile({
  title,
  icon,
  time,
  onOpen,
  menu,
}: {
  title: string;
  icon: ReactNode;
  time: number;
  onOpen: () => void;
  menu: ReactNode;
}) {
  const locale = useLocale();
  useTimeFormat();
  const showTime = useLibrarySettingsStore((s) => s.showCardDates);
  return (
    <div className="group/library-card group/chat relative">
      <button
        type="button"
        aria-label={title}
        onClick={onOpen}
        className={cn(
          "block w-full overflow-hidden rounded-2xl text-left outline-none transition focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background",
          FILE_CARD_SURFACE,
        )}
      >
        <div className="grid aspect-square grid-cols-[minmax(0,1fr)] grid-rows-[auto_1fr_auto] px-5 pt-5 pb-3.5">
          <p className="line-clamp-2 min-h-[2.75em] break-words font-medium text-ui-12p5 leading-snug text-foreground">
            {title}
          </p>
          <div className="flex flex-col items-center text-foreground before:flex-5 after:flex-7">
            {icon}
          </div>
          <p className="truncate pr-6 text-ui-11p5 text-muted-foreground">
            {showTime && time ? formatCardTime(time, locale) : ""}
          </p>
        </div>
      </button>
      {menu}
    </div>
  );
}

export const FavoriteChatTile = memo(function FavoriteChatTile({ chat }: { chat: SidebarItem }) {
  const t = useT();
  const actions = useChatsActions();
  const icon =
    chat.type === "compare" ? (
      <HugeiconsIcon icon={LayoutTwoColumnIcon} strokeWidth={1.5} className={FILE_CARD_ICON_CLASS} />
    ) : chat.isFork ? (
      <GitBranchIcon strokeWidth={1.5} className={FILE_CARD_ICON_CLASS} />
    ) : (
      <HugeiconsIcon
        icon={MessageCircleIcon}
        strokeWidth={1.5}
        className={FILE_CARD_ICON_CLASS}
      />
    );
  return (
    <FavoriteTile
      title={chatTitle(chat, t)}
      icon={icon}
      time={chatTime(chat, "modified")}
      onOpen={() => actions.open(chat)}
      menu={<ChatMenu chat={chat} archived={false} variant="card" />}
    />
  );
});

export const FavoriteProjectTile = memo(function FavoriteProjectTile({
  project,
  stats,
}: {
  project: ProjectRecord;
  stats?: ProjectStats;
}) {
  const actions = useChatsActions();
  return (
    <FavoriteTile
      title={project.name}
      icon={
        <HugeiconsIcon
          icon={ProjectIcon}
          strokeWidth={1.5}
          className={FILE_CARD_ICON_CLASS}
        />
      }
      time={projectTime(project, stats, "modified")}
      onOpen={() => actions.viewProject(project.id)}
      menu={<ProjectMenu project={project} stats={stats} variant="card" />}
    />
  );
});

export const FavoriteSectionTile = memo(function FavoriteSectionTile({
  section,
  stats,
}: {
  section: SidebarCustomSection;
  stats?: SectionStats;
}) {
  const actions = useChatsActions();
  return (
    <FavoriteTile
      title={section.name}
      icon={
        <HugeiconsIcon
          icon={LayerIcon}
          strokeWidth={1.5}
          className={FILE_CARD_ICON_CLASS}
        />
      }
      time={sectionTime(section, stats, "modified")}
      onOpen={() => actions.viewSection(section.id)}
      menu={<SectionMenu section={section} stats={stats} variant="card" />}
    />
  );
});
