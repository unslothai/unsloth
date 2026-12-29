// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Command,
  CommandDialog,
  CommandEmpty,
  CommandGroup,
  CommandList,
} from "@/components/ui/command";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { scheduleAfterModalClose } from "@/components/command-palette-helpers";
import { SegmentedPill } from "@/components/segmented-control";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { Copy01Icon } from "@/lib/copy-icon";
import { toast } from "@/lib/toast";
import {
  COMPOSER_INPUT_SELECTOR,
  isImeComposing,
  triggerShortcut,
  useShortcut,
  useShortcutAvailable,
  useShortcutLabel,
} from "@/features/settings/hooks/use-shortcut";
import type { ShortcutId } from "@/features/settings/lib/keyboard-shortcuts";
import { type TranslationKey, useT } from "@/i18n";
import { MessageCircleIcon, TestTubeOutlineIcon, TrashIcon } from "@/lib/hugeicons-derived";
import { buildBeside, buildEnd, useBuilt } from "@/lib/build-later";
import { cn } from "@/lib/utils";
import {
  Cancel01Icon,
  DashboardCircleIcon,
  ArchiveIcon,
  ArrowUpRight01Icon,
  Edit03Icon,
  MoreHorizontalIcon,
  PinIcon,
  PinOffIcon,
  ViewIcon,
  ViewOffSlashIcon,
  FlimSlateIcon,
  ImageIcon,
  LayoutTwoColumnIcon,
  PencilEdit02Icon,
  BubbleChatTemporaryIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { ProjectIcon } from "@/lib/project-icon";
import { foldSearchText, searchHaystack } from "@/lib/search-match";
import { useNavigate } from "@tanstack/react-router";
import { Command as CommandPrimitive } from "cmdk";
import { GitBranchIcon, type LucideIcon } from "lucide-react";
import { flushSync } from "react-dom";
import {
  type KeyboardEvent,
  type ReactNode,
  memo,
  useCallback,
  useDeferredValue,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import type {
  CachedInventoryRow,
  LocalInventoryRow,
} from "@/features/hub/inventory/types";
import type { ModelInventoryFormat } from "@/features/hub/inventory/api";
import { isHiddenModelId } from "@/features/hub/lib/hidden-models";
import { useHubInventory } from "@/features/hub/inventory/use-hub-inventory";
import { modelLabelKey } from "@/features/library/file-kind";
import { useChatProjects } from "../hooks/use-chat-projects";
import { useChatSidebarItems } from "../hooks/use-chat-sidebar-items";
import {
  type ChatSearchItem,
  chatSearchIndexHasRows,
  useChatSearchIndex,
} from "../hooks/use-chat-search-index";
import {
  type LibrarySearchEntry,
  libraryTime,
  useChatSearchSources,
} from "../hooks/use-chat-search-sources";
import { useUnloadedChatMatches } from "../hooks/use-unloaded-chat-matches";
import { useChatSearchStore } from "../stores/chat-search-store";
import { useChatRowActionsStore } from "../stores/chat-row-actions-store";
import { usePinnedProjectsStore } from "../stores/pinned-projects-store";
import { isCompactChatSearchList } from "../utils/chat-search-list-height";
import {
  ALL_TAB_GROUP_LIMIT,
  CHAT_SEARCH_KINDS,
  CHAT_SEARCH_TABS,
  type ChatSearchKind,
  type ChatSearchRow,
  type ChatSearchTab,
  answersSearch,
  filterRows,
  haystackMatches,
  nearlyAnswersSearch,
  queryTokens,
  recentRows,
  selectVisibleChats,
  stepTab,
  tabStepForKey,
} from "../utils/chat-search-tabs";

const LATER_ROWS = { first: 24, turn: "text" } as const;

type WhenKey = "today" | "pastWeek" | "pastMonth" | "older";

function whenKey(time: number): WhenKey {
  const diff = Date.now() - time;
  const day = 86_400_000;
  if (diff < day) return "today";
  if (diff < 7 * day) return "pastWeek";
  if (diff < 30 * day) return "pastMonth";
  return "older";
}

type RowIcon = IconSvgElement | LucideIcon;

interface Row extends ChatSearchRow {
  icon: RowIcon;
  meta?: string;
  /** Not a runnable model (embedder, STT, probe); listed only when queried. */
  hidden?: boolean;
  open: () => void;
}

type ActionId = Extract<
  ShortcutId,
  "newChat" | "newTemporaryChat" | "switchToTrain" | "switchToImages" | "switchToVideo"
>;

interface Action {
  id: ActionId;
  icon: IconSvgElement;
  labelKey: TranslationKey;
}

const ACTIONS: Action[] = [
  { id: "newChat", icon: PencilEdit02Icon, labelKey: "shell.search.newChat" },
  {
    id: "newTemporaryChat",
    icon: BubbleChatTemporaryIcon,
    labelKey: "shell.search.newTemporaryChat",
  },
  {
    id: "switchToTrain",
    icon: TestTubeOutlineIcon,
    labelKey: "shell.search.fineTune",
  },
  {
    id: "switchToImages",
    icon: ImageIcon,
    labelKey: "shell.search.generateImage",
  },
  {
    id: "switchToVideo",
    icon: FlimSlateIcon,
    labelKey: "shell.search.generateVideo",
  },
];

const NAVIGATION_KEYS = new Set(["ArrowUp", "ArrowDown", "Home", "End", "PageUp", "PageDown"]);

const ROW_CLASS =
  "group/row relative flex cursor-pointer select-none items-center gap-3 rounded-xl px-3 py-2.5 text-sm outline-hidden data-selected:bg-muted data-selected:text-foreground";

interface MenuEntry {
  key: string;
  icon: IconSvgElement;
  label: string;
  run: () => void;
  destructive?: boolean;
}

const SEARCH_SURFACE = ".chat-search-surface";

export function ChatSearchDialog() {
  const t = useT();
  const isOpen = useChatSearchStore((s) => s.isOpen);
  const setOpen = useChatSearchStore((s) => s.setOpen);
  const close = useChatSearchStore((s) => s.close);
  const opener = useChatSearchStore((s) => s.opener);
  const navigate = useNavigate();
  const { items, loading } = useChatSearchIndex(isOpen);
  const { items: threads } = useChatSidebarItems({
    enabled: isOpen,
    requireMessages: false,
  });
  const { projects, hasLoaded: projectsLoaded } = useChatProjects();
  const sources = useChatSearchSources(isOpen);
  const { cachedRows, localRows, downloadedReady } = useHubInventory({
    kind: "models",
    enabled: isOpen,
  });
  const [query, setQuery] = useState("");
  const [tab, setTab] = useState<ChatSearchTab>("all");
  // Pin the highlight to the first row until the user moves it; later-loading kinds can sort above it.
  const [selected, setSelected] = useState("");
  const [moved, setMoved] = useState(false);
  const deferredQuery = useDeferredValue(query);
  // The deferred value must not hold a previous filter over a reopened dialog.
  const activeQuery = query === "" ? "" : deferredQuery;
  const unloadedIds = useMemo(
    () => isOpen ? items.flatMap((item) => item.unloadedThreadIds ?? []) : [],
    [isOpen, items],
  );
  const unloaded = useUnloadedChatMatches(query, unloadedIds);
  const [menuKey, setMenuKey] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const actionsFor = useChatRowActionsStore((s) => s.actionsFor);
  const pinnedProjectIds = usePinnedProjectsStore((s) => s.pinnedIds);
  const toggleProjectPin = usePinnedProjectsStore((s) => s.togglePin);
  const [compactList, setCompactList] = useState(() =>
    isCompactChatSearchList(true, chatSearchIndexHasRows()),
  );

  // Availability can change while open, so it gates the selection keys too.
  const available: Record<ActionId, boolean> = {
    newChat: useShortcutAvailable("newChat", false),
    newTemporaryChat: useShortcutAvailable("newTemporaryChat", false),
    switchToTrain: useShortcutAvailable("switchToTrain", false),
    switchToImages: useShortcutAvailable("switchToImages", false),
    switchToVideo: useShortcutAvailable("switchToVideo", false),
  };
  const otherRows =
    projects.length > 0 ||
    sources.files.length > 0 ||
    sources.fineTunes.length > 0 ||
    cachedRows.length > 0 ||
    localRows.length > 0 ||
    Object.values(available).some(Boolean);

  // Reset in render, not an effect: Radix mounts the portal as this render commits.
  const [wasOpen, setWasOpen] = useState(isOpen);
  if (isOpen !== wasOpen) {
    setWasOpen(isOpen);
    if (isOpen) {
      setQuery("");
      setTab("all");
      setMoved(false);
      setSelected("");
      setMenuKey(null);
      setCompactList(
        isCompactChatSearchList(true, otherRows || chatSearchIndexHasRows()),
      );
    }
  } else if (
    compactList !==
    isCompactChatSearchList(compactList, otherRows || items.length > 0)
  ) {
    setCompactList(false);
  }

  // Only the composer passes: an editor in other fields may chord on Cmd-K.
  useShortcut("searchChats", () => useChatSearchStore.getState().open(), {
    skipInTextFields: true,
    textFieldException: COMPOSER_INPUT_SELECTOR,
  });

  const go = (to: () => void) => () => {
    to();
    close();
  };

  const chats = useMemo(() => {
    const untitled = foldSearchText(t("shell.search.untitledChat"));
    const compare = foldSearchText(t("shell.search.compare"));
    return items.map((item) => {
      const extra = [
        item.title ? "" : untitled,
        item.type === "compare" ? compare : "",
      ].join(" ").trim();
      return extra
        ? {
            ...item,
            userSearchText: `${item.userSearchText} ${extra}`,
            searchText: `${item.searchText} ${extra}`,
          }
        : item;
    });
  }, [items, t]);

  const rowsByKind = useMemo<Record<Exclude<ChatSearchKind, "chats">, Row[]>>(() => {
    const newestChat = new Map<string, number>();
    for (const thread of threads) {
      if (!thread.projectId) continue;
      newestChat.set(
        thread.projectId,
        Math.max(newestChat.get(thread.projectId) ?? 0, thread.updatedAt),
      );
    }
    const activityAt = (project: (typeof projects)[number]) =>
      Math.max(project.updatedAt ?? project.createdAt, newestChat.get(project.id) ?? 0);
    return {
      projects: projects
        .filter((project) => !project.archived)
        .map((project) => ({
          key: `project:${project.id}`,
          kind: "projects" as const,
          title: project.name,
          time: activityAt(project),
          haystack: foldSearchText(project.name),
          icon: ProjectIcon,
          open: () =>
            navigate({ to: "/chat", search: { project: project.id } }),
        }))
        .sort((a, b) => b.time - a.time),
      files: sources.files.map((entry) => libraryRow(entry, "files", navigate)),
      models: [
        ...downloadedModelRows(cachedRows, localRows, navigate),
        ...sources.fineTunes.map((entry) => {
          const row = libraryRow(entry, "models", navigate);
          const label = t(modelLabelKey(entry.item) ?? "library.modelKind.model");
          return { ...row, meta: label, haystack: `${row.haystack} ${foldSearchText(label)}` };
        }),
      ].sort((a, b) => b.time - a.time),
    };
  }, [projects, threads, sources, cachedRows, localRows, navigate, t]);

  const matchAll = useCallback(
    (
      search: string,
      answers = nearlyAnswersSearch,
    ): Record<ChatSearchKind, Row[]> => ({
      chats: selectVisibleChats(
        chats,
        search,
        answers(unloaded.answer, search) ? unloaded.answer : undefined,
      ).flatMap((tier) =>
        tier
          .map((item) => chatRow(item, t, navigate))
          .sort((a, b) => b.time - a.time),
      ),
      projects: filterRows(rowsByKind.projects, search),
      files: filterRows(rowsByKind.files, search),
      models: filterRows(
        queryTokens(search).length > 0
          ? rowsByKind.models
          : rowsByKind.models.filter((row) => !row.hidden),
        search,
      ),
    }),
    [chats, unloaded.answer, rowsByKind, t, navigate],
  );
  const matched = useMemo(() => matchAll(activeQuery), [matchAll, activeQuery]);

  const hasQuery = queryTokens(activeQuery).length > 0;
  // Live query: Enter must never run an action the input no longer matches.
  const visibleActions = ACTIONS.filter(
    (action) =>
      available[action.id] &&
      haystackMatches(foldSearchText(t(action.labelKey)), queryTokens(query)),
  );

  const groupsFor = (
    rows: Record<ChatSearchKind, Row[]>,
    queried: boolean,
  ): { heading?: string; rows: Row[] }[] =>
    tab !== "all"
      ? [{ rows: rows[tab] }]
      : queried
        ? CHAT_SEARCH_KINDS.map((kind) => ({
            heading: t(`shell.search.tabs.${kind}`),
            rows: rows[kind].slice(0, ALL_TAB_GROUP_LIMIT),
          }))
        : [{ heading: t("shell.search.recents"), rows: recentRows(rows) }];
  const groups = groupsFor(matched, hasQuery);
  const showActions = tab === "all" && visibleActions.length > 0;
  const rowCount = groups.reduce((sum, group) => sum + group.rows.length, 0);
  const firstKey =
    groups.find((group) => group.rows.length > 0)?.rows[0].key ??
    (showActions ? `action:${visibleActions[0].id}` : "");
  const shownKeys = new Set([
    ...groups.flatMap((group) => group.rows.map((row) => row.key)),
    ...(showActions ? visibleActions.map((action) => `action:${action.id}`) : []),
  ]);

  const current = moved && shownKeys.has(selected) ? selected : firstKey;
  const threadById = useMemo(
    () => new Map(threads.map((thread) => [thread.id, thread])),
    [threads],
  );

  // Rename and Delete open dialogs, which must wait for this one to unmount.
  const afterClose = (action: () => void) => () => {
    close();
    scheduleAfterModalClose(
      action,
      () => document.querySelector(SEARCH_SURFACE) !== null,
    );
  };

  const menuFor = (row: Row): MenuEntry[] => {
    const entries: MenuEntry[] = [
      { key: "open", icon: ArrowUpRight01Icon, label: t("shell.search.menu.open"), run: () => activate(row) },
    ];
    const id = row.key.slice(row.key.indexOf(":") + 1);
    if (row.kind === "chats") {
      const item = threadById.get(id);
      const actions = item && actionsFor ? actionsFor(item) : null;
      if (actions) {
        entries.push(
          {
            key: "pin",
            icon: actions.pinned ? PinOffIcon : PinIcon,
            label: t(actions.pinned ? "shell.search.menu.unpin" : "shell.search.menu.pin"),
            run: actions.togglePin,
          },
          { key: "rename", icon: Edit03Icon, label: t("shell.search.menu.rename"), run: afterClose(actions.rename) },
          { key: "archive", icon: ArchiveIcon, label: t("shell.search.menu.archive"), run: actions.archive },
          {
            key: "unread",
            icon: actions.unread ? ViewIcon : ViewOffSlashIcon,
            label: t(actions.unread ? "shell.search.menu.markRead" : "shell.search.menu.markUnread"),
            run: actions.toggleUnread,
          },
          {
            key: "delete",
            icon: TrashIcon,
            label: t("shell.search.menu.delete"),
            run: afterClose(actions.remove),
            destructive: true,
          },
        );
      }
    } else if (row.kind === "projects") {
      const pinned = pinnedProjectIds.includes(id);
      entries.push({
        key: "pin",
        icon: pinned ? PinOffIcon : PinIcon,
        label: t(
          pinned ? "shell.search.menu.unpin" : "shell.search.menu.pin",
        ),
        run: () => toggleProjectPin(id),
      });
    } else {
      entries.push({
        key: "copy",
        icon: Copy01Icon,
        label: t("shell.search.menu.copyName"),
        run: () =>
          void copyToClipboard(row.title).then((ok) => {
            if (ok) toast.success(t("shell.search.menu.copied"));
          }),
      });
    }
    return entries;
  };

  const openMenu = (key: string) => {
    if (!key.startsWith("action:")) setMenuKey(key);
  };

  const activate = (row: Row) => {
    // The list can trail the input; only open rows the live query matches.
    if (query === activeQuery && !unloaded.loading) return go(row.open)();
    const live = matchAll(query, answersSearch);
    const inRows = (rows: Record<ChatSearchKind, Row[]>) =>
      rows[row.kind].some((match) => match.key === row.key);
    if (inRows(live)) return go(row.open)();
    // An older chat waits for the server's answer to the live query.
    if (inRows(matchAll(query))) return;
    if (moved) return;
    const first = groupsFor(live, queryTokens(query).length > 0).find(
      (group) => group.rows.length > 0,
    )?.rows[0];
    if (first) go(first.open)();
    else if (showActions) go(() => void triggerShortcut(visibleActions[0].id))();
  };

  const latest = useRef({ activate, openMenu });
  useLayoutEffect(() => {
    latest.current = { activate, openMenu };
  });
  const calls = useMemo<RowCalls>(
    () => ({
      activate: (row) => latest.current.activate(row),
      openMenu: (key) => {
        setSelected(key);
        setMoved(true);
        latest.current.openMenu(key);
      },
    }),
    [],
  );

  const switchTab = (next: ChatSearchTab) => {
    setTab(next);
    setMoved(false);
    setSelected("");
  };

  const onInputKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (isImeComposing(event.nativeEvent)) return;
    if (event.altKey || event.metaKey || event.ctrlKey || event.shiftKey) return;
    const step = tabStepForKey(event.key, event.currentTarget);
    if (step === null) return;
    const next = stepTab(tab, step);
    if (next === tab) return;
    event.preventDefault();
    switchTab(next);
  };

  const chatsLoading = loading || unloaded.loading;
  const loadingByTab: Record<ChatSearchTab, boolean> = {
    chats: chatsLoading,
    projects: !projectsLoaded,
    files: !sources.ready,
    models: !downloadedReady || !sources.ready,
    all: chatsLoading || !projectsLoaded || !sources.ready || !downloadedReady,
  };
  const sourceLoading = loadingByTab[tab];
  const emptyText = sourceLoading
    ? t("shell.search.loading")
    : hasQuery
      ? t("shell.search.noMatches")
      : t(`shell.search.empty.${tab}`);

  return (
    <CommandDialog
      open={isOpen}
      onOpenChange={setOpen}
      onCloseAutoFocus={(event) => {
        if (opener?.isConnected) {
          event.preventDefault();
          opener.focus({ preventScroll: true });
        }
      }}
      className="chat-search-surface rounded-3xl! max-sm:rounded-none! top-[calc(50%+var(--studio-window-chrome-top,0px)/2)] -translate-y-1/2 w-[calc(680px*var(--ui-space-scale,1))] max-w-[calc(100%-2rem)] gap-0 p-0 ring-0 duration-[180ms] ease-[cubic-bezier(0.16,1,0.3,1)] sm:max-w-[calc(680px*var(--ui-space-scale,1))]"
      overlayClassName="bg-transparent supports-backdrop-filter:backdrop-blur-none"
    >
      <Command
        className="rounded-3xl p-0"
        shouldFilter={false}
        value={moved && shownKeys.has(selected) ? selected : firstKey}
        onValueChange={setSelected}
        onKeyDown={(e) => {
          if (NAVIGATION_KEYS.has(e.key)) setMoved(true);
          // cmdk moves among the rows that are built.
          const list = e.currentTarget;
          if (e.key === "End" || (e.key === "ArrowDown" && e.metaKey)) flushSync(() => buildEnd(list));
          else if (e.key.startsWith("Arrow") || e.ctrlKey) {
            flushSync(() => buildBeside(list.querySelector("[cmdk-item][aria-selected=true]")));
          }
          if (e.key === "Enter" && e.altKey && current) {
            // cmdk skips its own Enter handling once the event is prevented.
            e.preventDefault();
            openMenu(current);
          }
        }}
      >
        <div className="flex items-center gap-3 pt-4 pr-5 pb-2 pl-7">
          <CommandPrimitive.Input
            ref={inputRef}
            placeholder={t("shell.search.placeholder")}
            // Controlled: reopening mid exit-animation would otherwise keep cmdk's previous text.
            value={query}
            onValueChange={(value) => {
              setQuery(value);
              setMoved(false);
              setSelected("");
            }}
            onKeyDown={onInputKeyDown}
            className="h-9 flex-1 bg-transparent text-ui-16 outline-none placeholder:text-muted-foreground"
          />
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
        <div
          role="tablist"
          aria-label={t("shell.search.placeholder")}
          className="no-scrollbar flex overflow-x-auto border-b border-border/40 px-5 pt-1 pb-3"
        >
          <div className="hub-tab-toggle relative inline-flex h-9 shrink-0 items-center rounded-full">
          {CHAT_SEARCH_TABS.map((entry) => (
            <button
              key={entry}
              type="button"
              role="tab"
              aria-selected={entry === tab}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => switchTab(entry)}
              // cmdk runs the highlighted row on Enter; a focused tab must only switch.
              onKeyDown={(e) => {
                if (e.key === "Enter") e.stopPropagation();
              }}
              className={cn(
                "relative inline-flex h-9 shrink-0 items-center rounded-full px-3.5 text-sm font-medium transition-colors",
                entry === tab
                  ? "text-foreground"
                  : "text-muted-foreground hover:text-foreground",
              )}
            >
              {entry === tab && <SegmentedPill group="chat-search-tab-pill" />}
              {t(`shell.search.tabs.${entry}`)}
            </button>
          ))}
          </div>
        </div>
        <CommandList
          ref={watchListFade}
          onPointerMove={() => setMoved(true)}
          className={cn(
            "cmd-native-scrollbar hover-scrollbar px-3 py-1.5",
            "data-[more-below]:[mask-image:linear-gradient(to_bottom,#000_calc(100%-56px),rgb(0_0_0/0.55)_calc(100%-24px),transparent)]",
            compactList ? "max-h-[calc(420px*var(--ui-space-scale,1))]" : "h-[calc(420px*var(--ui-space-scale,1))] max-h-[60dvh]",
          )}
        >
          <CommandEmpty className="py-6 text-center text-xs text-muted-foreground">
            {emptyText}
          </CommandEmpty>
          {groups.map(
            (group) =>
              group.rows.length > 0 && (
                <CommandGroup
                  key={group.heading ?? tab}
                  heading={group.heading}
                  className="p-0"
                >
                  {group.rows.map((row, index) => {
                    const when = row.meta ?? t(`shell.search.when.${whenKey(row.time)}`);
                    const menuOpen = menuKey === row.key;
                    return (
                      <ResultRow
                        key={row.key}
                        order={index}
                        row={row}
                        when={when}
                        calls={calls}
                        menu={
                          (current === row.key || menuOpen) && (
                            <RowMenu
                              title={row.title}
                              subtitle={`${t(`shell.search.kinds.${row.kind}`)} · ${when}`}
                              entries={menuFor(row)}
                              open={menuOpen}
                              onOpenChange={(open) => setMenuKey(open ? row.key : null)}
                              onCloseFocus={() => inputRef.current?.focus({ preventScroll: true })}
                            />
                          )
                        }
                      />
                    );
                  })}
                </CommandGroup>
              ),
          )}
          {showActions && (
            <CommandGroup
              heading={t("shell.search.actions")}
              className={cn("p-0", rowCount > 0 && "mt-2")}
            >
              {visibleActions.map((action) => (
                <ActionItem
                  key={action.id}
                  action={action}
                  onSelect={go(() => void triggerShortcut(action.id))}
                />
              ))}
            </CommandGroup>
          )}
        </CommandList>
        <div className="flex items-center gap-5 border-t border-border/40 px-7 py-3 text-ui-12 text-muted-foreground max-sm:hidden pointer-coarse:hidden">
          <FooterHint label={t("shell.search.footer.close")}>
            <Key>Esc</Key>
          </FooterHint>
          <FooterHint label={t("shell.search.footer.changeType")}>
            <Key>←</Key>
            <Key>→</Key>
          </FooterHint>
          <FooterHint label={t("shell.search.footer.actions")}>
            <Key>{ALT_KEY}</Key>
            <Key>↵</Key>
          </FooterHint>
          <span className="ml-auto">
            <FooterHint label={t("shell.search.footer.open")}>
              <Key>↵</Key>
            </FooterHint>
          </span>
        </div>
      </Command>
    </CommandDialog>
  );
}

function watchListFade(list: HTMLDivElement | null) {
  if (!list) return;
  const update = () =>
    list.toggleAttribute("data-more-below", list.scrollHeight - list.scrollTop - list.clientHeight > 1);
  const observer = new ResizeObserver(update);
  observer.observe(list);
  if (list.firstElementChild) observer.observe(list.firstElementChild);
  list.addEventListener("scroll", update, { passive: true });
  update();
  return () => {
    observer.disconnect();
    list.removeEventListener("scroll", update);
  };
}

const FORMAT_LABELS: Partial<Record<ModelInventoryFormat, string>> = {
  gguf: "GGUF",
  safetensors: "Safetensors",
  checkpoint: "Safetensors",
  adapter: "Adapter",
};

function downloadedModelRows(
  cachedRows: readonly CachedInventoryRow[],
  localRows: readonly LocalInventoryRow[],
  navigate: ReturnType<typeof useNavigate>,
): Row[] {
  const open = (id: string) => () =>
    navigate({ to: "/hub", search: { tab: "downloaded", model: id } });
  const cached = cachedRows
    .filter(
      (row) =>
        !row.partial &&
        !(row.optimistic && isHiddenModelId(row.id, row.repoId, row.cachePath)),
    )
    .map(
      (row): Row => ({
        key: `hub-cache:${row.id}`,
        kind: "models",
        title: row.repoId,
        time: row.lastModified ?? 0,
        haystack: searchHaystack(
          row.repoId,
          row.formatVariant,
          row.modelFormat,
          FORMAT_LABELS[row.modelFormat],
        ),
        icon: DashboardCircleIcon,
        meta: FORMAT_LABELS[row.modelFormat],
        open: open(row.id),
      }),
    );
  const local = localRows
    .filter((row) => !row.partial)
    .map((row): Row => {
      const title = row.displayName || row.title;
      return {
        key: `hub-local:${row.id}`,
        kind: "models",
        title,
        time: row.updatedAt ?? 0,
        haystack: searchHaystack(
          title,
          row.repoId,
          row.sourceLabel,
          row.path,
          row.modelFormat,
          FORMAT_LABELS[row.modelFormat],
        ),
        icon: DashboardCircleIcon,
        meta: row.sourceLabel,
        hidden: isHiddenModelId(row.id, row.repoId, row.path, row.title),
        open: open(row.id),
      };
    });
  return [...cached, ...local];
}

function chatRow(
  item: ChatSearchItem,
  t: ReturnType<typeof useT>,
  navigate: ReturnType<typeof useNavigate>,
): Row {
  return {
    key: `chat:${item.id}`,
    kind: "chats",
    title: item.title || t("shell.search.untitledChat"),
    time: item.updatedAt ?? item.createdAt,
    haystack: item.searchText,
    icon:
      item.type === "compare"
        ? LayoutTwoColumnIcon
        : item.isFork
          ? GitBranchIcon
          : MessageCircleIcon,
    meta: item.type === "compare" ? t("shell.search.compare") : undefined,
    open: () =>
      navigate({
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
      }),
  };
}

function libraryRow(
  { item, icon }: LibrarySearchEntry,
  kind: "files" | "models",
  navigate: ReturnType<typeof useNavigate>,
): Row {
  return {
    key: `library:${item.id}`,
    kind,
    title: item.name,
    time: libraryTime(item),
    haystack: searchHaystack(
      item.name,
      item.fileName,
      item.threadTitle,
      item.model?.baseModel,
    ),
    icon,
    open: () =>
      navigate({
        to: "/library",
        search: { show: kind === "models" ? "models" : "all", item: item.id },
      }),
  };
}

interface RowCalls {
  activate: (row: Row) => void;
  openMenu: (key: string) => void;
}

interface ResultRowProps {
  row: Row;
  when: string;
  menu: ReactNode;
  calls: RowCalls;
}

/** Rows not near get only their text in idle time, for find in page and screen readers. */
const ResultRow = memo(function ResultRow({ order, ...result }: ResultRowProps & { order: number }) {
  const placeholder = useRef<HTMLDivElement>(null);
  const { row, when, menu, calls } = result;
  const stage = useBuilt(placeholder, menu ? 0 : order, LATER_ROWS);
  if (stage === "built") return <BuiltResultRow {...result} />;
  return (
    <div
      ref={placeholder}
      role="option"
      aria-selected={false}
      onClick={() => calls.activate(row)}
      className={ROW_CLASS}
    >
      <span className={GLYPH_CLASS} />
      {stage === "text" ? (
        <RowText title={row.title} when={when} />
      ) : (
        <span className="text-ui-14">&nbsp;</span>
      )}
    </div>
  );
});

function RowText({ title, when, hideWhen }: { title: string; when: string; hideWhen?: boolean }) {
  return (
    <>
      <span className="min-w-0 flex-1 truncate text-ui-14">{title}</span>
      <span className={cn("shrink-0 text-ui-12 text-muted-foreground", hideWhen && "invisible")}>{when}</span>
    </>
  );
}

const BuiltResultRow = memo(function BuiltResultRow({ row, when, menu, calls }: ResultRowProps) {
  return (
    <CommandPrimitive.Item
      value={row.key}
      onSelect={() => calls.activate(row)}
      onContextMenu={(e) => {
        e.preventDefault();
        calls.openMenu(row.key);
      }}
      className={ROW_CLASS}
    >
      <RowGlyph icon={row.icon} />
      <RowText title={row.title} when={when} hideWhen={Boolean(menu)} />
      {menu}
    </CommandPrimitive.Item>
  );
});

function ActionItem({
  action,
  onSelect,
}: {
  action: Action;
  onSelect: () => void;
}) {
  const t = useT();
  const label = useShortcutLabel(action.id);
  return (
    <CommandPrimitive.Item
      value={`action:${action.id}`}
      onSelect={onSelect}
      className={ROW_CLASS}
    >
      <RowGlyph icon={action.icon} />
      <span className="min-w-0 flex-1 truncate text-ui-14">
        {t(action.labelKey)}
      </span>
      {label && <span className={SHORTCUT_PILL}>{label}</span>}
    </CommandPrimitive.Item>
  );
}

const GLYPH_CLASS = "size-[calc(18px*var(--ui-space-scale,1))] shrink-0 text-muted-foreground";

const SHORTCUT_PILL =
  "inline-flex pointer-coarse:hidden h-6 min-w-6 shrink-0 items-center justify-center gap-0.5 rounded-full bg-muted px-2 font-sans text-ui-12 text-muted-foreground group-data-selected/row:bg-background group-data-highlighted/dropdown-menu-item:bg-background";

const ALT_KEY =
  typeof navigator !== "undefined" && /Mac|iPhone|iPad/.test(navigator.platform) ? "⌥" : "Alt";

function RowMenu({
  title,
  subtitle,
  entries,
  open,
  onOpenChange,
  onCloseFocus,
}: {
  title: string;
  subtitle: string;
  entries: MenuEntry[];
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onCloseFocus: () => void;
}) {
  const t = useT();
  const run = (entry: MenuEntry) => {
    onOpenChange(false);
    entry.run();
  };
  return (
    <DropdownMenu open={open} onOpenChange={onOpenChange}>
      <DropdownMenuTrigger asChild>
        <button
          type="button"
          aria-label={t("shell.search.menu.more", { title })}
          onClick={(e) => e.stopPropagation()}
          onKeyDown={(e) => {
            if (e.key === "Enter") e.stopPropagation();
          }}
          className="absolute top-1/2 right-2 flex size-7 -translate-y-1/2 items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-background/70 hover:text-foreground data-[state=open]:text-foreground"
        >
          <HugeiconsIcon icon={MoreHorizontalIcon} strokeWidth={2} className="size-4" />
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent
        side="right"
        align="start"
        sideOffset={12}
        className="w-[calc(240px*var(--ui-space-scale,1))] rounded-2xl p-1.5"
        onCloseAutoFocus={(e) => {
          e.preventDefault();
          onCloseFocus();
        }}
        // React bubbles portal events to the row, whose click would also open the result.
        onClick={(e) => e.stopPropagation()}
        onKeyDown={(e) => {
          e.stopPropagation();
          const index = Number(e.key) - 1;
          if (/^[1-9]$/.test(e.key) && entries[index]) {
            e.preventDefault();
            run(entries[index]);
          }
        }}
      >
        <div className="px-3 pt-2 pb-2.5">
          <div className="truncate text-ui-14 font-medium text-foreground">{title}</div>
          <div className="truncate text-ui-12 text-muted-foreground">{subtitle}</div>
        </div>
        <DropdownMenuSeparator />
        {entries.map((entry, index) => (
          <MenuRow key={entry.key} entry={entry} index={index} onRun={run} />
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

function MenuRow({
  entry,
  index,
  onRun,
}: {
  entry: MenuEntry;
  index: number;
  onRun: (entry: MenuEntry) => void;
}) {
  return (
    <>
      {entry.destructive && <DropdownMenuSeparator />}
      <DropdownMenuItem
        variant={entry.destructive ? "destructive" : "default"}
        onSelect={() => onRun(entry)}
      >
        <HugeiconsIcon icon={entry.icon} strokeWidth={1.75} className="size-icon" />
        <span className="flex-1">{entry.label}</span>
        <kbd className={SHORTCUT_PILL}>{index + 1}</kbd>
      </DropdownMenuItem>
    </>
  );
}

function RowGlyph({ icon }: { icon: RowIcon }) {
  if (isHugeicon(icon)) {
    return <HugeiconsIcon icon={icon} strokeWidth={1.75} className={GLYPH_CLASS} />;
  }
  const Icon = icon;
  return <Icon strokeWidth={1.75} className={GLYPH_CLASS} />;
}

function isHugeicon(icon: RowIcon): icon is IconSvgElement {
  return Array.isArray(icon);
}

function FooterHint({ label, children }: { label: string; children: ReactNode }) {
  return (
    <span className="flex items-center gap-1.5">
      {label}
      <span className="flex items-center gap-1">{children}</span>
    </span>
  );
}

function Key({ children }: { children: ReactNode }) {
  return (
    <kbd className={SHORTCUT_PILL}>
      {children}
    </kbd>
  );
}
