// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Thread } from "@/components/assistant-ui/thread";
import { ComposerModelPickerContext, useSideChatModelPickerSource } from "@/components/assistant-ui/composer-model-picker/context";
import { SurfaceTabIdContext, useBrowserStore } from "@/features/browser";
import { useNativeFileDrop } from "@/features/native-intents/use-native-file-drop";
import { threadOfChatKey } from "@/features/browser/editor-preview-tab";
import { chatKeyOfThread, currentEntry, onChatAdopted, reopenedFrom } from "@/features/browser/store";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Tooltip, TooltipContent } from "@/components/ui/tooltip";
import { useLocale, useT } from "@/i18n";
import { timeAgo } from "../lib/time-ago";
import { type ThreadRuntime, useAui, useAuiState } from "@assistant-ui/react";
import {
  Clock01Icon,
  MessageCirclePlusIcon,
  PencilEdit02Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { Tooltip as TooltipPrimitive } from "radix-ui";
import { useCallback, useContext, useEffect, useMemo, useRef } from "react";
import { createPortal } from "react-dom";
import { create } from "zustand";
import { useShallow } from "zustand/react/shallow";
import { repoCopy, repoWhileRunning, repoWithDates, sameRepo, sideChatHistory } from "../lib/side-chat";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { toast } from "@/lib/toast";
import { ChatActiveContext, ChatRuntimeProvider, useChatActive } from "../runtime-provider";
import { useSelectionQuotes } from "../quotes/selection-quotes-store";
import {
  SideChatOriginContext,
  endSplitView,
  followMainThread,
  setMainChat,
  takeSideChatQuotes,
  threadOfChat,
  useSideChatInbox,
  useSplitView,
} from "../side-chat-return";
import { forgetChatPermissions, shareLevelWithSideChat, useChatRuntimeStore } from "../stores/chat-runtime-store";
import { trackThreadScroll } from "../thread-scroll-flag";
import { onChatThreadsDeleted } from "../utils/chat-thread-tombstones";
import { CHAT_FILE_ICON_BUTTON } from "./chat-file-icon";
import {
  type SideChatSession,
  adoptSideChats,
  bindSideChatTab,
  closedSideChats,
  deleteSideChat,
  forgetSideChats,
  loadSideChat,
  newSideChatId,
  releaseSideChatTab,
  restoreSideChatTab,
  saveSideChat,
  sideChatTitle,
  tabSideChatCopy,
  tabSideChatTemporary,
  useSideChatHistory,
} from "../stores/side-chat-history";

type MessageLike = { role: string; content: readonly unknown[] };

let mainThreadMessages: () => readonly MessageLike[] = () => [];

export function MainThreadBridge() {
  const aui = useAui();
  const shown = useChatActive();
  // Runs even when no side chat is open.
  useEffect(followMainChats, []);
  useEffect(() => {
    if (!shown) return;
    mainThreadMessages = () =>
      aui.thread().getState().messages as readonly MessageLike[];
    setMainChat({
      chat: () => useBrowserStore.getState().chat,
      composerKey: () => aui.threadListItem().getState().id,
    });
    return () => {
      mainThreadMessages = () => [];
      setMainChat(null);
    };
  }, [aui, shown]);
  const chat = useBrowserStore((state) => state.chat);
  const itemId = useAuiState(({ threadListItem }) => threadListItem.id);
  const threadId = useAuiState(({ threadListItem }) => threadListItem.remoteId);
  useEffect(() => {
    if (shown) followMainThread(chat, itemId, threadId ?? null);
  }, [shown, chat, itemId, threadId]);
  const splitting = useSplitView((state) => state.chat);
  const loaded = useAuiState(({ thread }) => !thread.isLoading && thread.messages.length > 0);
  useEffect(() => {
    if (!shown || !loaded || !splitting || !threadId) return;
    if (threadOfChatKey(splitting) !== threadId || threadOfChat(chat) !== threadId) return;
    endSplitView();
    copyBeside(chat, aui.thread().export(), aui.thread().getState().isRunning);
  }, [aui, shown, loaded, splitting, chat, threadId]);
  return null;
}

// What each mounted side chat shows instead of its own; false while it is answering.
const sideChatSwitches = new Map<string, (session: SideChatSession) => boolean>();

function copyBeside(chat: string, main: ReturnType<ThreadRuntime["export"]>, running: boolean): void {
  const browser = useBrowserStore.getState();
  browser.openSurface({ surface: "side" });
  const active = () => useBrowserStore.getState().activeTabId as string;
  const before = tabSideChatCopy(active());
  const head = (before?.repo as typeof main | undefined)?.headId;
  // Nothing was said on either side since the last copy.
  if (before?.copyOf && before.copyOf === main.headId && head?.startsWith(`${before.id}-`)) return;
  const id = newSideChatId();
  const repo = repoCopy(main, id);
  const session: SideChatSession = {
    id,
    chat,
    title: threadTitle(repo.messages.map(({ message }) => message)),
    updatedAt: Date.now(),
    repo,
    copyOf: running ? "" : (main.headId ?? ""),
    ...(useChatRuntimeStore.getState().incognito ? { temporary: true } : {}),
  };
  saveSideChat(session);
  const show = sideChatSwitches.get(active());
  if (show?.(session)) return;
  if (show) {
    browser.duplicateTab(active());
    browser.renameTab(active(), "");
  }
  bindSideChatTab(active(), id);
}

const useSideChatRunningStore = create<{
  running: Record<string, { chat: string; running: boolean; stop: () => void }>;
}>(() => ({ running: {} }));

export function useSideChatRunning(chat: string): boolean {
  return useSideChatRunningStore((state) =>
    Object.values(state.running).some((entry) => entry.chat === chat && entry.running),
  );
}

export function stopSideChats(chat: string): void {
  for (const entry of Object.values(useSideChatRunningStore.getState().running))
    if (entry.chat === chat && entry.running) entry.stop();
}

function SideChatLink({ tabId, chat }: { tabId: string; chat: string }) {
  const aui = useAui();
  const running = useAuiState(({ thread }) => thread.isRunning);
  useEffect(() => {
    useSideChatRunningStore.setState((state) => ({
      running: {
        ...state.running,
        [tabId]: { chat, running, stop: () => aui.thread().cancelRun() },
      },
    }));
  }, [aui, tabId, chat, running]);
  useEffect(
    () => () =>
      useSideChatRunningStore.setState((state) => {
        const { [tabId]: _gone, ...running } = state.running;
        return { running };
      }),
    [tabId],
  );
  return null;
}

function SideChatInboxReader({ tabId }: { tabId: string }) {
  const aui = useAui();
  const waiting = useSideChatInbox((state) => (state.byTab[tabId]?.length ?? 0) > 0);
  useEffect(() => {
    if (!waiting) return;
    const key = aui.threadListItem().getState().id;
    for (const text of takeSideChatQuotes(tabId)) useSelectionQuotes.getState().add(key, text, null);
  }, [aui, tabId, waiting]);
  return null;
}

let followingChats = false;
function followMainChats(): void {
  if (followingChats) return;
  followingChats = true;
  onChatAdopted(adoptSideChats);
  onChatThreadsDeleted((threadIds) => {
    for (const threadId of threadIds) forgetSideChats(chatKeyOfThread(threadId));
  });
}

const MAX_RESTORES = 5;

// A save mid-switch would file one side chat as another.
const switchingTabs = new Set<string>();

function switchSideChat(
  tabId: string,
  threadId: string | undefined,
  session: SideChatSession | null,
  show: () => void,
): void {
  // The tab keeps its thread id, so the last side chat's grants would carry over.
  if (threadId) forgetChatPermissions(threadId);
  switchingTabs.add(tabId);
  try {
    bindSideChatTab(tabId, session?.id ?? null);
    useBrowserStore.getState().renameTab(tabId, session?.customTitle ?? "");
    show();
  } finally {
    switchingTabs.delete(tabId);
  }
}

function SideChatMemory({ tabId, chat }: { tabId: string; chat: string }) {
  const aui = useAui();
  const chatRef = useRef(chat);
  chatRef.current = chat;
  useEffect(() => {
    restoreSideChatTab(tabId, reopenedFrom.get(tabId));
    const shown = () => useBrowserStore.getState().chat === chatRef.current;
    let temporary = useChatRuntimeStore.getState().incognito && shown();
    const bound = () => {
      const { open, sessions } = useSideChatHistory.getState();
      return sessions.find(
        (session) => session.id === open[tabId] && session.chat === chatRef.current && session.repo !== undefined,
      );
    };
    let restores = 0;
    // The thread's own blank history can land after the first import.
    const restore = () => {
      const thread = aui.thread().getState();
      const saved = thread.messages.length === 0 && !thread.isLoading && restores < MAX_RESTORES ? bound() : undefined;
      if (!saved) return;
      restores++;
      aui.thread().import(repoWithDates(saved.repo));
    };
    if (bound()) restore();
    else bindSideChatTab(tabId, null);
    let named: string | null = null;
    const name = () => {
      const title = temporary || tabSideChatTemporary(tabId) ? "" : threadTitle(aui.thread().getState().messages);
      if (title === named) return;
      named = title;
      useBrowserStore.getState().updateTab(tabId, { title });
    };
    name();
    let last = "";
    let checked: { repo: unknown; customTitle: string | null } | null = null;
    let askedSaved = false;
    let titled: string | null = null;
    // A closed tab leaves the store before the last save.
    const tabTitle = () => {
      const tab = useBrowserStore.getState().tabs.find(({ id }) => id === tabId);
      if (tab) titled = tab.customTitle;
      return titled;
    };
    const save = (leaving = false) => {
      const thread = aui.thread().getState();
      if (switchingTabs.has(tabId) || thread.messages.length === 0) return;
      if (thread.isRunning && askedSaved && !leaving) return;
      askedSaved = thread.isRunning;
      const repo = repoWhileRunning(aui.thread().export(), leaving);
      if (repo.messages.length === 0) return;
      const customTitle = tabTitle();
      // Runs on every key press, and writing out a side chat with photos takes tens of milliseconds.
      if (!leaving && checked?.customTitle === customTitle && sameRepo(repo, checked.repo)) return;
      const key = JSON.stringify([repo, customTitle]);
      checked = { repo, customTitle };
      if (key === last) return;
      last = key;
      let sessionId = useSideChatHistory.getState().open[tabId];
      if (!sessionId) {
        sessionId = newSideChatId();
        bindSideChatTab(tabId, sessionId);
      }
      saveSideChat({
        id: sessionId,
        chat: chatRef.current,
        title: threadTitle(thread.messages),
        customTitle,
        updatedAt: Date.now(),
        repo,
        ...(temporary ? { temporary: true } : {}),
      });
    };
    const stop = aui.subscribe(() => {
      restore();
      name();
      save();
    });
    const stopTemporary = useChatRuntimeStore.subscribe((state) => {
      if (temporary || !state.incognito || !shown() || mainThreadMessages().length > 0) return;
      temporary = true;
      last = "";
      checked = null;
      name();
      save();
    });
    const stopSharing = shareLevelWithSideChat(() =>
      shown() ? aui.threadListItem().getState().remoteId : undefined,
    );
    tabTitle();
    const stopTitle = useBrowserStore.subscribe(() => {
      const before = titled;
      if (tabTitle() !== before) save();
    });
    const leave = () => save(true);
    sideChatSwitches.set(tabId, (session) => {
      if (aui.thread().getState().isRunning) return false;
      switchSideChat(tabId, aui.threadListItem().getState().remoteId, session, () =>
        aui.thread().import(repoWithDates(session.repo)),
      );
      return true;
    });
    window.addEventListener("pagehide", leave);
    return () => {
      sideChatSwitches.delete(tabId);
      stop();
      stopTemporary();
      stopSharing();
      stopTitle();
      window.removeEventListener("pagehide", leave);
      try {
        save(true);
      } catch {
      }
      releaseSideChatTab(tabId);
    };
  }, [aui, tabId]);
  return null;
}

function threadTitle(messages: readonly unknown[]): string {
  return sideChatTitle(messages as Parameters<typeof sideChatTitle>[0]);
}

function useReopen(tabId: string): (session: SideChatSession) => Promise<void> {
  const aui = useAui();
  return async ({ id }) => {
    const session = await loadSideChat(id);
    const open = useBrowserStore.getState().tabs.some((tab) => tab.id === tabId);
    if (session?.repo === undefined || !open || aui.thread().getState().isRunning) return;
    switchSideChat(tabId, aui.threadListItem().getState().remoteId, session, () =>
      aui.thread().import(repoWithDates(session.repo)),
    );
  };
}

function useClosedSideChats(chat: string): SideChatSession[] {
  return useSideChatHistory(useShallow((state) => closedSideChats(state, chat)));
}

const sessionTitle = ({ customTitle, title }: SideChatSession) =>
  customTitle || title;

function DeleteSideChat({ session }: { session: SideChatSession }) {
  const t = useT();
  const label = t("browser.surfaces.sideDelete", {
    title: sessionTitle(session) || t("browser.surfaces.side"),
  });
  const remove = () => {
    const undo = deleteSideChat(session.id);
    toast.success(t("browser.surfaces.sideDeleted"), {
      action: { label: t("browser.surfaces.sideUndo"), onClick: undo },
    });
  };
  return (
    <button
      type="button"
      data-side-chat-delete=""
      aria-label={label}
      title={label}
      onPointerDown={(event) => event.stopPropagation()}
      // Else the menu row opens the side chat.
      onPointerUp={(event) => event.stopPropagation()}
      onKeyDown={(event) => event.stopPropagation()}
      onClick={(event) => {
        event.stopPropagation();
        event.preventDefault();
        remove();
      }}
      className="-me-1 flex size-6 shrink-0 cursor-pointer items-center justify-center rounded-full text-muted-foreground transition-colors hover:text-destructive focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
    >
      <HugeiconsIcon icon={TrashIcon} strokeWidth={1.75} className="size-3.5" />
    </button>
  );
}

function SessionLabel({ session }: { session: SideChatSession }) {
  const t = useT();
  const locale = useLocale();
  return (
    <>
      <span dir="auto" className="min-w-0 flex-1 truncate text-start">
        {sessionTitle(session) || t("browser.surfaces.side")}
      </span>
      <span className="shrink-0 text-xs font-normal text-muted-foreground">
        {timeAgo(locale, session.updatedAt)}
      </span>
    </>
  );
}

const BAR_BUTTON = `${CHAT_FILE_ICON_BUTTON} disabled:cursor-default disabled:opacity-40`;

function SideChatBar({ tabId, chat }: { tabId: string; chat: string }) {
  const t = useT();
  const aui = useAui();
  const empty = useAuiState(({ thread }) => thread.messages.length === 0);
  const running = useAuiState(({ thread }) => thread.isRunning);
  const sessions = useClosedSideChats(chat);
  const reopen = useReopen(tabId);
  if (empty) return null;
  const startNew = () => {
    switchSideChat(tabId, aui.threadListItem().getState().remoteId, null, () => aui.thread().reset());
  };
  const newLabel = t("browser.surfaces.sideNew");
  const earlierLabel = t("browser.surfaces.sideEarlier");
  return (
    <div
      data-side-chat-bar=""
      className="flex h-[calc(36px*var(--ui-space-scale,1))] shrink-0 items-center justify-end gap-0.5 px-2"
    >
      {sessions.length > 0 ? (
        <DropdownMenu>
          <Tooltip>
            <TooltipPrimitive.Trigger asChild={true}>
              <DropdownMenuTrigger asChild={true}>
                <button type="button" aria-label={earlierLabel} disabled={running} className={BAR_BUTTON}>
                  <HugeiconsIcon icon={Clock01Icon} strokeWidth={1.75} className="size-4" />
                </button>
              </DropdownMenuTrigger>
            </TooltipPrimitive.Trigger>
            <TooltipContent side="bottom" sideOffset={6} className="tooltip-compact">
              {earlierLabel}
            </TooltipContent>
          </Tooltip>
          <DropdownMenuContent align="end" sideOffset={4} className="browser-menu library-actions-menu w-72" data-side-chat-earlier="">
            {sessions.map((session) => (
              <DropdownMenuItem key={session.id} onSelect={() => void reopen(session)}>
                <SessionLabel session={session} />
                <DeleteSideChat session={session} />
              </DropdownMenuItem>
            ))}
          </DropdownMenuContent>
        </DropdownMenu>
      ) : null}
      <Tooltip>
        <TooltipPrimitive.Trigger asChild={true}>
          <button type="button" aria-label={newLabel} disabled={running} onClick={startNew} data-side-chat-new="" className={BAR_BUTTON}>
            <HugeiconsIcon icon={PencilEdit02Icon} strokeWidth={1.75} className="size-4" />
          </button>
        </TooltipPrimitive.Trigger>
        <TooltipContent side="bottom" sideOffset={6} className="tooltip-compact">
          {newLabel}
        </TooltipContent>
      </Tooltip>
    </div>
  );
}

function ReopenSideChats({ tabId, chat }: { tabId: string; chat: string }) {
  const t = useT();
  const sessions = useClosedSideChats(chat);
  const reopen = useReopen(tabId);
  if (sessions.length === 0) return null;
  return (
    <div
      className="pointer-events-auto mt-4 flex max-h-44 w-full max-w-80 flex-col gap-1 overflow-y-auto"
      data-side-chat-reopen=""
    >
      {sessions.map((session) => (
        <div
          key={session.id}
          className="flex min-h-menu-row w-full shrink-0 items-center btn-fill rounded-full pe-3 text-sm text-foreground transition-colors"
        >
          <button
            type="button"
            onClick={() => void reopen(session)}
            aria-label={t("browser.surfaces.sideReopen", { title: sessionTitle(session) || t("browser.surfaces.side") })}
            className="flex min-w-0 flex-1 cursor-pointer items-center gap-2.5 self-stretch rounded-full px-3 py-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
          >
            <HugeiconsIcon icon={Clock01Icon} strokeWidth={1.75} className="size-4 shrink-0 text-muted-foreground" />
            <SessionLabel session={session} />
          </button>
          <DeleteSideChat session={session} />
        </div>
      ))}
    </div>
  );
}

function SideChatEmpty({ tabId, chat }: { tabId: string; chat: string }) {
  const t = useT();
  const empty = useAuiState(({ thread }) => thread.messages.length === 0);
  if (!empty) return null;
  return (
    <div className="pointer-events-none absolute inset-x-0 top-0 bottom-40 z-10 flex flex-col items-center justify-center gap-2 px-6 text-center">
      <HugeiconsIcon
        icon={MessageCirclePlusIcon}
        strokeWidth={1.75}
        className="mb-1 size-7 text-muted-foreground"
      />
      <h2 className="font-heading text-ui-16 font-medium text-foreground">
        {t("browser.surfaces.side")}
      </h2>
      <p className="max-w-80 text-ui-13 text-muted-foreground">
        {t("browser.surfaces.sideDescription")}
      </p>
      <ReopenSideChats tabId={tabId} chat={chat} />
    </div>
  );
}

// The panel cannot nest another runtime: each runs beside it and portals in.
const useSideChatSlots = create<{ slots: Record<string, HTMLElement> }>(() => ({
  slots: {},
}));

export function SideChatPanel() {
  const tabId = useContext(SurfaceTabIdContext);
  const attach = useCallback(
    (element: HTMLDivElement | null) => {
      if (!tabId) return;
      useSideChatSlots.setState((state) => {
        const { [tabId]: _old, ...slots } = state.slots;
        return { slots: element ? { ...slots, [tabId]: element } : slots };
      });
    },
    [tabId],
  );
  return (
    <div
      ref={attach}
      data-side-chat-slot=""
      className="flex size-full min-h-0 flex-col"
    />
  );
}

function SideChatView({ active, tabId, chat, onPickerOpen }: { active: boolean; tabId: string; chat: string; onPickerOpen: () => void }) {
  const aui = useAui();
  const pickerSource = useSideChatModelPickerSource(active, onPickerOpen);
  const { ref: nativeDrop } = useNativeFileDrop({
    onFiles: async (files) => {
      await Promise.all(files.map((file) => aui.composer().addAttachment(file)));
    },
  });
  const attach = useCallback(
    (element: HTMLDivElement | null) => {
      nativeDrop(element);
      const stop = trackThreadScroll(element);
      return () => {
        stop?.();
        nativeDrop(null);
      };
    },
    [nativeDrop],
  );
  return (
    <ChatActiveContext.Provider value={active}>
      <div
        ref={attach}
        data-thread-scroll-host=""
        data-side-chat=""
        className="relative flex size-full min-h-0 min-w-0 flex-col overflow-hidden bg-background [&_.aui-thread-viewport]:px-4"
      >
        <SideChatEmpty tabId={tabId} chat={chat} />
        <SideChatBar tabId={tabId} chat={chat} />
        <SurfaceTabIdContext.Provider value={tabId}>
          <ComposerModelPickerContext.Provider value={pickerSource}>
            <Thread hideWelcome={true} />
          </ComposerModelPickerContext.Provider>
        </SurfaceTabIdContext.Provider>
      </div>
    </ChatActiveContext.Provider>
  );
}

function SideChatInstance({ tabId, chat, projectId, active, onPickerOpen }: { tabId: string; chat: string; projectId?: string | null; active: boolean; onPickerOpen: () => void }) {
  const slot = useSideChatSlots((state) => state.slots[tabId]);
  const chatRef = useRef(chat);
  chatRef.current = chat;
  // A copy holds the main chat's messages already.
  const readMessages = useCallback(
    () =>
      useBrowserStore.getState().chat === chatRef.current && !tabSideChatCopy(tabId)
        ? mainThreadMessages()
        : [],
    [tabId],
  );
  const readContext = useCallback(() => sideChatHistory(readMessages()), [readMessages]);
  const origin = useCallback(() => chatRef.current, []);
  const side = useMemo(
    () => ({ context: readContext, messages: readMessages, chat: origin }),
    [readContext, readMessages, origin],
  );
  return (
    <ChatRuntimeProvider
      modelType="base"
      projectId={projectId}
      detached={true}
      side={side}
      syncActiveThreadId={false}
      listThreads={false}
    >
      <SideChatLink tabId={tabId} chat={chat} />
      <SideChatInboxReader tabId={tabId} />
      <SideChatMemory tabId={tabId} chat={chat} />
      <SideChatOriginContext.Provider value={origin}>
        {slot ? createPortal(<SideChatView active={active} tabId={tabId} chat={chat} onPickerOpen={onPickerOpen} />, slot) : null}
      </SideChatOriginContext.Provider>
    </ChatRuntimeProvider>
  );
}

const sideChatTabs = (state: ReturnType<typeof useBrowserStore.getState>) =>
  state.tabs
    .flatMap((tab) => {
      const entry = currentEntry(tab);
      return entry.kind === "surface" && entry.surface === "side"
        ? [`${tab.id}\u0001${tab.chat}`]
        : [];
    })
    .join("\u0000");

export function SideChatHost({ active, projectId, onPickerOpen }: { active: boolean; projectId?: string | null; onPickerOpen: () => void }) {
  const tabs = useBrowserStore(sideChatTabs);
  const ready = useSideChatHistory((state) => state.ready);
  return (
    <>
      {tabs && ready
        ? tabs.split("\u0000").map((pair) => {
            const [tabId, chat = ""] = pair.split("\u0001");
            return <SideChatInstance key={tabId} tabId={tabId} chat={chat} projectId={projectId} active={active} onPickerOpen={onPickerOpen} />;
          })
        : null}
    </>
  );
}
