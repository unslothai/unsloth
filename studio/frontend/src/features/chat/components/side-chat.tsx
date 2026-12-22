// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Thread } from "@/components/assistant-ui/thread";
import { SurfaceTabIdContext, useBrowserStore } from "@/features/browser";
import { useNativeFileDrop } from "@/features/native-intents/use-native-file-drop";
import { chatKeyOfThread, currentEntry, onChatAdopted } from "@/features/browser/store";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Tooltip, TooltipContent } from "@/components/ui/tooltip";
import { useLocale, useT } from "@/i18n";
import { timeAgo } from "../lib/time-ago";
import { useAui, useAuiState } from "@assistant-ui/react";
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
import { sideChatHistory } from "../lib/side-chat";
import { ChatActiveContext, ChatRuntimeProvider, useChatActive } from "../runtime-provider";
import { useSelectionQuotes } from "../quotes/selection-quotes-store";
import {
  SideChatOriginContext,
  setMainChat,
  takeSideChatQuotes,
  useSideChatInbox,
} from "../side-chat-return";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { trackThreadScroll } from "../thread-scroll-flag";
import { onChatThreadsDeleted } from "../utils/chat-thread-tombstones";
import { CHAT_FILE_ICON_BUTTON } from "./chat-file-icon";
import {
  type SideChatSession,
  adoptSideChats,
  bindSideChatTab,
  closedSideChats,
  forgetSideChats,
  newSideChatId,
  saveSideChat,
  sideChatTitle,
  useSideChatHistory,
} from "../stores/side-chat-history";

type MessageLike = { role: string; content: readonly unknown[] };

let mainThreadMessages: () => readonly MessageLike[] = () => [];

export function MainThreadBridge() {
  const aui = useAui();
  // Compare keeps this runtime mounted behind it: a side chat there must not read the hidden chat.
  const shown = useChatActive();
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
  return null;
}

const useSideChatRunningStore = create<{
  running: Record<string, { chat: string; running: boolean }>;
}>(() => ({ running: {} }));

export function useSideChatRunning(chat: string): boolean {
  return useSideChatRunningStore((state) =>
    Object.values(state.running).some((entry) => entry.chat === chat && entry.running),
  );
}

function SideChatLink({ tabId, chat }: { tabId: string; chat: string }) {
  const running = useAuiState(({ thread }) => thread.isRunning);
  useEffect(() => {
    useSideChatRunningStore.setState((state) => ({
      running: { ...state.running, [tabId]: { chat, running } },
    }));
  }, [tabId, chat, running]);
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

function SideChatInboxReader({ chat }: { chat: string }) {
  const aui = useAui();
  const waiting = useSideChatInbox((state) => (state.byChat[chat]?.length ?? 0) > 0);
  useEffect(() => {
    if (!waiting) return;
    const key = aui.threadListItem().getState().id;
    for (const text of takeSideChatQuotes(chat)) useSelectionQuotes.getState().add(key, text, null);
  }, [aui, chat, waiting]);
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

function SideChatMemory({ tabId, chat }: { tabId: string; chat: string }) {
  const aui = useAui();
  const chatRef = useRef(chat);
  chatRef.current = chat;
  useEffect(() => {
    followMainChats();
    // Asked from a temporary chat: kept for this page only, never written to storage.
    const shown = () => useBrowserStore.getState().chat === chatRef.current;
    let temporary = useChatRuntimeStore.getState().incognito && shown();
    const { open, sessions } = useSideChatHistory.getState();
    const saved = sessions.find((session) => session.id === open[tabId] && session.chat === chatRef.current);
    if (saved) aui.thread().import(saved.repo as Parameters<ReturnType<typeof aui.thread>["import"]>[0]);
    else bindSideChatTab(tabId, null);
    // The tab reads as its first question, so several side chats can be told apart. Titles are kept
    // for a reload, so a temporary chat's words stay out of them.
    let named: string | null = null;
    const name = () => {
      const title = temporary ? "" : threadTitle(aui.thread().getState().messages);
      if (title === named) return;
      named = title;
      useBrowserStore.getState().updateTab(tabId, { title });
    };
    name();
    let last = "";
    const save = () => {
      const thread = aui.thread().getState();
      if (thread.isRunning || thread.messages.length === 0) return;
      const repo = aui.thread().export();
      const key = JSON.stringify(repo);
      if (key === last) return;
      last = key;
      // Read each time: Reopen rebinds the tab to the session it brought back.
      let sessionId = useSideChatHistory.getState().open[tabId];
      if (!sessionId) {
        sessionId = newSideChatId();
        bindSideChatTab(tabId, sessionId);
      }
      saveSideChat({
        id: sessionId,
        chat: chatRef.current,
        title: threadTitle(thread.messages),
        updatedAt: Date.now(),
        repo,
        ...(temporary ? { temporary: true } : {}),
      });
    };
    const stop = aui.subscribe(() => {
      name();
      save();
    });
    // Turning an empty chat temporary also takes back what was saved before. It never goes the other
    // way: what was asked while temporary stays unsaved. A chat with messages is not the one switched.
    const stopTemporary = useChatRuntimeStore.subscribe((state) => {
      if (temporary || !state.incognito || !shown() || mainThreadMessages().length > 0) return;
      temporary = true;
      last = "";
      name();
      save();
    });
    return () => {
      stop();
      stopTemporary();
      try {
        save();
      } catch {
        // The runtime may already be gone; the last change was saved when it happened.
      }
      bindSideChatTab(tabId, null);
    };
  }, [aui, tabId]);
  return null;
}

function threadTitle(messages: readonly unknown[]): string {
  return sideChatTitle(messages as Parameters<typeof sideChatTitle>[0]);
}

function useReopen(tabId: string): (session: SideChatSession) => void {
  const aui = useAui();
  return (session) => {
    aui.thread().import(session.repo as Parameters<ReturnType<typeof aui.thread>["import"]>[0]);
    bindSideChatTab(tabId, session.id);
  };
}

function useClosedSideChats(chat: string): SideChatSession[] {
  return useSideChatHistory(useShallow((state) => closedSideChats(state, chat)));
}

function SessionLabel({ session }: { session: SideChatSession }) {
  const t = useT();
  const locale = useLocale();
  return (
    <>
      <span dir="auto" className="min-w-0 flex-1 truncate text-start">
        {session.title || t("browser.surfaces.side")}
      </span>
      <span className="shrink-0 text-xs font-normal text-muted-foreground">
        {timeAgo(locale, session.updatedAt)}
      </span>
    </>
  );
}

const BAR_BUTTON = `${CHAT_FILE_ICON_BUTTON} disabled:cursor-default disabled:opacity-40`;

/** Over a started side chat: begin another, or go back to an earlier one. */
function SideChatBar({ tabId, chat }: { tabId: string; chat: string }) {
  const t = useT();
  const aui = useAui();
  const empty = useAuiState(({ thread }) => thread.messages.length === 0);
  const running = useAuiState(({ thread }) => thread.isRunning);
  const sessions = useClosedSideChats(chat);
  const reopen = useReopen(tabId);
  if (empty) return null;
  const startNew = () => {
    // The finished chat is already saved; unbound, it joins the earlier ones.
    bindSideChatTab(tabId, null);
    aui.thread().reset();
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
              <DropdownMenuItem key={session.id} onSelect={() => reopen(session)}>
                <SessionLabel session={session} />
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
        <button
          key={session.id}
          type="button"
          onClick={() => reopen(session)}
          aria-label={t("browser.surfaces.sideReopen", { title: session.title || t("browser.surfaces.side") })}
          className="flex min-h-menu-row w-full shrink-0 cursor-pointer items-center gap-2.5 btn-fill rounded-full px-3 py-2 text-sm text-foreground transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
        >
          <HugeiconsIcon icon={Clock01Icon} strokeWidth={1.75} className="size-4 shrink-0 text-muted-foreground" />
          <SessionLabel session={session} />
        </button>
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

// The panel cannot nest another runtime, so each side chat runs beside it (SideChatHost) and draws into its tab's slot.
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

function SideChatView({ active, tabId, chat }: { active: boolean; tabId: string; chat: string }) {
  const aui = useAui();
  // Desktop drops are window-wide: without its own target, a file dropped here joins the main chat's draft.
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
        <Thread hideWelcome={true} />
      </div>
    </ChatActiveContext.Provider>
  );
}

function SideChatInstance({ tabId, chat, active }: { tabId: string; chat: string; active: boolean }) {
  const slot = useSideChatSlots((state) => state.slots[tabId]);
  // A new chat's key changes when it is first saved; the runtime must not rebuild for that.
  const chatRef = useRef(chat);
  chatRef.current = chat;
  // Bound to its own chat: only that chat's messages are context, never whichever chat is shown.
  const readContext = useCallback(
    () =>
      useBrowserStore.getState().chat === chatRef.current
        ? sideChatHistory(mainThreadMessages())
        : [],
    [],
  );
  const origin = useCallback(() => chatRef.current, []);
  const side = useMemo(
    () => ({ context: readContext, chat: origin }),
    [readContext, origin],
  );
  return (
    <ChatRuntimeProvider
      modelType="base"
      detached={true}
      side={side}
      syncActiveThreadId={false}
      listThreads={false}
    >
      <SideChatLink tabId={tabId} chat={chat} />
      <SideChatInboxReader chat={chat} />
      <SideChatMemory tabId={tabId} chat={chat} />
      <SideChatOriginContext.Provider value={origin}>
        {slot ? createPortal(<SideChatView active={active} tabId={tabId} chat={chat} />, slot) : null}
      </SideChatOriginContext.Provider>
    </ChatRuntimeProvider>
  );
}

// Keyed by tab, which keeps its id when its chat is adopted, so the unsaved side chat survives the first send.
const sideChatTabs = (state: ReturnType<typeof useBrowserStore.getState>) =>
  state.tabs
    .flatMap((tab) => {
      const entry = currentEntry(tab);
      return entry.kind === "surface" && entry.surface === "side"
        ? [`${tab.id}\u0001${tab.chat}`]
        : [];
    })
    .join("\u0000");

export function SideChatHost({ active }: { active: boolean }) {
  const tabs = useBrowserStore(sideChatTabs);
  return (
    <>
      {tabs
        ? tabs.split("\u0000").map((pair) => {
            const [tabId, chat = ""] = pair.split("\u0001");
            return <SideChatInstance key={tabId} tabId={tabId} chat={chat} active={active} />;
          })
        : null}
    </>
  );
}
