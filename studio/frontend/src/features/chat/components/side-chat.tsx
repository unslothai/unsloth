// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Thread } from "@/components/assistant-ui/thread";
import { SurfaceTabIdContext, useBrowserStore } from "@/features/browser";
import { useNativeFileDrop } from "@/features/native-intents/use-native-file-drop";
import { chatKeyOfThread, currentEntry, onChatAdopted } from "@/features/browser/store";
import { useT } from "@/i18n";
import { useAui, useAuiState } from "@assistant-ui/react";
import { MessageCirclePlusIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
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
import { trackThreadScroll } from "../thread-scroll-flag";
import { onChatThreadsDeleted } from "../utils/chat-thread-tombstones";
import {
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

// By tab, since a duplicated Side chat tab is a second side chat of the same chat; read per chat
// (browser store `chat`) for the Activity tab and the panel toggle's dot.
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

/** Quotes a selection sent here with Ask in side chat into this side chat's composer. */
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

// Hooked once: a new chat's side chats follow it to its saved id, a deleted chat's go with it.
let followingChats = false;
function followMainChats(): void {
  if (followingChats) return;
  followingChats = true;
  onChatAdopted(adoptSideChats);
  onChatThreadsDeleted((threadIds) => {
    for (const threadId of threadIds) forgetSideChats(chatKeyOfThread(threadId));
  });
}

/**
 * Keeps this tab's side chat under its main chat: restored on reload, saved as it changes, and
 * left in that chat's history when the tab closes. Only that chat can reopen it.
 */
function SideChatMemory({ tabId, chat }: { tabId: string; chat: string }) {
  const aui = useAui();
  const chatRef = useRef(chat);
  chatRef.current = chat;
  useEffect(() => {
    followMainChats();
    const { open, sessions } = useSideChatHistory.getState();
    const saved = sessions.find((session) => session.id === open[tabId] && session.chat === chatRef.current);
    if (saved) aui.thread().import(saved.repo as Parameters<ReturnType<typeof aui.thread>["import"]>[0]);
    else bindSideChatTab(tabId, null);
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
        title: sideChatTitle(thread.messages as readonly { role?: unknown; content?: unknown }[]),
        updatedAt: Date.now(),
        repo,
      });
    };
    const stop = aui.subscribe(save);
    return () => {
      stop();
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

const MAX_REOPEN = 3;

/** Reopens one of this chat's earlier side chats in this tab. */
function ReopenSideChats({ tabId, chat }: { tabId: string; chat: string }) {
  const t = useT();
  const aui = useAui();
  const sessions = useSideChatHistory(useShallow((state) => closedSideChats(state, chat).slice(0, MAX_REOPEN)));
  if (sessions.length === 0) return null;
  return (
    <div className="pointer-events-auto mt-3 flex max-w-full flex-col items-center gap-1.5" data-side-chat-reopen="">
      {sessions.map((session) => (
        <button
          key={session.id}
          type="button"
          onClick={() => {
            aui.thread().import(session.repo as Parameters<ReturnType<typeof aui.thread>["import"]>[0]);
            bindSideChatTab(tabId, session.id);
          }}
          className="max-w-full cursor-pointer truncate rounded-full bg-muted px-3.5 py-1.5 text-ui-13 font-medium text-foreground transition-colors hover:bg-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          {t("browser.surfaces.sideReopen", { title: session.title || t("browser.surfaces.side") })}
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

// The panel tab only lends a slot: the panel sits inside the main chat's runtime, which cannot nest
// another, so each side chat runs beside it (SideChatHost) and draws into its tab's slot. By tab,
// not chat: a duplicated Side chat tab is a second side chat with a slot of its own.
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
    // Active with the Chat page; window chords still go to the main chat (useChatShortcutsActive).
    <ChatActiveContext.Provider value={active}>
      <div
        ref={attach}
        data-thread-scroll-host=""
        data-side-chat=""
        className="relative flex size-full min-h-0 min-w-0 flex-col overflow-hidden bg-background [&_.aui-thread-viewport]:px-4"
      >
        <SideChatEmpty tabId={tabId} chat={chat} />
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

// Keyed by the tab, which keeps its id when its chat is adopted under a saved id, so the side
// chat, which is never saved, survives the main chat's first send.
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
