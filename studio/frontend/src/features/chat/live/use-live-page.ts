// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import { authFetch } from "@/features/auth";
import { translate } from "@/i18n";
import { isExpanded, subscribeExpanded } from "@/lib/expanded-surface";
import { useAuiState } from "@assistant-ui/react";
import {
  type RefObject,
  useEffect,
  useLayoutEffect,
  useMemo,
  useState,
  useSyncExternalStore,
} from "react";
import type { LiveFence } from "../artifacts/html-fences";
import { useChatActive } from "../runtime-provider";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { chatFont } from "./chat-font";
import { liveColors } from "./live-colors";
import { liveNames } from "./live-names";
import { livePages, pageHash } from "./live-pages";
import { useLiveReply, useSavedPages } from "./live-reply";
import { type LiveNames, fileNameOf, liveTitle } from "./live-text";
import { type ManagedPage, type PageManager, createPageManager, newView } from "./page-manager";
import { type LoadedPage, type PageFault, type SavedPage, loadSavedPage, savedPageKey, withPictures } from "./python-page";

const MIN_HEIGHT = 40;
/** Until a page says how high it is. As high as a preview. */
const FIRST_HEIGHT = 400;
/** How much of the chat's height a page may take. */
const CHAT_SHARE = 0.8;

let manager: PageManager | null = null;

/** One for all chat panes of this window. */
function pageManager(): PageManager {
  if (manager) return manager;
  const created = createPageManager({
    store: livePages,
    build: async (block, { python, ...options }) => {
      const [{ livePage }, font, source] = await Promise.all([
        import("./prepare-page"),
        chatFont(),
        python ? withPictures(block.source, python, authFetch, options.signal) : block.source,
      ]);
      const { scheme, page, white } = liveColors();
      return livePage({ ...block, source }, { ...options, scheme, page, white, font, close: translate("common.close") });
    },
    network: {
      allowed: () => useChatRuntimeStore.getState().allowArtifactNetworkAccess,
      subscribe: (listener) =>
        useChatRuntimeStore.subscribe((now, before) => {
          if (now.allowArtifactNetworkAccess !== before.allowArtifactNetworkAccess) listener();
        }),
    },
    window: {
      shown: () => document.visibilityState === "visible",
      subscribe: (listener) => document.addEventListener("visibilitychange", listener),
    },
    nextPaint: (run) => window.requestAnimationFrame(run),
    now: () => performance.now(),
    setTimeout: (run, ms) => window.setTimeout(run, ms),
    clearTimeout: (timer) => window.clearTimeout(timer),
  });
  window.addEventListener("pagehide", created.close);
  manager = created;
  return created;
}

/** A page that is on Studio's page now. */
export function findLivePage(...page: Parameters<PageManager["find"]>): ManagedPage | undefined {
  return manager?.find(...page);
}

/** The height a page may have in this chat. */
function useHeightLimit(place: RefObject<HTMLElement | null>): number {
  const [limit, setLimit] = useState(Number.POSITIVE_INFINITY);
  useLayoutEffect(() => {
    const chat = place.current?.closest(".aui-thread-viewport") ?? document.documentElement;
    const measure = () => {
      // A hidden chat has no height, and its pages keep theirs.
      if (chat.clientHeight > 0) setLimit(Math.round(chat.clientHeight * CHAT_SHARE));
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(chat);
    return () => observer.disconnect();
  }, [place]);
  return limit;
}

/** A page without a title goes by the name of its file. */
function titleOf(fence: LiveFence, file: LoadedPage | null, names: LiveNames): string {
  if (!file) return liveTitle(fence, names);
  return liveTitle({ kind: "page", lang: "html", source: file.source }, { ...names, page: fileNameOf(file.file) });
}

/** The file that a block names, loaded once somebody can see its place. */
function usePageFile(saved: readonly SavedPage[] | null, wanted: boolean) {
  const [answer, setAnswer] = useState<{ saved: typeof saved; found: LoadedPage | PageFault } | null>(null);
  const found = answer?.saved === saved ? answer.found : null;
  useEffect(() => {
    if (!saved || !wanted || found) return;
    let current = true;
    void loadSavedPage(saved, authFetch).then((page) => {
      if (current) setAnswer({ saved, found: page });
    });
    return () => {
      current = false;
    };
  }, [saved, wanted, found]);
  const [file, fault] = typeof found === "string" ? [null, found] : [found, null];
  return { file, fault, loadAgain: () => setAnswer(null) };
}

/** Connects a page of a finished reply to the manager. Without `page`, nobody has decided about it yet. */
export function useLivePage(fence: LiveFence, place: RefObject<HTMLElement | null>, expanded: boolean) {
  const { messageId = "", mark = null, running = true } = useLiveReply() ?? {};
  // A chat without a saved id has no rows either, and its pages wait for a click.
  const chatId = useAuiState(({ threadListItem }) => threadListItem.remoteId ?? threadListItem.id);

  const chatActive = useChatActive();
  const covered = useSyncExternalStore(subscribeExpanded, isExpanded, () => false) && !expanded;
  const [visible, setVisible] = useState(false);
  const [seen, setSeen] = useState(false);
  useEffect(() => {
    if (!place.current) return;
    const observer = new IntersectionObserver((entries) => {
      const shown = entries.at(-1)?.isIntersecting === true;
      setVisible(shown);
      if (shown) setSeen(true);
    });
    observer.observe(place.current);
    return () => observer.disconnect();
  }, [place]);
  // A raised page has left the scrolling chat, but nothing covers it.
  const inChat = expanded || (visible && chatActive);

  const { source: written, lang: writtenLang, kind } = fence;
  const saved = useSavedPages(written);
  const { file, fault, loadAgain } = usePageFile(saved, seen && !running);
  // Null until the file is there.
  const source = saved ? (file?.source ?? null) : written;
  const lang = saved ? "html" : writtenLang;
  const savedKey = saved && savedPageKey(file ?? saved[0]);
  const hash = useMemo(() => savedKey ?? (source === null ? null : pageHash(source)), [savedKey, source]);
  const { drawing, page: untitled } = liveNames();
  const title = useMemo(
    () => titleOf({ source: written, lang: writtenLang, kind }, file, { drawing, page: untitled }),
    [written, writtenLang, kind, file, drawing, untitled],
  );

  const [page, setPage] = useState<ManagedPage | null>(null);
  // The saved height counts from the first picture on, or the chat would jump.
  const first = useMemo(
    () => newView(hash === null ? null : (livePages.row({ chatId, messageId, pageKey: hash })?.height ?? null)),
    [chatId, messageId, hash],
  );
  useLayoutEffect(() => {
    if (running || !place.current || source === null || hash === null) return;
    const added = pageManager().add({
      chatId,
      messageId,
      hash,
      block: { source, lang, title: titleOf({ source: written, lang: writtenLang, kind }, file, liveNames()) },
      marked: mark === "pages",
      python: file ? { sessionId: file.sessionId, file: file.file } : undefined,
      place: place.current,
    });
    setPage(added);
    return () => {
      added.remove();
      setPage(null);
    };
  }, [running, chatId, messageId, hash, source, lang, written, writtenLang, kind, file, mark, place]);
  useEffect(() => page?.setOnScreen(inChat), [page, inChat]);

  const view = useSyncExternalStore(
    page?.subscribe ?? (() => () => undefined),
    page?.view ?? (() => first),
    () => first,
  );
  const height = Math.max(MIN_HEIGHT, Math.min(view.height ?? FIRST_HEIGHT, useHeightLimit(place)));
  // The height of a file without a hash isn't known until it is loaded. It takes no more space than its
  // card if it will wait for a click.
  const starts = mark === "pages" && !livePages.isLocal(chatId);
  const hasPlace = view.height !== null || (saved !== null && savedPageKey(saved[0]) === null && starts);
  return {
    page,
    view,
    onScreen: inChat && !covered,
    height,
    /** The height of its place before it runs, if that is known. */
    placeHeight: hasPlace && !running && !fault && view.state === "loading" ? height : undefined,
    title,
    /** What Code and Copy give: the page, or only its name as long as its file isn't there. */
    source: source ?? written,
    lang,
    file,
    fault,
    loadAgain,
  };
}
