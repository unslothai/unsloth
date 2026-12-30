// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import "@/i18n/en/surfaces";
import { useSideSession } from "@/components/assistant-ui/use-side-session";
import { authFetch } from "@/features/auth";
import { translate } from "@/i18n";
import { isExpanded, subscribeExpanded } from "@/lib/expanded-surface";
import { toast } from "@/lib/toast";
import { useAuiState } from "@assistant-ui/react";
import {
  type RefObject,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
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
const FIRST_HEIGHT = 400;
const CHAT_SHARE = 0.8;

let manager: PageManager | null = null;

export function pageOrigin({ sessionId, file, version, pictures }: SavedPage) {
  return {
    sessionId, file, pictures: version ? pictures ?? {} : undefined,
    onMissing: (name: string) => toast.error(translate("liveReplies.page.fileMissing", { name })),
  };
}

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

export function findLivePage(...page: Parameters<PageManager["find"]>): ManagedPage | undefined {
  return manager?.find(...page);
}

function useHeightLimit(place: RefObject<HTMLElement | null>): number {
  const [limit, setLimit] = useState(Number.POSITIVE_INFINITY);
  useLayoutEffect(() => {
    const chat = place.current?.closest(".aui-thread-viewport") ?? document.documentElement;
    const measure = () => {
      if (chat.clientHeight > 0) setLimit(Math.round(chat.clientHeight * CHAT_SHARE));
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(chat);
    return () => observer.disconnect();
  }, [place]);
  return limit;
}

function titleOf(fence: LiveFence, file: LoadedPage | null, names: LiveNames): string {
  if (!file) return liveTitle(fence, names);
  return liveTitle({ kind: "page", lang: "html", source: file.source }, { ...names, page: fileNameOf(file.file) });
}

function usePageFile(saved: readonly SavedPage[] | null, wanted: boolean) {
  const [answer, setAnswer] = useState<{ saved: typeof saved; found: LoadedPage | PageFault } | null>(null);
  const found = answer?.saved === saved ? answer.found : null;
  const againRef = useRef(false);
  useEffect(() => {
    if (!saved || !wanted || found) return;
    let current = true;
    void loadSavedPage(saved, authFetch).then((page) => {
      if (!current) return;
      if (typeof page === "string") againRef.current = false;
      setAnswer({ saved, found: page });
    });
    return () => {
      current = false;
    };
  }, [saved, wanted, found]);
  const [loaded, fault] = typeof found === "string" ? [null, found] : [found, null];
  const sessionId = useSideSession(loaded?.sessionId);
  const file = useMemo(
    () => loaded && sessionId && sessionId !== loaded.sessionId ? { ...loaded, sessionId } : loaded,
    [loaded, sessionId],
  );
  const loadAgain = () => {
    againRef.current = true;
    setAnswer(null);
  };
  return { file, fault, againRef, loadAgain };
}

export function useLivePage(fence: LiveFence, place: RefObject<HTMLElement | null>, expanded: boolean) {
  const { messageId = "", mark = null, running = true } = useLiveReply() ?? {};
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
  const inChat = expanded || (visible && chatActive);

  const { source: written, lang: writtenLang, kind } = fence;
  const saved = useSavedPages(written);
  const { file, fault, againRef, loadAgain } = usePageFile(saved, seen && !running);
  const source = saved ? (file?.source ?? null) : written;
  const lang = saved ? "html" : writtenLang;
  const savedKey = saved && savedPageKey(file ?? saved[0]);
  const hash = useMemo(() => savedKey ?? (source === null ? null : pageHash(source)), [savedKey, source]);
  const slot = useMemo(() => saved ? savedPageKey(saved[0]) ?? pageHash(written) : hash, [saved, written, hash]);
  const { drawing, page: untitled } = liveNames();
  const title = useMemo(
    () => titleOf({ source: written, lang: writtenLang, kind }, file, { drawing, page: untitled }),
    [written, writtenLang, kind, file, drawing, untitled],
  );

  const [page, setPage] = useState<ManagedPage | null>(null);
  const first = useMemo(
    () => newView(hash === null ? null : (livePages.row({ chatId, messageId, pageKey: hash })?.height ?? null)),
    [chatId, messageId, hash],
  );
  useLayoutEffect(() => {
    if (running || !place.current || source === null || hash === null) return;
    // File-backed pages load in visibility order, not message order.
    const siblings = place.current.closest("[data-message-id]")?.querySelectorAll(`[data-live-page="${slot}"]`);
    const occurrence = siblings ? Array.from(siblings).indexOf(place.current) + 1 : 1;
    const added = pageManager().add({
      chatId,
      messageId,
      hash,
      block: { source, lang, title: titleOf({ source: written, lang: writtenLang, kind }, file, liveNames()) },
      startsItself: mark === "pages",
      clicked: againRef.current,
      python: file ? pageOrigin(file) : undefined,
      occurrence,
    });
    againRef.current = false;
    setPage(added);
    return () => {
      added.remove();
      setPage(null);
    };
  }, [running, chatId, messageId, hash, slot, source, lang, written, writtenLang, kind, file, againRef, mark, place]);
  useEffect(() => page?.setOnScreen(inChat), [page, inChat]);

  const view = useSyncExternalStore(
    page?.subscribe ?? (() => () => undefined),
    page?.view ?? (() => first),
    () => first,
  );
  const height = Math.max(MIN_HEIGHT, Math.min(view.height ?? FIRST_HEIGHT, useHeightLimit(place)));
  const starts = mark === "pages" && !livePages.isLocal(chatId);
  const hasPlace = view.height !== null || (saved !== null && savedPageKey(saved[0]) === null && starts);
  return {
    page,
    slot,
    view,
    onScreen: inChat && !covered,
    height,
    placeHeight: hasPlace && !running && !fault && view.state === "loading" ? height : undefined,
    title,
    source: source ?? written,
    lang,
    file,
    fault,
    loadAgain,
  };
}
