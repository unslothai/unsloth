// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ActionBarMorePrimitive,
  useAui,
  useAuiState,
} from "@assistant-ui/react";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type FC,
  type FocusEvent,
  type KeyboardEvent,
  type MouseEvent,
  type PointerEvent,
  type RefObject,
  type UIEvent,
  memo,
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
} from "react";
import { createPortal } from "react-dom";

import {
  completeProgressiveMounts,
  hasPendingProgressiveMounts,
  revealProgressiveRow,
  subscribeMountedRows,
} from "@/components/assistant-ui/progressive-messages";
import {
  opensTurn,
  threadTurns,
  turnOpenerIdAt,
} from "@/components/assistant-ui/thread-turns";
import {
  railFade,
  railMaxHeight,
} from "@/components/assistant-ui/turn-rail-fit";
import {
  type FindMessageTarget,
  type JumpToMessage,
  jumpListeners,
  messageJumpInset,
} from "@/components/assistant-ui/message-jump";
import { restoreWindowedMessage } from "@/components/assistant-ui/message-window-controller";
import { THREAD_GUTTER_SHIFT_PROPERTY } from "@/components/assistant-ui/thread-gutter";
import { useDetachThreadFromBottom } from "@/components/assistant-ui/use-intent-aware-autoscroll";
import {
  useBookmarkedTurnsStore,
  useChatPreferencesStore,
  useChatRuntimeStore,
} from "@/features/chat";
import { liveNames } from "@/features/chat/live/live-names";
import { withLiveTitles } from "@/features/chat/live/live-text";
import { mayHoldLive } from "@/features/chat/live/live-word";
import { FIND_SKIP_ATTRIBUTE } from "@/features/find-in-page";
import { prefersReducedMotion } from "@/features/settings";
import { useT } from "@/i18n";
import { BookmarkIcon } from "@/lib/hugeicons-derived";
import { scheduleIdleTask } from "@/lib/schedule-idle-task";
import { cn } from "@/lib/utils";

const MIN_NAVIGATOR_TURNS = 3;
const RAIL_LEAD = 1.15;
const RAIL_ROW_PX = 8;
const PROMPT_PREVIEW_CHARS = 240;
const REPLY_PREVIEW_CHARS = 480;
const PREVIEW_HIDE_DELAY_MS = 150;
const PYRAMID_REACH = 2;
const JUMP_ALIGN_FRAMES = 4;

function useIsTurnBookmarked(
  threadId: string | undefined,
  openerId: string | undefined,
): boolean {
  return useBookmarkedTurnsStore((state) =>
    threadId && openerId
      ? (state.bookmarkedByThread[threadId]?.includes(openerId) ?? false)
      : false,
  );
}

function useTurnBookmark(
  ownTurn: boolean,
): { bookmarked: boolean; toggle: () => void } | null {
  const incognito = useChatRuntimeStore((state) => state.incognito);
  const key = useAuiState(
    ({ thread, message, threadListItem }) =>
      `${threadListItem.remoteId ?? ""}\n${ownTurn ? message.id : (turnOpenerIdAt(thread.messages, message.index) ?? "")}`,
  );
  const [threadId, openerId] = key.split("\n");
  const bookmarked = useIsTurnBookmarked(threadId, openerId);
  const toggleBookmarkedTurn = useBookmarkedTurnsStore(
    (state) => state.toggleBookmarkedTurn,
  );
  if (incognito || !threadId || !openerId) {
    return null;
  }
  return { bookmarked, toggle: () => toggleBookmarkedTurn(threadId, openerId) };
}

type BookmarkTurnMenuItemProps = { className?: string; ownTurn?: boolean };

// gated so a disabled rail mounts no thread subscriptions per message
export const BookmarkTurnMenuItem: FC<BookmarkTurnMenuItemProps> = (props) => {
  const enabled = useChatPreferencesStore((state) => state.showTurnNavigation);
  return enabled ? <BookmarkTurnMenuItemInner {...props} /> : null;
};

const BookmarkTurnMenuItemInner: FC<BookmarkTurnMenuItemProps> = ({
  className,
  ownTurn = false,
}) => {
  const t = useT();
  // Without the rail a bookmark has nowhere to show.
  const railShown = useAuiState(
    ({ thread }) =>
      threadTurns(thread.messages).openerIds.length >= MIN_NAVIGATOR_TURNS,
  );
  const turnBookmark = useTurnBookmark(ownTurn);
  if (!railShown || !turnBookmark) {
    return null;
  }
  return (
    <ActionBarMorePrimitive.Item
      onSelect={turnBookmark.toggle}
      className={className}
    >
      <HugeiconsIcon
        icon={BookmarkIcon}
        strokeWidth={1.75}
        className={cn("size-icon", turnBookmark.bookmarked && "fill-current")}
      />
      {t(turnBookmark.bookmarked ? "turns.removeBookmark" : "turns.bookmark")}
    </ActionBarMorePrimitive.Item>
  );
};

async function jumpToMessageIn(
  viewport: HTMLElement,
  messageId: string,
  detachFromBottom: () => void,
  findTarget?: FindMessageTarget,
): Promise<void> {
  const selector = `[data-message-id="${CSS.escape(messageId)}"]`;
  let target = viewport.querySelector<HTMLElement>(selector);
  // Only rows near the reader are mounted; reveal this one, not all.
  if (!target && revealProgressiveRow(viewport, messageId)) {
    target = viewport.querySelector<HTMLElement>(selector);
  }
  if (!target) {
    await completeProgressiveMounts((candidate) => candidate === viewport);
    target = viewport.querySelector<HTMLElement>(selector);
  }
  if (!target) {
    return;
  }
  detachFromBottom();
  if (findTarget) {
    restoreWindowedMessage(viewport, target);
  }
  const inset = messageJumpInset(viewport, Boolean(findTarget));
  alignTurnTop(viewport, target, JUMP_ALIGN_FRAMES, inset, findTarget);
  if (!findTarget) shineTurn(target);
}

export const TurnNavigator: FC<{
  viewportRef: RefObject<HTMLElement | null>;
}> = memo(({ viewportRef }) => {
  const enabled = useChatPreferencesStore((state) => state.showTurnNavigation);
  const detachFromBottom = useDetachThreadFromBottom();
  useEffect(() => {
    const listener: JumpToMessage = (messageId, findTarget) => {
      const viewport = viewportRef.current;
      // Backgrounded threads stay mounted, hidden or inert.
      if (viewport?.offsetParent && !viewport.closest("[inert]")) {
        void jumpToMessageIn(viewport, messageId, detachFromBottom, findTarget);
      }
    };
    jumpListeners.add(listener);
    return () => {
      jumpListeners.delete(listener);
    };
  }, [viewportRef, detachFromBottom]);
  return enabled ? <TurnRailGate viewportRef={viewportRef} /> : null;
});
TurnNavigator.displayName = "TurnNavigator";

// after the progressive mounts, so the rail never competes with them
const TurnRailGate: FC<{
  viewportRef: RefObject<HTMLElement | null>;
}> = ({ viewportRef }) => {
  const threadKey = useAuiState(({ threadListItem }) => threadListItem.id);
  const [settledKey, setSettledKey] = useState<string | null>(null);
  useEffect(() => {
    let cancel = () => {};
    const waitForSettle = () => {
      cancel = scheduleIdleTask(() => {
        if (hasPendingProgressiveMounts()) {
          waitForSettle();
          return;
        }
        setSettledKey(threadKey);
      });
    };
    waitForSettle();
    return () => cancel();
  }, [threadKey]);
  return settledKey === threadKey ? (
    <TurnRail viewportRef={viewportRef} />
  ) : null;
};

function alignTurnTop(
  viewport: HTMLElement,
  target: HTMLElement,
  frames: number,
  inset: number,
  findTarget?: FindMessageTarget,
): void {
  if (!target.isConnected) return;
  const destination = findTarget?.(target) ?? target;
  const offset =
    destination.getBoundingClientRect().top -
    viewport.getBoundingClientRect().top -
    inset;
  if (Math.abs(offset) >= 1) {
    viewport.scrollBy({ top: offset, behavior: "instant" });
  } else if (!findTarget) {
    return;
  }
  if (frames > 1) {
    // Deferred blocks can replace their placeholder as the viewport reaches them.
    requestAnimationFrame(() => alignTurnTop(viewport, target, frames - 1, inset, findTarget));
  }
}

const SHINE_GRADIENT = {
  light:
    "linear-gradient(110deg, transparent 36%, rgb(0 0 0 / 0.07) 44%, rgb(255 255 255 / 0.95) 50%, rgb(0 0 0 / 0.07) 56%, transparent 64%)",
  dark: "linear-gradient(110deg, transparent 36%, rgb(255 255 255 / 0.03) 44%, rgb(255 255 255 / 0.24) 50%, rgb(255 255 255 / 0.03) 56%, transparent 64%)",
};

function shineTurn(target: HTMLElement): void {
  const bubble = target.querySelector<HTMLElement>(".aui-user-message-content");
  if (!bubble || prefersReducedMotion()) {
    return;
  }
  const shine = {
    backgroundImage: document.documentElement.classList.contains("dark")
      ? SHINE_GRADIENT.dark
      : SHINE_GRADIENT.light,
    backgroundSize: "250% 100%",
    backgroundRepeat: "no-repeat",
  };
  bubble.animate(
    [
      { ...shine, backgroundPosition: "100% 0" },
      { ...shine, backgroundPosition: "0% 0" },
    ],
    { duration: 900, easing: "cubic-bezier(0.4, 0, 0.2, 1)" },
  );
}

type PreviewPart = { type: string; text?: string };

const TITLED_TEXT_RENEW_MS = 500;
const TITLED_TEXTS_MAX = 50;
const titledTexts = new Map<string, { text: string; titled: string; at: number }>();

function titledText(part: string, text: string, running: boolean): string {
  if (!mayHoldLive(text)) return text;
  const names = liveNames();
  const key = [part, names.drawing, names.page].join("\n");
  const known = titledTexts.get(key);
  const now = performance.now();
  if (known && (known.text === text || (running && now - known.at < TITLED_TEXT_RENEW_MS))) {
    return known.titled;
  }
  const titled = withLiveTitles(text, names);
  titledTexts.delete(key);
  titledTexts.set(key, { text, titled, at: now });
  if (titledTexts.size > TITLED_TEXTS_MAX) {
    titledTexts.delete(titledTexts.keys().next().value as string);
  }
  return titled;
}

function previewText(
  content: readonly PreviewPart[],
  maxChars: number,
  textOf: (part: PreviewPart, index: number) => string = (part) => part.text ?? "",
) {
  const text = content
    .map((part, index) => (part.type === "text" ? textOf(part, index) : ""))
    .join("\n")
    .slice(0, maxChars * 4)
    .replace(/```[^\n]*/g, " ")
    .replace(/!?\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/^\s*(?:#{1,6}|>|[-*+]|\d+[.)])\s+/gm, "")
    .replace(/\*\*|__|`/g, "")
    .replace(/\s+/g, " ")
    .trim();
  return text.length > maxChars ? `${text.slice(0, maxChars)}…` : text;
}

type PreviewMessage = {
  id: string;
  role: string;
  metadata?: unknown;
  content: readonly PreviewPart[];
  status?: { type: string };
};

function turnReplyText(
  messages: readonly PreviewMessage[],
  start: number,
): string {
  for (let index = start + 1; index < messages.length; index++) {
    const message = messages[index];
    if (opensTurn(message)) {
      break;
    }
    if (message.role === "assistant") {
      const running = message.status?.type === "running";
      const text = previewText(message.content, REPLY_PREVIEW_CHARS, (part, at) =>
        titledText(`${message.id}:${at}`, part.text ?? "", running),
      );
      if (text) {
        return text;
      }
    }
  }
  return "";
}

interface TurnPreview {
  openerId: string;
  prompt: string;
  reply: string;
  top: number;
  left: number;
  edge: "start" | "end" | null;
}

const TurnRail: FC<{ viewportRef: RefObject<HTMLElement | null> }> = ({
  viewportRef,
}) => {
  const t = useT();
  const aui = useAui();
  const detachFromBottom = useDetachThreadFromBottom();
  const signature = useAuiState(
    ({ thread }) => threadTurns(thread.messages).signature,
  );
  const threadId = useAuiState(({ threadListItem }) => threadListItem.remoteId);
  const incognito = useChatRuntimeStore((state) => state.incognito);
  const bookmarkedIds = useBookmarkedTurnsStore((state) =>
    threadId ? state.bookmarkedByThread[threadId] : undefined,
  );
  const toggleBookmarkedTurn = useBookmarkedTurnsStore(
    (state) => state.toggleBookmarkedTurn,
  );
  const openerIds = useMemo(
    () => (signature ? signature.split("\n") : []),
    [signature],
  );
  const bookmarked = useMemo(() => new Set(bookmarkedIds), [bookmarkedIds]);
  const anchorRef = useRef<HTMLDivElement>(null);
  const railRef = useRef<HTMLElement>(null);
  const messageIndexRef = useRef<{
    messages: readonly PreviewMessage[] | null;
    index: Map<string, number>;
  }>({ messages: null, index: new Map() });
  const previewId = useId();
  const [preview, setPreview] = useState<TurnPreview | null>(null);
  const [previewOpen, setPreviewOpen] = useState(false);
  const lastReplyRef = useRef(" ");
  const previewOpenerId = previewOpen ? preview?.openerId : undefined;
  const liveReply = useAuiState(({ thread }) => {
    if (!previewOpenerId) {
      return null;
    }
    const messages = thread.messages;
    for (let index = messages.length - 1; index >= 0; index--) {
      if (opensTurn(messages[index])) {
        return messages[index].id === previewOpenerId
          ? turnReplyText(messages, index)
          : null;
      }
    }
    return null;
  });
  const hideTimerRef = useRef<number | undefined>(undefined);
  const cancelHide = useCallback(
    () => window.clearTimeout(hideTimerRef.current),
    [],
  );
  useEffect(() => cancelHide, [cancelHide]);
  // set on the elements, not in state, so hovering never re-renders the memoized markers
  const raisedRef = useRef<HTMLElement[]>([]);
  const setActiveMarker = useCallback((marker: HTMLButtonElement | null) => {
    for (const element of raisedRef.current) {
      element.removeAttribute("data-dist");
    }
    raisedRef.current = [];
    const rail = marker?.parentElement;
    if (!marker || !rail) {
      return;
    }
    const siblings = rail.children;
    const index = Array.prototype.indexOf.call(siblings, marker);
    for (let dist = 0; dist <= PYRAMID_REACH; dist++) {
      for (const neighbour of new Set([
        siblings[index - dist],
        siblings[index + dist],
      ])) {
        if (neighbour instanceof HTMLElement) {
          neighbour.setAttribute("data-dist", String(dist));
          raisedRef.current.push(neighbour);
        }
      }
    }
  }, []);

  const jumpToTurn = useCallback(
    async (messageId: string) => {
      const viewport = viewportRef.current;
      if (viewport) {
        await jumpToMessageIn(viewport, messageId, detachFromBottom);
      }
    },
    [viewportRef, detachFromBottom],
  );

  const onMarkerClick = useCallback(
    (event: MouseEvent<HTMLButtonElement>) => {
      const messageId = event.currentTarget.dataset.turnId;
      if (messageId) {
        void jumpToTurn(messageId);
      }
    },
    [jumpToTurn],
  );

  const showPreview = useCallback(
    (
      event: PointerEvent<HTMLButtonElement> | FocusEvent<HTMLButtonElement>,
    ) => {
      const marker = event.currentTarget;
      const rail = railRef.current;
      const openerId = marker.dataset.turnId;
      if (!rail || !openerId) {
        return;
      }
      cancelHide();
      setActiveMarker(marker);
      const messages = aui.thread().getState().messages;
      if (messageIndexRef.current.messages !== messages) {
        messageIndexRef.current = {
          messages,
          index: new Map(messages.map((message, index) => [message.id, index])),
        };
      }
      const start = messageIndexRef.current.index.get(openerId);
      const box = marker.getBoundingClientRect();
      const turn = Number(marker.dataset.turn);
      setPreviewOpen(true);
      setPreview({
        openerId,
        prompt:
          start === undefined
            ? ""
            : previewText(messages[start].content, PROMPT_PREVIEW_CHARS),
        reply: start === undefined ? "" : turnReplyText(messages, start),
        top: box.top + box.height / 2,
        left: rail.getBoundingClientRect().right,
        edge: turn === 1 ? "start" : turn === openerIds.length ? "end" : null,
      });
    },
    [aui, cancelHide, setActiveMarker, openerIds.length],
  );
  const onRailScroll = useCallback((event: UIEvent<HTMLElement>) => {
    const rail = event.currentTarget;
    const focused = document.activeElement;
    if (focused instanceof HTMLButtonElement && rail.contains(focused)) {
      const box = focused.getBoundingClientRect();
      setPreview((current) =>
        current && current.openerId === focused.dataset.turnId
          ? { ...current, top: box.top + box.height / 2 }
          : current,
      );
    }
  }, []);
  // the rail is overflow-hidden so the wheel reaches the thread; it follows the thread instead
  const turnCount = openerIds.length;
  useEffect(() => {
    const viewport = viewportRef.current;
    const rail = railRef.current;
    if (!viewport || !rail || turnCount < MIN_NAVIGATOR_TURNS) {
      return;
    }
    let frame = 0;
    let fitPending = true;
    let railRange = 0;
    let railFull = 0;
    let railView = 0;
    const setStyle = (name: string, value: string) => {
      if (rail.style.getPropertyValue(name) !== value) {
        rail.style.setProperty(name, value);
      }
    };
    const fade = (hidden: number) => `${railFade(hidden, railView)}px`;
    // the mask, not inherited custom properties (those restyle every marker); compared as written
    let mask = "";
    const setFades = (top: number) => {
      const next = `linear-gradient(to bottom, transparent, #000 ${fade(top)}, #000 calc(100% - ${fade(railRange - top)}), transparent)`;
      if (next !== mask) {
        mask = next;
        rail.style.setProperty("-webkit-mask-image", next);
        rail.style.setProperty("mask-image", next);
      }
    };
    // reads before writes, no-op writes skipped: one layout per frame
    const sync = () => {
      frame = 0;
      const scrollTop = viewport.scrollTop;
      const range = viewport.scrollHeight - viewport.clientHeight;
      const anchor = anchorRef.current;
      let fit: Record<string, string> | null = null;
      if (fitPending && anchor) {
        const box = viewport.getBoundingClientRect();
        const anchorBox = anchor.getBoundingClientRect();
        const centre = anchorBox.top;
        // from the panel edge, so switching overlay and classic scroll bars never moves the rail
        const edge = Math.max(
          0,
          anchorBox.left -
            box.left -
            (Number.parseFloat(getComputedStyle(viewport).paddingLeft) || 0) +
            (Number.parseFloat(
              viewport.style.getPropertyValue(THREAD_GUTTER_SHIFT_PROPERTY),
            ) || 0),
        );
        if (anchor.style.getPropertyValue("--rail-edge") !== `${edge}px`) {
          anchor.style.setProperty("--rail-edge", `${edge}px`);
        }
        // snap line, pitch and start to device pixels, or 125% scaling renders uneven dashes
        const dpr = window.devicePixelRatio || 1;
        const dash = rail.querySelector("span");
        const shift = Number.parseFloat(rail.style.marginTop) || 0;
        const top = dash ? (dash.getBoundingClientRect().top - shift) * dpr : 0;
        fit = {
          "max-height": `${railMaxHeight(centre - box.top, box.bottom - centre)}px`,
          "margin-top": `${(Math.round(top) - top) / dpr}px`,
          "--rail-row": `${Math.round(RAIL_ROW_PX * dpr) / dpr}px`,
          "--rail-line": `${Math.max(1, Math.round(2 * dpr)) / dpr}px`,
        };
      }
      fitPending = false;
      if (fit) {
        for (const [name, value] of Object.entries(fit)) {
          setStyle(name, value);
        }
        railFull = rail.scrollHeight;
        railView = rail.clientHeight;
        railRange = Math.max(0, railFull - railView);
      }
      const progress = range > 0 ? scrollTop / range : 0;
      const ahead = 0.5 + (progress - 0.5) * RAIL_LEAD;
      const railTop = Math.min(
        Math.max(ahead * railFull - railView / 2, 0),
        railRange,
      );
      rail.scrollTop = railTop;
      setFades(railTop);
    };
    const schedule = () => {
      if (!frame) {
        frame = requestAnimationFrame(sync);
      }
    };
    const refit = () => {
      fitPending = true;
      schedule();
    };
    const fadeEnds = () => setFades(rail.scrollTop);
    const onFocusOut = (event: globalThis.FocusEvent) => {
      if (!rail.contains(event.relatedTarget as Node | null)) {
        schedule();
      }
    };
    sync();
    viewport.addEventListener("scroll", schedule, { passive: true });
    rail.addEventListener("scroll", fadeEnds, { passive: true });
    rail.addEventListener("focusout", onFocusOut);
    const resize = new ResizeObserver(refit);
    resize.observe(rail);
    resize.observe(viewport);
    // In the visual novel view its height follows the composer (index.css).
    const gutter = anchorRef.current?.firstElementChild;
    if (gutter) {
      resize.observe(gutter);
    }
    return () => {
      viewport.removeEventListener("scroll", schedule);
      rail.removeEventListener("scroll", fadeEnds);
      rail.removeEventListener("focusout", onFocusOut);
      resize.disconnect();
      cancelAnimationFrame(frame);
    };
  }, [viewportRef, turnCount]);
  useEffect(() => {
    const viewport = viewportRef.current;
    const rail = railRef.current;
    if (!viewport || !rail || turnCount < MIN_NAVIGATOR_TURNS) {
      return;
    }
    const markerFor = new Map<Element, HTMLElement>();
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          const marker = markerFor.get(entry.target);
          if (marker)
            marker.toggleAttribute("data-in-view", entry.isIntersecting);
        }
      },
      { root: viewport },
    );
    // Rows mount and unmount as the reader moves, so the watched set follows them.
    const watch = () => {
      observer.disconnect();
      markerFor.clear();
      const messages = new Map<string, Element>();
      for (const message of viewport.querySelectorAll("[data-message-id]")) {
        messages.set(message.getAttribute("data-message-id") ?? "", message);
      }
      for (const marker of rail.querySelectorAll<HTMLElement>(
        "button[data-turn-id]",
      )) {
        const message = messages.get(marker.dataset.turnId ?? "");
        if (message) {
          markerFor.set(message, marker);
          observer.observe(message);
        } else {
          marker.removeAttribute("data-in-view");
        }
      }
    };
    watch();
    const unsubscribe = subscribeMountedRows(watch);
    return () => {
      unsubscribe();
      observer.disconnect();
    };
  }, [viewportRef, signature, turnCount]);
  const hidePreview = useCallback(() => {
    cancelHide();
    hideTimerRef.current = window.setTimeout(() => {
      setPreviewOpen(false);
      setActiveMarker(null);
    }, PREVIEW_HIDE_DELAY_MS);
  }, [cancelHide, setActiveMarker]);
  // WebView2 sends no pointerleave on exit onto the window frame, so close on leave or resize
  useEffect(() => {
    if (!previewOpen) {
      return;
    }
    const close = () => {
      cancelHide();
      setPreviewOpen(false);
      setActiveMarker(null);
    };
    const onOut = (event: globalThis.MouseEvent) => {
      if (!event.relatedTarget) {
        close();
      }
    };
    document.addEventListener("mouseout", onOut);
    window.addEventListener("resize", close);
    window.addEventListener("blur", close);
    return () => {
      document.removeEventListener("mouseout", onOut);
      window.removeEventListener("resize", close);
      window.removeEventListener("blur", close);
    };
  }, [previewOpen, cancelHide, setActiveMarker]);

  const onRailKeyDown = useCallback(
    (event: KeyboardEvent<HTMLElement>) => {
      if (event.key === "Escape") {
        cancelHide();
        setPreviewOpen(false);
        setActiveMarker(null);
        return;
      }
      const markers = Array.from(
        event.currentTarget.querySelectorAll<HTMLButtonElement>(
          "button[data-turn-id]",
        ),
      );
      const current = markers.indexOf(
        document.activeElement as HTMLButtonElement,
      );
      if (current < 0) {
        return;
      }
      let next: number;
      switch (event.key) {
        case "ArrowUp":
          next = current - 1;
          break;
        case "ArrowDown":
          next = current + 1;
          break;
        case "Home":
          next = 0;
          break;
        case "End":
          next = markers.length - 1;
          break;
        default:
          return;
      }
      event.preventDefault();
      markers[Math.min(Math.max(next, 0), markers.length - 1)]?.focus();
    },
    [cancelHide, setActiveMarker],
  );

  const markers = useMemo(
    () =>
      openerIds.map((openerId, index) => {
        const isBookmarked = bookmarked.has(openerId);
        return (
          <button
            key={openerId}
            type="button"
            data-turn-id={openerId}
            data-turn={index + 1}
            tabIndex={index === 0 ? 0 : -1}
            aria-describedby={previewId}
            aria-label={t(
              isBookmarked ? "turns.bookmarkedLabel" : "turns.label",
              {
                number: index + 1,
              },
            )}
            onClick={onMarkerClick}
            onPointerEnter={showPreview}
            onPointerLeave={hidePreview}
            onFocus={showPreview}
            onBlur={hidePreview}
            className="group flex h-[var(--rail-row,8px)] w-full shrink-0 cursor-pointer items-center justify-start rounded-sm pl-1.5 outline-none focus-visible:ring-1 focus-visible:ring-ring"
          >
            {/* only scale animates: a tint transition restyles the rail every scrolled frame */}
            <span
              className={cn(
                "h-[var(--rail-line,2px)] w-6 origin-left scale-x-[0.333] rounded-full transition-[scale] duration-150 ease-out group-data-[dist=0]:scale-x-100 group-data-[dist=1]:scale-x-[0.667] group-data-[dist=2]:scale-x-[0.417] motion-reduce:transition-none",
                isBookmarked
                  ? "bg-primary"
                  : "bg-muted-foreground opacity-30 group-data-[in-view]:opacity-100 group-data-[dist=0]:bg-foreground group-data-[dist=0]:opacity-100",
              )}
            />
          </button>
        );
      }),
    [
      openerIds,
      bookmarked,
      t,
      previewId,
      onMarkerClick,
      showPreview,
      hidePreview,
    ],
  );

  if (openerIds.length < MIN_NAVIGATOR_TURNS) {
    return null;
  }

  const previewBookmarked = preview ? bookmarked.has(preview.openerId) : false;
  const previewReply = preview ? (liveReply ?? preview.reply) : "";
  if (previewReply) {
    lastReplyRef.current = previewReply;
  }
  return (
    <div
      ref={anchorRef}
      {...{ [FIND_SKIP_ATTRIBUTE]: "" }}
      // Sticky top-1/2 sits below the viewport's top padding; take half back to centre.
      className="aui-turn-navigator-anchor pointer-events-none select-none sticky top-[calc(50%_-_var(--thread-header-offset,1rem)/2)] z-10 h-0 w-full shrink-0"
    >
      <div
        style={{
          left: "calc(-1 * var(--rail-edge, 0px))",
          width:
            "calc((100% - min(100%, var(--thread-content-max-width))) / 2 + var(--rail-edge, 0px))",
        }}
        className="aui-turn-navigator-gutter @container/turn-gutter absolute top-0 h-0"
      >
        <div className="absolute top-0 left-[-0.5rem] flex w-9 -translate-y-1/2 flex-col items-start opacity-0 transition-opacity duration-150 hover:opacity-100 focus-within:opacity-100 @min-[2.25rem]/turn-gutter:opacity-100">
          <nav
            aria-label={t("turns.navigator")}
            style={{
              height: `min(calc(var(--rail-row, 8px) * ${openerIds.length} + 8px), calc(100dvh - 18rem))`,
            }}
            ref={railRef}
            onKeyDown={onRailKeyDown}
            onScroll={onRailScroll}
            className="aui-turn-navigator pointer-events-auto flex w-9 shrink-0 flex-col overflow-y-hidden py-1 transition-[height] duration-300 ease-[cubic-bezier(0.16,1,0.3,1)] [contain:layout_paint] motion-reduce:transition-none"
          >
            {markers}
          </nav>
        </div>
      </div>
      {/* portaled out of the autoscroll observer; invisible, not unmounted: no :has() restyle */}
      {createPortal(
        <div
          id={previewId}
          role="tooltip"
          {...{ [FIND_SKIP_ATTRIBUTE]: "" }}
          style={
            preview
              ? {
                  top: preview.top,
                  left: `calc(${preview.left}px + 2px)`,
                  maxWidth: `calc(100vw - ${preview.left}px - 1.5rem)`,
                  transform: `translateY(${preview.edge === "start" ? "-1rem" : preview.edge === "end" ? "calc(-100% + 1rem)" : "-50%"})`,
                }
              : undefined
          }
          onPointerEnter={cancelHide}
          onPointerLeave={hidePreview}
          className={cn(
            "aui-turn-preview dropdown-surface pointer-events-auto fixed z-50 flex w-80 select-none flex-col gap-1 rounded-lg bg-popover p-3 text-popover-foreground text-ui-13 shadow-[0_2px_8px_-2px_rgba(0,0,0,0.16)]",
            !previewOpen && "invisible",
          )}
        >
          <div className="flex items-center gap-2">
            <p className="min-w-0 flex-1 truncate font-medium text-ui-13 leading-5">
              {preview?.prompt || " "}
            </p>
            {threadId && !incognito && (
              <button
                type="button"
                tabIndex={-1}
                aria-label={t(
                  previewBookmarked ? "turns.removeBookmark" : "turns.bookmark",
                )}
                onClick={() =>
                  preview && toggleBookmarkedTurn(threadId, preview.openerId)
                }
                className="flex size-6 shrink-0 cursor-pointer items-center justify-center rounded-md hover:bg-accent"
              >
                <HugeiconsIcon
                  icon={BookmarkIcon}
                  strokeWidth={1.75}
                  className={cn("size-4", previewBookmarked && "fill-current")}
                />
              </button>
            )}
          </div>
          {/* collapsed by class, not `hidden`: display toggles restyle the document via :has() */}
          <p
            className={cn(
              "line-clamp-3 pr-1.5 text-muted-foreground text-ui-13 leading-5",
              !previewReply && "invisible -mt-1 h-0",
            )}
          >
            {lastReplyRef.current}
          </p>
        </div>,
        document.body,
      )}
    </div>
  );
};
