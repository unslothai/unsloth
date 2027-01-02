// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";

import { useAui } from "@assistant-ui/react";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type FC,
  type RefObject,
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import { createPortal } from "react-dom";

import {
  type Box,
  CommentForm,
  Mark,
  SURFACE,
} from "@/features/browser/annotate-parts";
import { panelViewsAvailable } from "@/features/browser";
import { normalizeQuoteText } from "@/features/chat/quotes/quote-prompt";
import { useInDetachedChat } from "@/features/chat/runtime-provider";
import { askInSideChat } from "@/features/chat/side-chat-return";
import {
  EMPTY_QUOTES,
  liveQuoteRange,
  useSelectionQuotes,
} from "@/features/chat/quotes/selection-quotes-store";
import {
  readSelectionNext,
  takeReadSelection,
} from "@/features/chat/voice/read-aloud-selection";
import { useVoiceSettingsStore } from "@/features/settings/stores/voice-settings-store";
import { useT } from "@/i18n";
import { ReadAloudIcon } from "@/lib/action-bar-icons";
import { isBackendRouteUrl } from "@/lib/api-base";
import { cn } from "@/lib/utils";
import { swapFormulas } from "./thread-fast-copy";

const REPLY_SELECTOR = ".aui-assistant-message-content";
const EDITABLE_SELECTOR =
  "textarea, input, select, button, [contenteditable]:not([contenteditable='false'])";
const ANNOTATE_UI = "[data-annotate-ui]";
const GAP = 8;
const PAD = 5;

type Picked = { text: string; range: Range };

function sameEnds(a: Range, b: Range): boolean {
  return (
    a.compareBoundaryPoints(Range.START_TO_START, b) === 0 &&
    a.compareBoundaryPoints(Range.END_TO_END, b) === 0
  );
}

export function pickReplySelection(
  viewport: Element,
  selection: Selection | null,
): Picked | null {
  if (!selection || selection.isCollapsed || selection.rangeCount !== 1) {
    return null;
  }
  const selected = selection.getRangeAt(0);
  // A paragraph selection ends inside the next block, often a button.
  const texts = selectedTextNodes(selected).filter(
    (text) => !text.parentElement?.closest(EDITABLE_SELECTOR),
  );
  const first = texts[0];
  const last = texts.at(-1);
  const reply = first?.parentElement?.closest(REPLY_SELECTOR);
  if (
    !first ||
    !last ||
    !reply ||
    !viewport.contains(reply) ||
    !reply.contains(last)
  ) {
    return null;
  }
  const range = document.createRange();
  range.setStart(
    first,
    first === selected.startContainer ? selected.startOffset : 0,
  );
  range.setEnd(
    last,
    last === selected.endContainer ? selected.endOffset : last.length,
  );
  if (!sameEnds(range, selected)) {
    selection.removeAllRanges();
    selection.addRange(range);
  }
  const text = normalizeQuoteText(selection.toString());
  return text ? { text, range: range.cloneRange() } : null;
}

const WEB_LINK = /^https?:\/\/\S+$/i;

function selectedLinks(range: Range): Map<Element, string> {
  const links = new Map<Element, string>();
  for (const node of selectedTextNodes(range)) {
    const link = node.parentElement?.closest("a[href]");
    if (
      !link ||
      links.has(link) ||
      node.parentElement?.closest(EDITABLE_SELECTOR)
    ) {
      continue;
    }
    const href = link.getAttribute("href")?.trim();
    if (href && WEB_LINK.test(href) && !isBackendRouteUrl(href)) {
      links.set(link, href);
    }
  }
  return links;
}

// Browser selection omits hidden text and keeps paragraph breaks.
function withLinkTargets(selection: Selection, text: string): string {
  if (selection.rangeCount === 0) {
    return text;
  }
  const range = selection.getRangeAt(0);
  const links = selectedLinks(range);
  if (links.size === 0) {
    return text;
  }

  const read = (part: Range) => {
    selection.removeAllRanges();
    selection.addRange(part);
    return normalizeQuoteText(selection.toString());
  };
  // Advance past each link so long link lists stay linear.
  const rest = range.cloneRange();
  let quote = "";
  let tail = text;
  let remaining = links.size;
  for (const [link, href] of links) {
    remaining -= 1;
    const part = rest.cloneRange();
    if (!link.contains(part.endContainer)) {
      part.setEndAfter(link);
    }
    const startsInLink = link.contains(part.startContainer);
    const piece = read(part);
    let label = piece;
    if (!startsInLink) {
      part.setStartBefore(link);
      label = read(part);
    }
    const at = tail.length - tail.trimStart().length;
    if (!label || !piece.endsWith(label) || !tail.startsWith(piece, at)) {
      continue;
    }
    quote +=
      tail.slice(0, at + piece.length) + (label === href ? "" : ` (${href})`);
    tail = tail.slice(at + piece.length);
    if (remaining > 0) {
      rest.setStartAfter(link);
    }
  }
  return quote + tail;
}

// Only when a button is pressed: swapping formulas moves the selection for a moment.
function quoteText({ text, range }: Picked, purpose: "chat" | "speech"): string {
  const selection = document.getSelection();
  if (!selection || range.collapsed) {
    return text;
  }
  // A tap on the toolbar can clear it, and a key can have moved it.
  if (selection.rangeCount !== 1 || !sameEnds(range, selection.getRangeAt(0))) {
    selection.removeAllRanges();
    selection.addRange(range.cloneRange());
  }
  const putFormulasBack = swapFormulas(selection);
  try {
    const once = putFormulasBack ? normalizeQuoteText(selection.toString()) : text;
    if (!once) return text;
    return purpose === "chat" ? withLinkTargets(selection, once) : once;
  } finally {
    putFormulasBack?.();
  }
}

function isVisibleIn(rect: DOMRect, bounds: DOMRect): boolean {
  return (
    rect.bottom > bounds.top &&
    rect.top < bounds.bottom &&
    rect.width + rect.height > 0
  );
}

function selectedTextNodes(range: Range): Text[] {
  const common = range.commonAncestorContainer;
  if (common.nodeType === Node.TEXT_NODE) {
    return (common as Text).data.trim() ? [common as Text] : [];
  }
  const texts: Text[] = [];
  const walker = document.createTreeWalker(common, NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const text = node as Text;
    if (
      range.intersectsNode(text) &&
      text.data.trim() &&
      !(text === range.endContainer && range.endOffset === 0) &&
      !(text === range.startContainer && range.startOffset >= text.length)
    ) {
      texts.push(text);
    }
  }
  return texts;
}

// Not range.getClientRects(): a triple click also reports the next block's box.
function textRects(range: Range): DOMRect[] {
  const rects: DOMRect[] = [];
  for (const text of selectedTextNodes(range)) {
    const piece = document.createRange();
    piece.selectNodeContents(text);
    if (text === range.startContainer) {
      piece.setStart(text, range.startOffset);
    }
    if (text === range.endContainer) {
      piece.setEnd(text, range.endOffset);
    }
    for (const rect of piece.getClientRects()) {
      if (rect.width > 0) {
        rects.push(rect);
      }
    }
  }
  return rects;
}

function markBox(range: Range, viewport: HTMLElement): Box | null {
  const last = textRects(range).at(-1);
  if (!last) {
    return null;
  }
  const origin = viewport.getBoundingClientRect();
  const { left, top, right, bottom } = last;
  return {
    left: left - origin.left + viewport.scrollLeft - PAD,
    top: top - origin.top + viewport.scrollTop - PAD,
    width: right - left + PAD * 2,
    height: bottom - top + PAD * 2,
  };
}

function place(el: HTMLElement, anchor: DOMRect, bounds: DOMRect): void {
  const width = el.offsetWidth;
  const height = el.offsetHeight;
  let top = anchor.top - height - GAP;
  if (top < bounds.top + 4) {
    top = anchor.bottom + GAP;
  }
  const left = Math.min(
    Math.max(anchor.left, GAP),
    window.innerWidth - width - GAP,
  );
  el.style.left = `${Math.round(left)}px`;
  el.style.top = `${Math.round(top)}px`;
}

export const SelectionQuoteLayer: FC<{
  threadKey: string;
  viewportRef: RefObject<HTMLElement | null>;
}> = ({ threadKey, viewportRef }) => {
  const t = useT();
  const [picked, setPicked] = useState<Picked | null>(null);
  const [, setFrame] = useState(0);
  const toolbarRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const quotes = useSelectionQuotes(
    (s) => s.byThread[threadKey] ?? EMPTY_QUOTES,
  );
  const editingId = useSelectionQuotes((s) =>
    s.editing?.threadKey === threadKey ? s.editing.id : null,
  );
  const editing = editingId
    ? quotes.find((quote) => quote.id === editingId)
    : undefined;
  const editingRange = editing ? liveQuoteRange(editing.id) : null;

  // biome-ignore lint/correctness/useExhaustiveDependencies: a thread switch drops the offer.
  useEffect(() => setPicked(null), [threadKey]);

  const session = useSelectionQuotes((s) => s.editing);
  const [typed, setTyped] = useState<{ session: object; text: string } | null>(
    null,
  );
  const draft =
    typed && typed.session === session ? typed.text : (editing?.comment ?? "");
  const setDraft = useCallback(
    (text: string) => {
      if (session) {
        setTyped({ session, text });
      }
    },
    [session],
  );
  // Layout effect: the first keystroke after Add to chat must land in the form.
  useLayoutEffect(() => {
    if (editingId) {
      inputRef.current?.focus();
    }
  }, [editingId]);

  const threadKeyRef = useRef(threadKey);
  threadKeyRef.current = threadKey;
  // Close the editor on thread or page change, or it would reopen, focused, on return.
  useEffect(
    () => () => {
      const store = useSelectionQuotes.getState();
      if (store.editing?.threadKey === threadKey) {
        store.openEditor(null);
      }
    },
    [threadKey],
  );

  const closeEditor = useCallback(() => {
    const store = useSelectionQuotes.getState();
    const open = store.editing;
    if (open?.threadKey === threadKey) {
      store.openEditor(null);
    }
  }, [threadKey]);

  const saveComment = useCallback(() => {
    if (editingId) {
      useSelectionQuotes.getState().setComment(threadKey, editingId, draft);
    }
    closeEditor();
  }, [closeEditor, draft, editingId, threadKey]);

  useEffect(() => {
    let pointerActive = false;
    let timer = 0;
    let seen: Range | null = null;
    const evaluate = () => {
      const viewport = viewportRef.current;
      const selection = document.getSelection();
      setPicked(viewport ? pickReplySelection(viewport, selection) : null);
      seen = selection?.rangeCount
        ? selection.getRangeAt(0).cloneRange()
        : null;
    };
    const onPointerDown = (event: PointerEvent) => {
      const target = event.target;
      if (target instanceof Node && toolbarRef.current?.contains(target)) {
        return;
      }
      if (target instanceof Element && target.closest(ANNOTATE_UI)) {
        return;
      }
      saveRef.current();
      // A press outside this thread must not re-offer an older selection.
      pointerActive =
        target instanceof Node &&
        Boolean(viewportRef.current?.contains(target));
      setPicked(null);
    };
    const onPointerUp = () => {
      if (!pointerActive) {
        return;
      }
      pointerActive = false;
      window.clearTimeout(timer);
      timer = window.setTimeout(evaluate, 0);
    };
    const onSelectionChange = () => {
      if (pointerActive) {
        return;
      }
      const active = document.activeElement;
      if (
        active instanceof HTMLTextAreaElement ||
        active instanceof HTMLInputElement
      ) {
        setPicked(null);
        return;
      }
      const selection = document.getSelection();
      // A formula swap puts the selection back: a closed toolbar stays closed.
      if (
        seen &&
        selection?.rangeCount === 1 &&
        !selection.isCollapsed &&
        sameEnds(seen, selection.getRangeAt(0))
      ) {
        return;
      }
      window.clearTimeout(timer);
      timer = window.setTimeout(evaluate, 150);
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.isComposing) {
        return;
      }
      setPicked(null);
      if (
        useSelectionQuotes.getState().editing?.threadKey ===
        threadKeyRef.current
      ) {
        event.stopPropagation();
        closeRef.current();
      }
    };
    document.addEventListener("pointerdown", onPointerDown, true);
    document.addEventListener("pointerup", onPointerUp, true);
    document.addEventListener("selectionchange", onSelectionChange);
    // Save on focus leaving the form, before a Send it may reach.
    const onFocusIn = (event: FocusEvent) => {
      const target = event.target;
      if (!(target instanceof Element && target.closest(ANNOTATE_UI))) {
        saveRef.current();
      }
    };
    document.addEventListener("keydown", onKeyDown, true);
    document.addEventListener("focusin", onFocusIn, true);
    return () => {
      document.removeEventListener("focusin", onFocusIn, true);
      window.clearTimeout(timer);
      document.removeEventListener("pointerdown", onPointerDown, true);
      document.removeEventListener("pointerup", onPointerUp, true);
      document.removeEventListener("selectionchange", onSelectionChange);
      document.removeEventListener("keydown", onKeyDown, true);
    };
  }, [viewportRef]);

  const saveRef = useRef(saveComment);
  const closeRef = useRef(closeEditor);
  useLayoutEffect(() => {
    saveRef.current = () => {
      if (useSelectionQuotes.getState().editing?.threadKey === threadKey) {
        saveComment();
      }
    };
    closeRef.current = closeEditor;
  });

  const tracking = picked !== null || quotes.length > 0;
  useEffect(() => {
    if (!tracking) {
      return;
    }
    let raf = 0;
    const bump = () => {
      if (raf) {
        return;
      }
      raf = requestAnimationFrame(() => {
        raf = 0;
        setFrame((frame) => frame + 1);
      });
    };
    window.addEventListener("scroll", bump, { capture: true, passive: true });
    window.addEventListener("resize", bump);
    const viewport = viewportRef.current;
    const observer = viewport ? new ResizeObserver(bump) : null;
    if (viewport) {
      observer?.observe(viewport);
    }
    return () => {
      cancelAnimationFrame(raf);
      observer?.disconnect();
      window.removeEventListener("scroll", bump, true);
      window.removeEventListener("resize", bump);
    };
  }, [tracking, viewportRef]);

  // Every render: setFrame re-renders on scroll; the anchor is a live range.
  useLayoutEffect(() => {
    const el = toolbarRef.current;
    const range = picked?.range;
    const bounds = viewportRef.current?.getBoundingClientRect();
    if (!el || !range || !bounds) {
      return;
    }
    const first = textRects(range)[0] ?? range.getBoundingClientRect();
    const hit = document.elementFromPoint(
      first.left + 1,
      first.top + first.height / 2,
    );
    const visible =
      isVisibleIn(range.getBoundingClientRect(), bounds) &&
      Boolean(hit && viewportRef.current?.contains(hit));
    el.style.visibility = visible ? "visible" : "hidden";
    if (visible) {
      place(el, first, bounds);
    }
  });

  const aui = useAui();
  const ttsEnabled = useVoiceSettingsStore((s) => s.ttsEnabled);
  // Reply's Read aloud keeps voice routing; the adapter reads the selection.
  const readAloud = useCallback(() => {
    if (!picked) {
      return;
    }
    const start = picked.range.startContainer;
    const id = (
      start.nodeType === Node.ELEMENT_NODE
        ? (start as Element)
        : start.parentElement
    )
      ?.closest("[data-message-id]")
      ?.getAttribute("data-message-id");
    if (!id) {
      return;
    }
    readSelectionNext(quoteText(picked, "speech"));
    try {
      aui.thread().message({ id }).speak();
    } catch {
      takeReadSelection();
    }
    setPicked(null);
  }, [aui, picked]);

  const inSideChat = useInDetachedChat();
  const askPickedInSideChat = useCallback(() => {
    if (!picked) {
      return;
    }
    askInSideChat(quoteText(picked, "chat"));
    document.getSelection()?.removeAllRanges();
    setPicked(null);
  }, [picked]);

  const addToChat = useCallback(() => {
    if (!picked) {
      return;
    }
    const store = useSelectionQuotes.getState();
    const id = store.add(threadKey, quoteText(picked, "chat"), picked.range);
    store.openEditor({ threadKey, id });
    document.getSelection()?.removeAllRanges();
    setPicked(null);
  }, [picked, threadKey]);

  const viewport = viewportRef.current;
  const layer = viewport
    ? { width: viewport.scrollWidth, height: viewport.scrollHeight }
    : null;
  const editingBox =
    viewport && editingRange ? markBox(editingRange, viewport) : null;

  return (
    <>
      {viewport && layer
        ? createPortal(
            <div className="aui-selection-annotations pointer-events-none absolute top-0 left-0 z-20 size-0 overflow-visible">
              {quotes.map((quote, index) => {
                const range = liveQuoteRange(quote.id);
                const box = range ? markBox(range, viewport) : null;
                return box ? (
                  <Mark
                    key={quote.id}
                    outline={false}
                    compact={true}
                    box={box}
                    number={index + 1}
                    label={
                      quote.comment ||
                      t("chatComposer.quotes.editQuote", { index: index + 1 })
                    }
                    onOpen={() => {
                      saveRef.current();
                      useSelectionQuotes
                        .getState()
                        .openEditor({ threadKey, id: quote.id });
                    }}
                  />
                ) : null;
              })}
              {editing && editingBox ? (
                <CommentForm
                  key={editing.id}
                  inputRef={inputRef}
                  box={editingBox}
                  layer={layer}
                  draft={draft}
                  onDraft={setDraft}
                  onSave={saveComment}
                  placeholder={t("chatComposer.quotes.commentPlaceholder")}
                />
              ) : null}
            </div>,
            viewport,
          )
        : null}
      {picked && !editing
        ? createPortal(
            <div
              ref={toolbarRef}
              role="toolbar"
              aria-label={t("chatComposer.quotes.toolbar")}
              className={cn(
                "unsloth-selection-toolbar fixed z-50 flex h-10 items-center rounded-full px-1 text-sm",
                SURFACE,
              )}
              style={{ left: 0, top: 0, visibility: "hidden" }}
              // Keeps the page selection through the click.
              onPointerDown={(event) => event.preventDefault()}
              onMouseDown={(event) => event.preventDefault()}
            >
              <button
                type="button"
                className="flex h-8 cursor-pointer items-center whitespace-nowrap rounded-full px-2.5 transition-colors hover:bg-muted focus-visible:bg-muted focus-visible:outline-none dark:hover:bg-neutral-700 dark:focus-visible:bg-neutral-700"
                onClick={addToChat}
              >
                {t("chatComposer.quotes.addToChat")}
              </button>
              {!inSideChat && panelViewsAvailable() ? (
                <>
                  <span
                    aria-hidden={true}
                    className="mx-0.5 h-4 w-px bg-border dark:bg-neutral-600"
                  />
                  <button
                    type="button"
                    data-ask-in-side-chat=""
                    className="flex h-8 cursor-pointer items-center whitespace-nowrap rounded-full px-2.5 transition-colors hover:bg-muted focus-visible:bg-muted focus-visible:outline-none dark:hover:bg-neutral-700 dark:focus-visible:bg-neutral-700"
                    onClick={askPickedInSideChat}
                  >
                    {t("chatComposer.quotes.askInSideChat")}
                  </button>
                </>
              ) : null}
              {ttsEnabled ? (
                <>
                  <span
                    aria-hidden={true}
                    className="mx-0.5 h-4 w-px bg-border dark:bg-neutral-600"
                  />
                  <button
                    type="button"
                    aria-label={t("messageActions.readAloud")}
                    title={t("messageActions.readAloud")}
                    className="flex size-8 cursor-pointer items-center justify-center rounded-full transition-colors hover:bg-muted focus-visible:bg-muted focus-visible:outline-none dark:hover:bg-neutral-700 dark:focus-visible:bg-neutral-700"
                    onClick={readAloud}
                  >
                    <HugeiconsIcon
                      icon={ReadAloudIcon}
                      strokeWidth={1.75}
                      className="size-4"
                    />
                  </button>
                </>
              ) : null}
            </div>,
            document.body,
          )
        : null}
    </>
  );
};
