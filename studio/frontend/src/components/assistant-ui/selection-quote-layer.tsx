// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";

import { useAui } from "@assistant-ui/react";
import { MessageAdd01Icon } from "@hugeicons/core-free-icons";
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
import { normalizeQuoteText } from "@/features/chat/quotes/quote-prompt";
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
import { cn } from "@/lib/utils";

const REPLY_SELECTOR = ".aui-assistant-message-content";
const EDITABLE_SELECTOR =
  "textarea, input, select, button, [contenteditable]:not([contenteditable='false'])";
const ANNOTATE_UI = "[data-annotate-ui]";
const HIGHLIGHT_NAME = "unsloth-quote";
const GAP = 8;
const PAD = 5;

type Picked = { text: string; range: Range };

function elementOf(node: Node): Element | null {
  return node.nodeType === Node.ELEMENT_NODE
    ? (node as Element)
    : node.parentElement;
}

export function pickReplySelection(
  viewport: Element,
  selection: Selection | null,
): Picked | null {
  if (!selection || selection.isCollapsed || selection.rangeCount !== 1) {
    return null;
  }
  const selected = selection.getRangeAt(0);
  const range = selected.cloneRange();
  const start = elementOf(range.startContainer);
  const reply = start?.closest(REPLY_SELECTOR);
  if (!start || !reply || !viewport.contains(reply)) {
    return null;
  }
  const end = elementOf(range.endContainer);
  if (!end || !reply.contains(end)) {
    // A triple click ends at offset 0 of the next block, which may be the next row.
    if (range.endOffset !== 0) {
      return null;
    }
    range.setEnd(reply, reply.childNodes.length);
    // Only the boundary itself may lie past the reply, not later messages.
    if (range.toString().trim() !== selected.toString().trim()) {
      return null;
    }
  }
  if (start.closest(EDITABLE_SELECTOR) || end?.closest(EDITABLE_SELECTOR)) {
    return null;
  }
  const text = normalizeQuoteText(selection.toString());
  return text ? { text, range } : null;
}

type HighlightLike = object;
type HighlightApi = {
  registry: {
    set(name: string, value: HighlightLike): void;
    delete(name: string): void;
  };
  Highlight: new (...ranges: Range[]) => HighlightLike;
};

function highlightApi(): HighlightApi | null {
  const scope = globalThis as {
    CSS?: { highlights?: HighlightApi["registry"] };
    Highlight?: HighlightApi["Highlight"];
  };
  if (!scope.CSS?.highlights || typeof scope.Highlight !== "function") {
    return null;
  }
  return { registry: scope.CSS.highlights, Highlight: scope.Highlight };
}

// Compare mounts two layers; they share one highlight name.
const highlightRanges = new Map<symbol, Range[]>();
function paintQuoteHighlights(): void {
  const api = highlightApi();
  if (!api) {
    return;
  }
  const ranges = [...highlightRanges.values()].flat();
  if (ranges.length === 0) {
    api.registry.delete(HIGHLIGHT_NAME);
  } else {
    api.registry.set(HIGHLIGHT_NAME, new api.Highlight(...ranges));
  }
}

function isVisibleIn(rect: DOMRect, bounds: DOMRect): boolean {
  return (
    rect.bottom > bounds.top &&
    rect.top < bounds.bottom &&
    rect.width + rect.height > 0
  );
}

// Not range.getClientRects(): a triple-click range also reports the next block's element box.
function textRects(range: Range): DOMRect[] {
  const common = range.commonAncestorContainer;
  const root = common.nodeType === Node.TEXT_NODE ? common.parentNode : common;
  if (!root) {
    return [];
  }
  const rects: DOMRect[] = [];
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const text = node as Text;
    if (!(range.intersectsNode(text) && text.data.trim())) {
      continue;
    }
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
  const rects = textRects(range);
  if (rects.length === 0) {
    return null;
  }
  const origin = viewport.getBoundingClientRect();
  const left = Math.min(...rects.map((rect) => rect.left));
  const top = Math.min(...rects.map((rect) => rect.top));
  const right = Math.max(...rects.map((rect) => rect.right));
  const bottom = Math.max(...rects.map((rect) => rect.bottom));
  return {
    left: left - origin.left + viewport.scrollLeft - PAD,
    top: top - origin.top + viewport.scrollTop - PAD,
    width: right - left + PAD * 2,
    height: bottom - top + PAD * 2,
  };
}

function place(
  el: HTMLElement,
  anchor: DOMRect,
  bounds: DOMRect,
  x: number,
): void {
  const width = el.offsetWidth;
  const height = el.offsetHeight;
  let top = anchor.top - height - GAP;
  if (top < bounds.top + 4) {
    top = anchor.bottom + GAP;
  }
  const left = Math.min(
    Math.max(x - width / 2, GAP),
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
  const releaseXRef = useRef<number | null>(null);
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

  // Keyed by editor session (a new object per opening): a reopen starts from the stored comment.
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
    const evaluate = () => {
      const viewport = viewportRef.current;
      setPicked(
        viewport ? pickReplySelection(viewport, document.getSelection()) : null,
      );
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
      pointerActive = true;
      releaseXRef.current = null;
      setPicked(null);
    };
    const onPointerUp = (event: PointerEvent) => {
      if (!pointerActive) {
        return;
      }
      pointerActive = false;
      releaseXRef.current =
        event.pointerType === "mouse" ? event.clientX : null;
      // After the browser settles a double or triple click's selection.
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
      window.clearTimeout(timer);
      timer = window.setTimeout(evaluate, 150);
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.isComposing) {
        return;
      }
      setPicked(null);
      if (useSelectionQuotes.getState().editing) {
        event.stopPropagation();
        closeRef.current();
      }
    };
    document.addEventListener("pointerdown", onPointerDown, true);
    document.addEventListener("pointerup", onPointerUp, true);
    document.addEventListener("selectionchange", onSelectionChange);
    // Keyboard focus leaving the form keeps the comment too, before a Send it may reach.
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

  // For the document listeners, which outlive renders.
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

  useEffect(() => {
    const key = Symbol(threadKey);
    highlightRanges.set(key, editingRange ? [editingRange] : []);
    paintQuoteHighlights();
    return () => {
      highlightRanges.delete(key);
      paintQuoteHighlights();
    };
  }, [editingRange, threadKey]);

  // Every render: setFrame re-renders on scroll and the anchor is a live range.
  useLayoutEffect(() => {
    const el = toolbarRef.current;
    const range = picked?.range;
    const bounds = viewportRef.current?.getBoundingClientRect();
    if (!el || !range || !bounds) {
      return;
    }
    const rects = range.getClientRects();
    const first = rects[0] ?? range.getBoundingClientRect();
    const visible = isVisibleIn(range.getBoundingClientRect(), bounds);
    el.style.visibility = visible ? "visible" : "hidden";
    if (visible) {
      place(
        el,
        first,
        bounds,
        releaseXRef.current ?? first.left + first.width / 2,
      );
    }
  });

  const aui = useAui();
  const ttsEnabled = useVoiceSettingsStore((s) => s.ttsEnabled);
  // The reply's own Read aloud, so its voice routing applies; the adapter swaps in the selection.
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
    readSelectionNext(picked.text);
    try {
      aui.thread().message({ id }).speak();
    } catch {
      takeReadSelection();
    }
    setPicked(null);
  }, [aui, picked]);

  const addToChat = useCallback(() => {
    if (!picked) {
      return;
    }
    const store = useSelectionQuotes.getState();
    const id = store.add(threadKey, picked.text, picked.range);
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
            // In the scroller: marks scroll with the reply and stay under the composer.
            <div className="aui-selection-annotations pointer-events-none absolute top-0 left-0 z-20 size-0 overflow-visible">
              {quotes.map((quote, index) => {
                const range = liveQuoteRange(quote.id);
                const box = range ? markBox(range, viewport) : null;
                return box ? (
                  <Mark
                    key={quote.id}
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
                "unsloth-selection-toolbar fixed z-50 flex h-11 items-center rounded-full px-1 text-ui-15",
                SURFACE,
              )}
              style={{ left: 0, top: 0, visibility: "hidden" }}
              // Keeps the page selection alive through the click.
              onPointerDown={(event) => event.preventDefault()}
              onMouseDown={(event) => event.preventDefault()}
            >
              <button
                type="button"
                className="flex h-9 cursor-pointer items-center gap-2 whitespace-nowrap rounded-full px-3 transition-colors hover:bg-muted focus-visible:bg-muted focus-visible:outline-none dark:hover:bg-neutral-700 dark:focus-visible:bg-neutral-700"
                onClick={addToChat}
              >
                <HugeiconsIcon
                  icon={MessageAdd01Icon}
                  strokeWidth={2}
                  className="size-4.5"
                />
                {t("chatComposer.quotes.addToChat")}
              </button>
              {ttsEnabled ? (
                <>
                  <span
                    aria-hidden={true}
                    className="mx-0.5 h-5 w-px bg-border dark:bg-neutral-600"
                  />
                  <button
                    type="button"
                    aria-label={t("messageActions.readAloud")}
                    title={t("messageActions.readAloud")}
                    className="flex size-9 cursor-pointer items-center justify-center rounded-full transition-colors hover:bg-muted focus-visible:bg-muted focus-visible:outline-none dark:hover:bg-neutral-700 dark:focus-visible:bg-neutral-700"
                    onClick={readAloud}
                  >
                    <HugeiconsIcon
                      icon={ReadAloudIcon}
                      strokeWidth={1.75}
                      className="size-4.5"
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
