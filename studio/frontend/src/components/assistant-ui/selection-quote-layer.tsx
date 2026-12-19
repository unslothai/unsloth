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
const GAP = 8;
const PAD = 5;

type Picked = { text: string; range: Range };

export function pickReplySelection(
  viewport: Element,
  selection: Selection | null,
): Picked | null {
  if (!selection || selection.isCollapsed || selection.rangeCount !== 1) {
    return null;
  }
  const selected = selection.getRangeAt(0);
  // From the selected text itself: a whole-paragraph selection also reaches the start of the next
  // block, often a tool row's button, which must not decide where it ends.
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
  if (
    range.compareBoundaryPoints(Range.START_TO_START, selected) !== 0 ||
    range.compareBoundaryPoints(Range.END_TO_END, selected) !== 0
  ) {
    // Narrowed to the reply's text, so the highlight and the quoted text match what is offered.
    selection.removeAllRanges();
    selection.addRange(range);
  }
  const text = normalizeQuoteText(selection.toString());
  return text ? { text, range: range.cloneRange() } : null;
}

function isVisibleIn(rect: DOMRect, bounds: DOMRect): boolean {
  return (
    rect.bottom > bounds.top &&
    rect.top < bounds.bottom &&
    rect.width + rect.height > 0
  );
}

/** Text nodes with selected, non-blank characters, in document order. */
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

// Not range.getClientRects(): a triple-click range also reports the next block's element box.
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
  // The passage's last line: the bubble sits at its end and the form opens under it.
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
