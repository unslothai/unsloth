// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { type AnnotationLocation, publicUrl } from "@/features/chat/utils/document-annotations";
import { annotationPlace } from "@/features/chat/utils/annotation-place";
import { pickedModelTakesPictures } from "@/features/chat/utils/picture-support";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { Cancel01Icon, DragDropVerticalIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type PointerEvent as ReactPointerEvent,
  type RefObject,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import { flushSync } from "react-dom";
import {
  type DragFrame,
  type MarkAnchor,
  type SavedMark,
  addMark,
  commentOn,
  marksKey,
  marksOf,
  removeMarks,
  useAnnotateMarks,
} from "./annotate-marks";
import { type Box, CommentForm, Mark, SURFACE } from "./annotate-parts";
import { MAX_PICTURES, copyPicture, drawMarks, keepPicture, keptPicture, pictureName } from "./annotate-picture";
import {
  type Hit,
  PlaceCache,
  type Scene,
  describe,
  hitAt,
  hitIn,
  itemOf,
  locate,
  readScene,
  rectsOf,
  sameHit,
} from "./annotate-place";
import { annotateScript } from "./api";
import { screenshotPage } from "./capture";
import { type AnnotateEvent, type AnnotateRect, MAX_MARKS } from "./frame-message";
import { startNativeAnnotate } from "./native-annotate";
import { focusPanel, nativeViewBounds } from "./native-view";
import { type FrameCommand, type MarkNumber, frameRect, frameScale, onFrameAnnotate, sendFrameCommand } from "./page-frame";
import { useBrowserPrefsStore } from "./prefs-store";
import { canScreenshot } from "./screenshot-support";
import { shownAs } from "./shown-as";
import { type BrowserTab, currentEntry, useBrowserStore } from "./store";

const PAD = 5;
const DRAG_THRESHOLD = 4;
const BUBBLE = 28;
// Added to a mark's number to scroll to it (`number` in _ANNOTATE_JS).
const SCROLL_TO = 1000;
// A page still loading finds its marks late: only after this is one reported lost.
const SETTLE_MS = 1200;

/** A screenshot of the marked page when Settings asks for one; failures just skip it. */
async function annotationScreenshot(tab: BrowserTab, page: HTMLElement | null): Promise<File[]> {
  if (useBrowserPrefsStore.getState().annotationScreenshots !== "always" || !page || !canScreenshot()) return [];
  const blob = await screenshotPage(tab, page).catch(() => null);
  return blob ? [new File([blob], "Annotated page.png", { type: "image/png" })] : [];
}

const isTemporary = (tab: BrowserTab) => {
  const entry = currentEntry(tab);
  return (entry.kind === "web" && entry.temporary === true) || useChatRuntimeStore.getState().incognito;
};

type Pictures = { files: File[]; marks: Map<number, { number: number; picture: string }> };

const placeKey = (anchor: MarkAnchor) => (anchor.kind === "area" ? JSON.stringify(anchor.on) : "");

/** The pictures and pages areas were marked on, with those marks drawn on. */
async function markedPictures(
  key: string,
  file: string,
  marks: readonly { mark: SavedMark; number: number }[],
  scene: Scene | null,
): Promise<Pictures> {
  const pictures: Pictures = { files: [], marks: new Map() };
  const areas = marks.filter(({ mark }) => mark.anchor.kind === "area");
  const color = accentColor();
  for (const place of new Set(areas.map(({ mark }) => placeKey(mark.anchor)))) {
    if (pictures.files.length === MAX_PICTURES) break;
    const own = areas.filter(({ mark }) => placeKey(mark.anchor) === place);
    const first = own[0]!.mark;
    const shown = scene ? locate(scene, first.anchor, new PlaceCache()) : "away";
    const copy = (await keptPicture(key, place)) ?? (typeof shown === "object" && shown.kind === "area" ? await copyPicture(shown.surface) : null);
    const boxes = own.flatMap(({ mark, number }) => (mark.anchor.kind === "area" ? [{ number, box: mark.anchor.box }] : []));
    const drawn = copy && (await drawMarks(copy, boxes, color).catch(() => null));
    if (!drawn) continue;
    const plain = pictureName(file, first.location?.page);
    const used = pictures.files.filter(({ name }) => name === plain).length;
    const name = used ? plain.replace(/\.png$/, ` ${pictures.files.length + 1}.png`) : plain;
    pictures.files.push(new File([drawn], name, { type: "image/png" }));
    for (const { mark, number } of own) pictures.marks.set(mark.id, { number, picture: name });
  }
  return pictures;
}

type Listed = { mark: SavedMark; number: number; lost: boolean };

/** The marks on what `tab` shows, and what the bar and the list do with them. */
function useMarks(tab: BrowserTab, page: HTMLElement | null, about: { file: string; url?: string }) {
  const t = useT();
  const key = marksKey(tab) ?? "";
  const marks = useAnnotateMarks((state) => marksOf(key, state.documents));
  const [sending, setSending] = useState(false);
  const canPost = useBrowserStore((state) => state.sendAnnotations !== null);
  const remove = (ids: number[], from = key) => {
    const undo = removeMarks(from, ids);
    toast(t(ids.length === 1 ? "browser.annotate.removed" : "browser.annotate.cleared"), {
      action: { label: t("browser.annotate.undo"), onClick: undo },
    });
  };
  /** Sends what the page still has; the rest stays, listed as lost. */
  const send = async (lost: (mark: SavedMark) => boolean, scene: Scene | null): Promise<SavedMark[]> => {
    const { sendAnnotations } = useBrowserStore.getState();
    const outgoing = marksOf(key)
      .map((mark, index) => ({ mark, number: index + 1 }))
      .filter(({ mark }) => !lost(mark));
    // One at a time: a second click while staging would add the annotations twice.
    if (outgoing.length === 0 || !sendAnnotations || sending) return [];
    setSending(true);
    try {
      const seen = pickedModelTakesPictures();
      const pictures = seen ? await markedPictures(key, about.file, outgoing, scene) : { files: [], marks: new Map<number, never>() };
      const files = [...pictures.files, ...(seen ? await annotationScreenshot(tab, page) : [])];
      const items = outgoing.map(({ mark: { id, quote, request, location } }) => ({
        quote,
        request,
        ...(location && { location }),
        ...pictures.marks.get(id),
      }));
      if (!(await sendAnnotations({ ...about, items }, files))) return [];
      const sent = outgoing.map(({ mark }) => mark);
      removeMarks(key, sent.map(({ id }) => id));
      return sent;
    } finally {
      setSending(false);
    }
  };
  return { key, marks, remove, send, sending, canPost };
}

/** Escape while focus is in the panel, but not in one of its own text boxes or mid-composition. */
function useEscape(page: HTMLElement | null, onEscape: () => void) {
  const latest = useRef(onEscape);
  latest.current = onEscape;
  useEffect(() => {
    const panel = page?.closest<HTMLElement>('[data-slot="browser-panel"]');
    if (!panel) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented || event.isComposing || event.keyCode === 229) return;
      const target = event.target as Element;
      if (target.matches("input, textarea, [contenteditable]") && !target.closest("[data-annotate-ui]")) return;
      event.preventDefault();
      event.stopPropagation();
      latest.current();
    };
    panel.addEventListener("keydown", onKeyDown);
    return () => panel.removeEventListener("keydown", onKeyDown);
  }, [page]);
}

/** Focus for the layer: in the open comment, else on the layer itself, so Escape and Tab carry on from there. */
function useLayerFocus(layerRef: RefObject<HTMLDivElement | null>, inputRef: RefObject<HTMLInputElement | null>, commenting: object | null) {
  useLayoutEffect(() => {
    if (commenting) {
      inputRef.current?.focus();
      return;
    }
    // Never out of the chat box: marks can come back on screen while someone types there.
    const { activeElement } = document;
    const panel = layerRef.current?.closest('[data-slot="browser-panel"]');
    if (activeElement === document.body || panel?.contains(activeElement)) layerRef.current?.focus({ preventScroll: true });
  }, [commenting, inputRef, layerRef]);
}

/** True once marks have had time to be found. */
function useSettled(restart: unknown): boolean {
  const [settled, setSettled] = useState<unknown>(null);
  useEffect(() => {
    const timer = window.setTimeout(() => setSettled({ restart }), SETTLE_MS);
    return () => window.clearTimeout(timer);
  }, [restart]);
  return settled !== null && (settled as { restart: unknown }).restart === restart;
}

function unionOf(rects: readonly DOMRect[]): DOMRect | null {
  let left = Number.POSITIVE_INFINITY;
  let top = Number.POSITIVE_INFINITY;
  let right = Number.NEGATIVE_INFINITY;
  let bottom = Number.NEGATIVE_INFINITY;
  for (const rect of rects) {
    // A range whose nodes left the page (a virtualized page scrolled away) measures empty.
    if (rect.width === 0 && rect.height === 0) continue;
    left = Math.min(left, rect.left);
    top = Math.min(top, rect.top);
    right = Math.max(right, rect.right);
    bottom = Math.max(bottom, rect.bottom);
  }
  return Number.isFinite(left) ? new DOMRect(left, top, right - left, bottom - top) : null;
}

/** An area is drawn as it was dragged; text and cells get room around them. */
const padOf = (hit: Hit) => (hit.kind === "area" ? 0 : hit.kind === "text" ? PAD : 2);

function boxOf(hit: Hit, origin: DOMRect): Box | null {
  const content = unionOf(rectsOf(hit));
  if (!content) return null;
  const pad = padOf(hit);
  return {
    left: content.left - origin.left - pad,
    top: content.top - origin.top - pad,
    // Past the end of a line, so its number covers no code.
    width: content.width + pad * 2 + (hit.kind === "lines" ? 16 : 0),
    height: content.height + pad * 2,
  };
}

/** Effective CSS zoom of an element. */
function cssZoomOf(element: Element | null): number {
  if (!element) return 1;
  // Typed as always present, but older engines lack it.
  const reported: unknown = element.currentCSSZoom;
  if (typeof reported === "number") return reported;
  // Older engines: multiply each ancestor's own zoom.
  let zoom = 1;
  for (let el: Element | null = element; el; el = el.parentElement) {
    zoom *= Number.parseFloat(getComputedStyle(el).zoom) || 1;
  }
  return zoom;
}

/** Effective CSS zoom at the content. */
function zoomAt(ranges: Range[]): number {
  const range = ranges[0];
  if (!range) return 1;
  const node = range.startContainer;
  // A selected node (an image) can carry its own zoom; its range starts at the parent.
  const selected = node.childNodes[range.startOffset];
  const element =
    selected instanceof Element && range.endContainer === node && range.endOffset === range.startOffset + 1
      ? selected
      : node instanceof Element
        ? node
        : node.parentElement;
  return cssZoomOf(element);
}

/** A drag's box if any, else the box around the content. */
function markBoxOf(hit: Hit, frame: DragFrame | undefined, origin: DOMRect): Box | null {
  const content = boxOf(hit, origin);
  if (!content || !frame || hit.kind !== "text") return content;
  // Scale by the zoom and page width change since the drag, as the content did.
  const item = hit.ranges[0] && frame.item ? itemOf(hit.ranges[0].startContainer) : null;
  const k = (zoomAt(hit.ranges) / frame.zoom) * (item && frame.item ? item.offsetWidth / frame.item : 1);
  return {
    left: content.left + PAD + frame.left * k,
    top: content.top + PAD + frame.top * k,
    width: frame.width * k,
    height: frame.height * k,
  };
}

/** Keeps a drag's box as drawn, not shrunk to its text. */
function dragFrame(hit: Hit, area: DOMRect): DragFrame | undefined {
  const content = hit.kind === "text" ? unionOf(rectsOf(hit)) : null;
  if (hit.kind !== "text" || !content) return undefined;
  return {
    left: area.left - content.left,
    top: area.top - content.top,
    width: area.width,
    height: area.height,
    zoom: zoomAt(hit.ranges),
    item: itemOf(hit.ranges[0]!.startContainer)?.offsetWidth,
  };
}

type Draft = {
  /** Null for a mark not saved yet. */
  id: number | null;
  tab: BrowserTab;
  mark: Omit<SavedMark, "id" | "request">;
};

/** Request edits on a file or an Unsloth page: click marks a line, cell or block, drag marks a range or an area; Send posts all as one message. */
export function AnnotateLayer({ tab, page, fileName, url }: { tab: BrowserTab; page: HTMLElement; fileName: string; url?: string }) {
  const t = useT();
  const layerRef = useRef<HTMLDivElement | null>(null);
  const cursorRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const lastHoverBox = useRef<Box | null>(null);
  const [cache] = useState(() => new PlaceCache());
  const [area, setArea] = useState<Box | null>(null);
  const [hover, setHover] = useState<Hit | null>(null);
  const [pending, setPending] = useState<Draft | null>(null);
  const [draft, setDraft] = useState("");
  const [listOpen, setListOpen] = useState(false);
  const [, setFrame] = useState(0);
  const { key, marks, remove, send, sending, canPost } = useMarks(tab, page, { file: fileName, url });
  const { kind, view, paper = false } = shownAs(tab, useBrowserStore((state) => state.fileViews[tab.id]?.mode));
  const readRef = useRef(() => readScene(page, kind, view));
  readRef.current = () => readScene(page, kind, view);
  const settled = useSettled(view);
  const { zoom } = tab;

  const exit = () => useBrowserStore.getState().setAnnotating(null);

  const close = () => {
    setPending(null);
    setDraft("");
  };
  const save = () => {
    if (!pending) return;
    const request = draft.trim();
    if (pending.id === null) {
      if (request) addMark(pending.tab, { ...pending.mark, request }, isTemporary(pending.tab));
    } else if (request) commentOn(marksKey(pending.tab) ?? key, pending.id, request);
    else remove([pending.id], marksKey(pending.tab) ?? key);
    close();
  };
  const saveRef = useRef(save);
  saveRef.current = save;
  // Leaving the tab or the view keeps a comment being written.
  useEffect(() => () => saveRef.current(), []);

  const sendAll = async () => {
    save();
    const scene = readRef.current();
    const sent = await send((mark) => locate(scene, mark.anchor, cache) === "missing", scene);
    if (sent.length > 0) exit();
  };

  const open = (mark: SavedMark) => {
    saveRef.current();
    setListOpen(false);
    setPending({ id: mark.id, tab, mark });
    setDraft(mark.request);
    const scene = readRef.current();
    bringIntoView(scene, mark.anchor, () => readRef.current(), cache, tab);
  };

  useEffect(() => {
    let frame = 0;
    let settle = 0;
    const redraw = () => {
      layerRef.current?.setAttribute("data-scrolling", "");
      window.clearTimeout(settle);
      settle = window.setTimeout(() => layerRef.current?.removeAttribute("data-scrolling"), 150);
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => setFrame((value) => value + 1));
    };
    // A zoom that transitions settles when it ends; an instant one is redrawn by the [zoom] effect below.
    const zoomed = (event: TransitionEvent) => event.propertyName === "zoom" && redraw();
    page.addEventListener("scroll", redraw, { capture: true, passive: true });
    page.addEventListener("transitionend", zoomed, true);
    const resize = new ResizeObserver(redraw);
    resize.observe(page);
    // A remounted page renders its text later; marks are found again then.
    const added = new MutationObserver((records) => {
      if (!records.some((record) => record.addedNodes.length && !layerRef.current?.contains(record.target))) return;
      cache.changed();
      redraw();
    });
    added.observe(page, { childList: true, subtree: true });
    return () => {
      cancelAnimationFrame(frame);
      window.clearTimeout(settle);
      page.removeEventListener("scroll", redraw, { capture: true });
      page.removeEventListener("transitionend", zoomed, true);
      resize.disconnect();
      added.disconnect();
    };
  }, [page, cache]);

  // A zoom resizes the content after this render measured it, and fires no scroll or resize.
  useEffect(() => {
    const frame = requestAnimationFrame(() => setFrame((value) => value + 1));
    return () => cancelAnimationFrame(frame);
  }, [zoom]);

  const begin = (scene: Scene, hit: Hit, drawn?: DOMRect) => {
    const { anchor, quote, location, surface } = describe(scene, hit);
    if (!quote && hit.kind === "text") return;
    if (drawn && anchor.kind === "text") anchor.frame = dragFrame(hit, drawn);
    cache.remember(anchor, hit);
    if (surface) keepPicture(key, placeKey(anchor), copyPicture(surface));
    const image = surface instanceof HTMLImageElement;
    const alt = image && surface.alt !== fileName ? surface.alt : "";
    const name = surface ? alt || t(image ? "browser.annotate.imageQuote" : "browser.annotate.areaQuote") : quote;
    setPending({ id: null, tab, mark: { quote: name, anchor, ...(location && { location }) } });
    setDraft("");
  };
  const beginRef = useRef(begin);
  beginRef.current = begin;

  // Capture phase, so the page's own links and click handlers never see a marking press.
  useEffect(() => {
    const ownUi = (target: EventTarget | null) =>
      target instanceof Element && target.closest("[data-annotate-ui]");
    let press: { x: number; y: number; dragging: boolean } | null = null;
    const moveBubble = (event: PointerEvent | null) => {
      const bubble = cursorRef.current;
      const layer = layerRef.current;
      if (!bubble || !layer) return;
      if (!event || ownUi(event.target)) {
        bubble.dataset.shown = "false";
        return;
      }
      const origin = layer.getBoundingClientRect();
      bubble.style.transform = `translate(${event.clientX - origin.left}px, ${event.clientY - origin.top - BUBBLE}px)`;
      bubble.dataset.shown = "true";
    };
    const areaFrom = (event: PointerEvent): DOMRect | null => {
      if (!press) return null;
      return new DOMRect(
        Math.min(press.x, event.clientX),
        Math.min(press.y, event.clientY),
        Math.abs(event.clientX - press.x),
        Math.abs(event.clientY - press.y),
      );
    };
    const onDown = (event: PointerEvent) => {
      if (event.button !== 0 || ownUi(event.target)) return;
      event.preventDefault();
      setListOpen(false);
      press = { x: event.clientX, y: event.clientY, dragging: false };
    };
    const handleMove = (event: PointerEvent) => {
      moveBubble(event);
      if (press) {
        if (!press.dragging && Math.hypot(event.clientX - press.x, event.clientY - press.y) < DRAG_THRESHOLD) return;
        press.dragging = true;
        const rect = areaFrom(event);
        const origin = layerRef.current?.getBoundingClientRect();
        if (rect && origin) {
          setHover(null);
          setArea({
            left: rect.left - origin.left,
            top: rect.top - origin.top,
            width: rect.width,
            height: rect.height,
          });
        }
        return;
      }
      if (ownUi(event.target) || !(event.target instanceof Element)) return;
      const next = hitAt(readRef.current(), event.target, event.clientY);
      setHover((current) => (sameHit(current, next) ? current : next));
    };
    let moveFrame = 0;
    let lastMove: PointerEvent | null = null;
    const onMove = (event: PointerEvent) => {
      lastMove = event;
      if (moveFrame) return;
      moveFrame = requestAnimationFrame(() => {
        moveFrame = 0;
        const latest = lastMove;
        lastMove = null;
        if (latest) handleMove(latest);
      });
    };
    const cancelMove = () => {
      cancelAnimationFrame(moveFrame);
      moveFrame = 0;
      lastMove = null;
    };
    const onUp = (event: PointerEvent) => {
      cancelMove();
      if (!press) return;
      const { dragging } = press;
      const rect = areaFrom(event);
      press = null;
      setArea(null);
      saveRef.current();
      const scene = readRef.current();
      const onPage = event.target instanceof Element && !ownUi(event.target);
      const hit =
        dragging && rect ? hitIn(scene, rect) : onPage ? hitAt(scene, event.target as Element, event.clientY) : null;
      if (hit) beginRef.current(scene, hit, dragging && rect ? rect : undefined);
    };
    const onLeave = () => {
      cancelMove();
      setHover(null);
      moveBubble(null);
    };
    const onClick = (event: MouseEvent) => {
      if (ownUi(event.target)) return;
      event.preventDefault();
      event.stopPropagation();
    };
    page.classList.add("browser-annotating");
    page.addEventListener("pointerdown", onDown, true);
    page.addEventListener("pointermove", onMove, true);
    window.addEventListener("pointerup", onUp, true);
    page.addEventListener("pointerleave", onLeave);
    page.addEventListener("click", onClick, true);
    return () => {
      cancelMove();
      page.classList.remove("browser-annotating");
      page.removeEventListener("pointerdown", onDown, true);
      page.removeEventListener("pointermove", onMove, true);
      window.removeEventListener("pointerup", onUp, true);
      page.removeEventListener("pointerleave", onLeave);
      page.removeEventListener("click", onClick, true);
    };
  }, [page]);

  useEscape(page, () => {
    if (pending) close();
    else if (listOpen) setListOpen(false);
    else exit();
  });
  useLayerFocus(layerRef, inputRef, pending);

  const origin = layerRef.current?.getBoundingClientRect() ?? new DOMRect();
  const hoverBox = hover ? boxOf(hover, origin) : null;
  if (hoverBox) lastHoverBox.current = hoverBox;
  const shownHover = hoverBox ?? lastHoverBox.current;
  const scene = marks.length > 0 || pending ? readScene(page, kind, view) : null;
  const drawn = (anchor: MarkAnchor) => {
    const hit = scene ? locate(scene, anchor, cache) : "away";
    const box = typeof hit === "string" ? null : markBoxOf(hit, anchor.kind === "text" ? anchor.frame : undefined, origin);
    return { box, lost: hit === "missing" };
  };
  const placed = marks.map((mark, index) => ({ mark, number: index + 1, ...drawn(mark.anchor) }));
  const pendingBox = pending && (drawn(pending.mark.anchor).box ?? (pending.id === null ? null : offscreenBox(origin)));
  // A first comment still being typed can go too: Send commits it.
  const typed = pending?.id === null && draft.trim() !== "";
  const listed = placed.map(({ mark, number, lost }) => ({ mark, number, lost: lost && settled }));

  return (
    <div
      ref={layerRef}
      tabIndex={-1}
      className="group/annotate pointer-events-none absolute inset-0 z-10 overflow-hidden outline-none"
    >
      {shownHover ? (
        <div
          className={cn(
            "absolute rounded-md border-[1.5px] border-wash-70 transition-[left,top,width,height,opacity] duration-150 ease-out group-data-[scrolling]/annotate:transition-none motion-reduce:transition-none",
            paper && "dark:border-primary",
            hoverBox && !area ? "opacity-100" : "opacity-0",
          )}
          style={shownHover}
        />
      ) : null}
      {area ? (
        <div
          className={cn(
            "absolute rounded-md border-[1.5px] border-dashed border-wash-70 bg-wash-5",
            paper && "dark:border-primary dark:bg-primary/10",
          )}
          style={area}
        />
      ) : null}
      {placed.map(({ mark, number, box }) =>
        box && mark.id !== pending?.id ? (
          <Mark key={mark.id} box={box} edge={origin.width} onPaper={paper} number={number} onOpen={() => open(mark)} label={markLabel(mark, number, t)} />
        ) : null,
      )}
      {pending && pendingBox ? (
        <>
          {drawn(pending.mark.anchor).box ? (
            <Mark box={pendingBox} edge={origin.width} onPaper={paper} label={draft} number={markNumber(marks, pending.id)} />
          ) : null}
          <CommentForm inputRef={inputRef} box={pendingBox} layer={origin} draft={draft} onDraft={setDraft} onSave={save} />
        </>
      ) : null}
      {marks.length > 0 || typed ? (
        <AnnotateBar
          count={marks.length + (typed ? 1 : 0)}
          listed={listed}
          listOpen={listOpen}
          onListOpen={setListOpen}
          onOpen={open}
          onRemove={(ids) => {
            if (pending) close();
            remove(ids);
          }}
          sendDisabled={!canPost || sending || (!typed && placed.every(({ lost }) => lost))}
          onSend={() => void sendAll()}
        />
      ) : null}
      <div ref={cursorRef} aria-hidden={true} data-shown="false" className={CURSOR} />
    </div>
  );
}

/** A spot above the bar for the comment of a mark that isn't on screen. */
const offscreenBox = (layer: { width: number; height: number }): Box => ({
  left: Math.max(12, layer.width / 2 - 224),
  top: layer.height - 144,
  width: Math.min(448, layer.width - 24),
  height: 0,
});

const markLabel = ({ location, request }: SavedMark, number: number, t: ReturnType<typeof useT>) =>
  [number, annotationPlace(location, t), request].filter(Boolean).join(", ");

// Enough for a virtualized list to settle on the page it was sent to.
const MAX_NUDGES = 4;

/** Scrolls to a mark, first bringing back the page, slide or row it is on. */
function bringIntoView(scene: Scene, anchor: MarkAnchor, read: () => Scene, cache: PlaceCache, tab: BrowserTab, tries = 0): void {
  const hit = locate(scene, anchor, cache);
  const content = typeof hit === "string" ? null : unionOf(rectsOf(hit));
  if (typeof hit !== "string" && content) {
    const scroller = scrollerOf(hit);
    const view = scroller?.getBoundingClientRect();
    if (!scroller || !view || (content.top >= view.top + ROOM && content.bottom <= view.bottom - ROOM)) return;
    scroller.scrollBy({ top: content.top - view.top - Math.max(ROOM, (view.height - content.height) / 3) });
    return;
  }
  if (hit !== "away" || tries === MAX_NUDGES || !nudge(scene, anchor, tab)) return;
  requestAnimationFrame(() => requestAnimationFrame(() => bringIntoView(read(), anchor, read, cache, tab, tries + 1)));
}

const ROOM = 56;

function scrollerOf(hit: Hit): Element | null {
  const node =
    hit.kind === "text" ? hit.ranges[0]?.startContainer : hit.kind === "lines" ? hit.view.range(hit.first, hit.first).startContainer : hit.kind === "cells" ? hit.cells[0] : hit.surface;
  for (let element = node instanceof Element ? node : (node?.parentElement ?? null); element; element = element.parentElement) {
    if (element.scrollHeight > element.clientHeight && /auto|scroll/.test(getComputedStyle(element).overflowY)) return element;
  }
  return null;
}

/** Scrolls a virtualized document towards a mark by what it shows now: its pages and rows are much alike. */
function nudge({ root, kind }: Scene, anchor: MarkAnchor, tab: BrowserTab): boolean {
  const row = anchor.kind === "cells" ? anchor.rows?.[0] : undefined;
  if (row !== undefined) {
    const shown = [...root.querySelectorAll<HTMLTableRowElement>("tbody tr")].find((candidate) => Number(candidate.cells[0]?.textContent) > 0);
    const scroller = shown?.closest(".overflow-auto");
    if (!shown || !scroller) return false;
    scroller.scrollBy({ top: (row - Number(shown.cells[0]!.textContent)) * shown.getBoundingClientRect().height });
    return true;
  }
  const item = anchor.kind === "area" ? anchor.on.item : anchor.kind === "text" ? (anchor.places[0]?.item ?? "") : "";
  if (item === "") return false;
  if (kind === "pdf") {
    useBrowserStore.getState().setFileView(tab.id, { pageTarget: { page: Number(item) + 1 } });
    if (currentEntry(tab).kind === "file") return true;
  }
  const page = [...root.querySelectorAll<HTMLElement>("[data-index]")].at(0);
  const scroller = page?.closest(".overflow-auto");
  if (!page || !scroller) return false;
  const from = page.getBoundingClientRect();
  scroller.scrollBy({ top: from.top - scroller.getBoundingClientRect().top + (Number(item) - Number(page.dataset.index)) * from.height });
  return true;
}

const CURSOR =
  "absolute top-0 left-0 size-7 rounded-full rounded-bl-[4px] bg-primary shadow-md ring-2 ring-background transition-[opacity,scale] duration-100 data-[shown=false]:scale-50 data-[shown=false]:opacity-0 motion-reduce:transition-none";

function markNumber(marks: readonly SavedMark[], id: number | null): number {
  const index = id === null ? -1 : marks.findIndex((mark) => mark.id === id);
  return index === -1 ? marks.length + 1 : index + 1;
}

/** Every mark by number, for the ones off screen, lost, or drawn in a page the keyboard can't reach. */
function MarkList({ listed, onOpen, onRemove }: { listed: readonly Listed[]; onOpen: (mark: SavedMark) => void; onRemove: (ids: number[]) => void }) {
  const t = useT();
  const listRef = useRef<HTMLUListElement | null>(null);
  useEffect(() => listRef.current?.querySelector("button")?.focus({ preventScroll: true }), []);
  return (
    <ul
      ref={listRef}
      data-native-cover=""
      className={cn("max-h-64 overflow-y-auto rounded-2xl p-1.5 text-ui-13 animate-in fade-in-0 duration-150", SURFACE)}
    >
      {listed.map(({ mark, number, lost }) => (
        <li key={mark.id} className="group/mark flex items-center gap-1 rounded-xl transition-colors hover:bg-muted dark:hover:bg-neutral-700">
          <button
            type="button"
            onClick={() => onOpen(mark)}
            className="flex min-w-0 flex-1 cursor-pointer items-start gap-2.5 rounded-xl px-2 py-1.5 text-left outline-none focus-visible:ring-2 focus-visible:ring-ring"
          >
            <span className="mt-0.5 flex size-5 shrink-0 items-center justify-center rounded-full bg-primary text-ui-11 font-semibold tabular-nums text-primary-foreground">
              {number}
            </span>
            <span className="flex min-w-0 flex-col">
              <span className="truncate">{mark.request}</span>
              <span className={cn("truncate text-ui-12 text-muted-foreground dark:text-neutral-400", lost && "text-amber-700 dark:text-amber-400")}>
                {lost ? t("browser.annotate.lost") : (annotationPlace(mark.location, t) ?? mark.quote)}
              </span>
            </span>
          </button>
          <button
            type="button"
            aria-label={t("browser.annotate.remove")}
            title={t("browser.annotate.remove")}
            onClick={() => onRemove([mark.id])}
            className="mr-1 flex size-7 shrink-0 cursor-pointer items-center justify-center rounded-full text-muted-foreground outline-none transition-colors hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring dark:text-neutral-400 dark:hover:text-white"
          >
            <HugeiconsIcon icon={Cancel01Icon} strokeWidth={2} className="size-3.5" />
          </button>
        </li>
      ))}
    </ul>
  );
}

function AnnotateBar({
  count,
  listed,
  listOpen,
  onListOpen,
  onOpen,
  onRemove,
  sendDisabled,
  onSend,
  besidePage = false,
}: {
  /** With a comment still being typed. */
  count: number;
  listed: readonly Listed[];
  listOpen: boolean;
  onListOpen: (open: boolean) => void;
  onOpen: (mark: SavedMark) => void;
  onRemove: (ids: number[]) => void;
  sendDisabled: boolean;
  onSend: () => void;
  /** Over a native view: the page ends above the bar, so it only slides sideways. */
  besidePage?: boolean;
}) {
  const t = useT();
  const [offset, setOffset] = useState({ x: 0, y: 0 });
  const barRef = useRef<HTMLDivElement | null>(null);
  const countRef = useRef<HTMLButtonElement | null>(null);
  const drag = useRef<{ x: number; y: number; id: number } | null>(null);
  // Captured, so the drag keeps going over a web page's frame.
  const startDrag = (event: ReactPointerEvent<HTMLButtonElement>) => {
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = { x: event.clientX - offset.x, y: event.clientY - offset.y, id: event.pointerId };
  };
  const moveDrag = (event: ReactPointerEvent<HTMLButtonElement>) => {
    const start = drag.current;
    const bar = barRef.current;
    const layer = bar?.parentElement;
    if (!start || start.id !== event.pointerId || !bar || !layer) return;
    const bounds = layer.getBoundingClientRect();
    const width = bar.offsetWidth;
    const height = bar.offsetHeight;
    const maxX = Math.max(0, (bounds.width - width) / 2 - 8);
    const minY = -(bounds.height - height - 20 - 8);
    setOffset({
      x: Math.min(maxX, Math.max(-maxX, event.clientX - start.x)),
      y: besidePage ? 0 : Math.min(12, Math.max(minY, event.clientY - start.y)),
    });
  };
  const endDrag = (event: ReactPointerEvent<HTMLButtonElement>) => {
    if (drag.current?.id === event.pointerId) drag.current = null;
  };
  const lost = listed.filter((entry) => entry.lost).length;
  const shown = listOpen && listed.length > 0;
  const layer = barRef.current?.parentElement?.getBoundingClientRect();
  // The list opens where there is room for it, and stays centred as the bar is moved.
  const above = !layer || offset.y > -layer.height / 2;
  const wasShown = useRef(shown);
  useEffect(() => {
    const left = wasShown.current && !shown;
    wasShown.current = shown;
    if (left && document.activeElement === document.body) countRef.current?.focus({ preventScroll: true });
  }, [shown]);
  return (
    <div
      ref={barRef}
      data-annotate-ui=""
      data-annotate-chrome=""
      data-native-inset={besidePage ? "" : undefined}
      className={cn(
        "pointer-events-auto absolute bottom-5 left-1/2 flex h-12 items-center gap-1 rounded-full pr-1.5 pl-2.5 text-ui-15",
        SURFACE,
      )}
      style={{
        transform: `translate(calc(-50% + ${offset.x}px), ${offset.y}px)`,
      }}
    >
      {shown ? (
        <div
          className={cn("absolute left-1/2", above ? "bottom-full mb-2" : "top-full mt-2")}
          style={{
            width: `min(20rem, ${Math.max(200, (layer?.width ?? 344) - 24)}px)`,
            transform: `translateX(calc(-50% - ${offset.x}px))`,
          }}
        >
          <MarkList listed={listed} onOpen={onOpen} onRemove={onRemove} />
        </div>
      ) : null}
      <button
        type="button"
        tabIndex={-1}
        aria-label={t("browser.annotate.move")}
        onPointerDown={startDrag}
        onPointerMove={moveDrag}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
        className="flex h-9 w-7 cursor-grab touch-none items-center justify-center text-muted-foreground active:cursor-grabbing dark:text-neutral-400"
      >
        <HugeiconsIcon icon={DragDropVerticalIcon} strokeWidth={2} className="size-4.5" />
      </button>
      <button
        ref={countRef}
        type="button"
        aria-expanded={shown}
        disabled={listed.length === 0}
        onClick={() => onListOpen(!shown)}
        className="flex h-9 cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-full px-3 outline-none transition-colors hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-default disabled:hover:bg-transparent dark:hover:bg-neutral-700"
      >
        {t(count === 1 ? "browser.annotate.countOne" : "browser.annotate.countMany", { count })}
        {lost > 0 ? (
          <span role="img" aria-label={t("browser.annotate.lost")} title={t("browser.annotate.lost")} className="size-2 rounded-full bg-amber-500" />
        ) : null}
      </button>
      <span aria-hidden={true} className="h-5 w-px bg-border dark:bg-neutral-600" />
      {listed.length > 0 ? (
        <button
          type="button"
          onClick={() => onRemove(listed.map(({ mark }) => mark.id))}
          className="h-9 cursor-pointer whitespace-nowrap rounded-full px-3 outline-none transition-colors hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring dark:hover:bg-neutral-700"
        >
          {t("browser.annotate.clear")}
        </button>
      ) : null}
      <button
        type="button"
        onClick={onSend}
        disabled={sendDisabled}
        className="cursor-pointer whitespace-nowrap rounded-full bg-action px-3 py-2 font-medium text-background outline-none transition-opacity hover:opacity-90 focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-default disabled:opacity-50"
      >
        {t("browser.annotate.send")}
      </button>
    </div>
  );
}

function accentColor(): string {
  const probe = document.createElement("span");
  probe.style.color = "var(--primary)";
  document.body.append(probe);
  const value = getComputedStyle(probe).color;
  probe.remove();
  // Computed colours can come back as oklch(); a canvas reads any of them out as RGB.
  const context = document.createElement("canvas").getContext("2d");
  if (!context) return value;
  context.fillStyle = value;
  context.fillRect(0, 0, 1, 1);
  const [r, g, b] = context.getImageData(0, 0, 1, 1).data;
  return `rgb(${r}, ${g}, ${b})`;
}

type WebDraft = {
  /** Null for a mark not saved yet. */
  id: number | null;
  /** The mark's id on the page. */
  webId: number;
  tab: BrowserTab;
  mark: Omit<SavedMark, "id" | "request">;
};

const webIdOf = ({ anchor }: Pick<SavedMark, "anchor">) => (anchor.kind === "web" ? anchor.id : null);

/** Ask about a web page: the page's own script tracks the pointer and draws marks (`annotation` in routes/browser.py); this layer holds the comments and the bar.
 *  Framed pages are driven through their shell, native views through `startNativeAnnotate`. */
export function WebAnnotateLayer({
  tab,
  title,
  url,
  page,
  native = false,
}: { tab: BrowserTab; title: string; url?: string; page: HTMLElement | null; native?: boolean }) {
  const t = useT();
  const tabId = tab.id;
  const layerRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  // The tab this layer annotates while mounted; a code fetch finishing after it left sends nothing.
  const liveTab = useRef<string | null>(null);
  const [rects, setRects] = useState<ReadonlyMap<number, AnnotateRect | null>>(new Map());
  const [lostIds, setLostIds] = useState<ReadonlySet<number>>(new Set());
  const [loads, setLoads] = useState(0);
  const [reported, setReported] = useState(false);
  const [pending, setPending] = useState<WebDraft | null>(null);
  const [draft, setDraft] = useState("");
  const [listOpen, setListOpen] = useState(false);
  const [, setLayout] = useState(0);
  const { zoom } = tab;
  const { key, marks, remove, send, sending, canPost } = useMarks(tab, page, { file: title || (url && publicUrl(url)) || "", url });
  const settled = useSettled(loads);
  const nativeSend = useRef<((command: FrameCommand) => void) | null>(null);

  const exit = () => useBrowserStore.getState().setAnnotating(null);
  const command = (next: FrameCommand) =>
    native ? nativeSend.current?.(next) : sendFrameCommand(tabId, next);
  const forget = (id: number) => command({ command: "annotateForget", id });
  const numbered = (): MarkNumber[] =>
    marks.flatMap(({ anchor }, index): MarkNumber[] => (anchor.kind === "web" ? [[anchor.id, index + 1, anchor.saved]] : []));
  // The page gets the annotate code only now (each document once; repeats are ignored there).
  const start = () =>
    void annotateScript().then(
      (code) => {
        if (liveTab.current !== tabId) return;
        const numbers = numberedRef.current();
        command({ command: "annotateInstall", code, numbers });
        command({ command: "annotate", on: true, color: accentColor() });
        command({ command: "annotateNumbers", numbers });
      },
      () => liveTab.current === tabId && exit(),
    );
  const numberedRef = useRef(numbered);
  numberedRef.current = numbered;

  const close = () => {
    setPending(null);
    setDraft("");
  };
  const save = () => {
    if (!pending) return;
    const request = draft.trim();
    if (pending.id === null) {
      if (request) addMark(pending.tab, { ...pending.mark, request }, isTemporary(pending.tab));
    } else if (request) commentOn(marksKey(pending.tab) ?? key, pending.id, request);
    else remove([pending.id], marksKey(pending.tab) ?? key);
    close();
  };
  const saveRef = useRef(save);
  saveRef.current = save;
  useEffect(() => () => saveRef.current(), []);

  // Not found since the page loaded, or not even known to it.
  const isLost = (mark: SavedMark) => {
    const id = webIdOf(mark);
    return id !== null && (lostIds.has(id) || (reported && settled && !rects.has(id)));
  };
  const sendAll = async () => {
    // Keep the open comment and close its form, so a native view shows again for the screenshot.
    save();
    setListOpen(false);
    const sent = await send(isLost, null);
    if (sent.length === 0) return;
    for (const mark of sent) forget(webIdOf(mark) ?? 0);
    exit();
  };

  // A press in a native view keeps key focus there: move it back to the comment.
  const takeKeys = () => {
    if (native) void focusPanel(tabId).then(() => inputRef.current?.focus());
  };

  const open = (mark: SavedMark, scroll = false) => {
    saveRef.current();
    setListOpen(false);
    setPending({ id: mark.id, webId: webIdOf(mark) ?? 0, tab, mark });
    setDraft(mark.request);
    const id = webIdOf(mark);
    if (scroll && id !== null) command({ command: "annotateNumbers", numbers: [[id, SCROLL_TO + markNumber(marks, mark.id)]] });
    takeKeys();
  };

  const mark = (event: Extract<AnnotateEvent, { kind: "mark" }>) => {
    const quote =
      event.quote ||
      (event.image
        ? event.alt || t("browser.annotate.imageQuote")
        : event.area
          ? t("browser.annotate.areaQuote")
          : "");
    // The page can post marks itself: cap both counts, as it can also empty its rects report.
    const full = !rects.has(event.id) && (rects.size >= MAX_MARKS || marks.length >= MAX_MARKS);
    if (!quote || full || marks.some((known) => webIdOf(known) === event.id)) {
      forget(event.id);
      return;
    }
    const { element, box } = event;
    const location: AnnotationLocation | undefined = element && { element, ...(box && { box }) };
    setRects((current) => new Map(current).set(event.id, event.rect));
    setPending({
      id: null,
      webId: event.id,
      tab,
      mark: { quote, anchor: { kind: "web", id: event.id, saved: event.anchor ?? null }, ...(location && { location }) },
    });
    setDraft("");
    takeKeys();
  };

  // Read on each report, so one always sees this render's state.
  const handle = (event: AnnotateEvent) => {
    switch (event.kind) {
      case "ready":
        // New document (a native view navigated in place): what is marked on it is found again there.
        save();
        setRects(new Map());
        setLostIds(new Set());
        setReported(false);
        setLoads((count) => count + 1);
        start();
        break;
      case "up":
        setListOpen(false);
        save();
        break;
      case "escape":
        stepBack();
        break;
      case "open": {
        const known = marks.find((entry) => webIdOf(entry) === event.id);
        if (known) open(known);
        break;
      }
      case "mark":
        mark(event);
        break;
      case "rects":
        setReported(true);
        setRects(new Map(event.rects.map(([id, rect]) => [id, rect])));
        setLostIds(new Set(event.rects.flatMap(([id, , lost]) => (lost ? [id] : []))));
        break;
    }
  };
  const handleRef = useRef(handle);
  handleRef.current = handle;
  const startRef = useRef(start);
  startRef.current = start;

  useEffect(() => {
    const listener = (event: AnnotateEvent) => handleRef.current(event);
    let stop: () => void;
    if (native) {
      // One poll can carry several reports: render between them so each sees the last one's state.
      const channel = startNativeAnnotate(tabId, (event) => flushSync(() => listener(event)));
      nativeSend.current = channel.send;
      stop = () => {
        nativeSend.current = null;
        channel.stop();
      };
    } else {
      const unlisten = onFrameAnnotate(tabId, listener);
      stop = () => {
        unlisten();
        sendFrameCommand(tabId, { command: "annotate", on: false });
      };
    }
    liveTab.current = tabId;
    // Now, for a page already loaded; a page still loading asks with "ready".
    startRef.current();
    return () => {
      liveTab.current = null;
      stop();
    };
  }, [tabId, native]);

  useEffect(() => {
    const layer = layerRef.current;
    if (!layer) return;
    const observer = new ResizeObserver(() => setLayout((value) => value + 1));
    observer.observe(layer);
    return () => observer.disconnect();
  }, []);

  const stepBack = () => {
    if (pending) close();
    else if (listOpen) setListOpen(false);
    else exit();
  };
  useEscape(page, stepBack);
  useLayerFocus(layerRef, inputRef, pending);

  // The page draws what the panel holds: marks taken out go, ones put back return.
  const drawnIds = useRef<readonly number[]>([]);
  useEffect(() => {
    const numbers = numberedRef.current();
    if (pending?.id === null) numbers.push([pending.webId, marks.length + 1]);
    const ids = numbers.map(([id]) => id);
    for (const id of drawnIds.current) if (!ids.includes(id)) forget(id);
    drawnIds.current = ids;
    command({ command: "annotateNumbers", numbers });
  }, [tabId, marks, pending]);

  const origin = layerRef.current?.getBoundingClientRect() ?? new DOMRect();
  // Native views report CSS pixels; scale by their zoom.
  const bounds = native ? nativeViewBounds(tabId) : null;
  const frame = bounds ? { left: bounds.x, top: bounds.y } : (frameRect(tabId) ?? origin);
  const scale = bounds ? zoom : frameScale(tabId);
  const rect = pending ? rects.get(pending.webId) : null;
  const pendingBox: Box | null = rect
    ? {
        left: rect.left * scale + frame.left - origin.left,
        top: rect.top * scale + frame.top - origin.top,
        width: rect.width * scale,
        height: rect.height * scale,
      }
    : pending && pending.id !== null
      ? offscreenBox(origin)
      : null;
  const typed = pending?.id === null && draft.trim() !== "";
  const covered = native && (pending !== null || listOpen);

  return (
    <div ref={layerRef} tabIndex={-1} className="pointer-events-none absolute inset-0 z-10 overflow-hidden outline-none">
      {covered ? (
        // The page is a snapshot while commenting; a press on it saves, as on a live page.
        <div
          data-annotate-ui=""
          data-native-cover=""
          aria-hidden={true}
          className="pointer-events-auto absolute inset-0"
          onPointerDown={() => {
            setListOpen(false);
            save();
          }}
        />
      ) : null}
      {pending && pendingBox ? (
        <CommentForm
          key={pending.webId}
          inputRef={inputRef}
          box={pendingBox}
          layer={origin}
          draft={draft}
          onDraft={setDraft}
          onSave={save}
          placeholder={t("browser.annotate.pagePlaceholder")}
        />
      ) : null}
      {marks.length > 0 || typed ? (
        <AnnotateBar
          count={marks.length + (typed ? 1 : 0)}
          listed={marks.map((entry, index) => ({ mark: entry, number: index + 1, lost: settled && isLost(entry) }))}
          listOpen={listOpen}
          onListOpen={(next) => {
            save();
            setListOpen(next);
          }}
          onOpen={(entry) => open(entry, true)}
          onRemove={(ids) => {
            if (pending) close();
            remove(ids);
          }}
          sendDisabled={!canPost || sending || (!typed && marks.every(isLost))}
          onSend={() => void sendAll()}
          besidePage={native}
        />
      ) : null}
    </div>
  );
}
