// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { formulaText } from "./formula-text.ts";

/**
 * Copy handler that writes text/plain and a small text/html itself, skipping the costly styled one.
 * `Selection.toString()` differs from the clipboard's text/plain, so the known deltas (img alt,
 * U+00A0, text-transform) are patched into the live DOM for one synchronous turn, the engine's own
 * `toString()` is read, and everything is restored. Only engines whose `toString()` is proven to
 * match (Chromium) take this path; form controls are refused, since a password could leak.
 * Formulas depart from the browser's clipboard on purpose, in every engine: see swapFormulas.
 */

import { selectionHtml } from "./thread-copy-html.ts";

/** Why a copy was left to the browser. Named so a test can assert the reason, not just the miss. */
export type NativeCopyReason =
  | "already-handled"
  | "no-clipboard-data"
  | "editable-origin"
  | "empty-selection"
  | "selection-leaves-thread"
  | "form-control"
  | "unmapped-engine";

export type ThreadCopyDecision =
  | { readonly kind: "fast" }
  | { readonly kind: "native"; readonly reason: NativeCopyReason };

/** Structural copy event so the gate can be unit tested without a DOM. */
export type CopyEventLike = {
  readonly defaultPrevented: boolean;
  readonly target: unknown;
  readonly clipboardData: {
    setData(format: string, data: string): void;
  } | null;
};

export type SelectionLike = {
  readonly isCollapsed: boolean;
  readonly rangeCount: number;
  getRangeAt(index: number): { readonly commonAncestorContainer: unknown };
  toString(): string;
};

export type ThreadViewportLike = {
  contains(node: unknown): boolean;
  querySelector(selectors: string): unknown;
};

/** Chromium wraps a control's value in control-dependent block breaks, so the copy is refused. */
const FORM_CONTROL = "input, textarea, select";

const EDITABLE_ORIGIN =
  'input, textarea, select, [contenteditable=""], [contenteditable="true"], [contenteditable="plaintext-only"]';

const TRANSFORMED = new Set(["uppercase", "lowercase", "capitalize"]);

function matchesAncestor(target: unknown, selectors: string): boolean {
  const closest = (
    target as { closest?: (selectors: string) => unknown } | null
  )?.closest;
  if (typeof closest !== "function") return false;
  return closest.call(target, selectors) != null;
}

/**
 * The range's common ancestor, not the viewport, so one open textarea elsewhere does not refuse
 * every copy. A superset of the selection, so it can only over-refuse.
 */
function scopeOf(
  selection: SelectionLike,
  viewport: ThreadViewportLike,
): Pick<ThreadViewportLike, "querySelector"> {
  // Several disjoint ranges have no single ancestor short of the viewport.
  if (selection.rangeCount !== 1) return viewport;

  const container = selection.getRangeAt(0).commonAncestorContainer as {
    querySelector?: unknown;
    parentElement?: { querySelector?: unknown } | null;
  } | null;

  if (typeof container?.querySelector === "function") {
    return container as Pick<ThreadViewportLike, "querySelector">;
  }
  const parent = container?.parentElement;
  if (typeof parent?.querySelector === "function") {
    return parent as Pick<ThreadViewportLike, "querySelector">;
  }
  return viewport;
}

/**
 * Behavioural probe: does `toString()` append trailing block breaks the clipboard lacks (WebKit)?
 * Cached per document. Restores via `restoreSelection` to keep an upward drag's direction.
 */
export function engineClipboardIsMapped(
  view: Window & typeof globalThis,
): boolean {
  const cache = view as { __sbFastCopyMapped?: boolean };
  if (typeof cache.__sbFastCopyMapped === "boolean") {
    return cache.__sbFastCopyMapped;
  }
  let mapped = false;
  try {
    const ua = view.navigator?.userAgent ?? "";
    if (
      /Chrome\/|Chromium\/|Edg\//.test(ua) &&
      !/\bAppleWebKit\b(?!.*Chrome)/.test(ua)
    ) {
      const doc = view.document;
      const probe = doc.createElement("div");
      probe.setAttribute("aria-hidden", "true");
      probe.style.cssText =
        "position:fixed;left:-9999px;top:0;width:1px;height:1px;overflow:hidden";
      probe.innerHTML = "<p>a</p>";
      doc.body.appendChild(probe);
      const selection = view.getSelection();
      const saved: Range[] = [];
      if (selection) {
        for (let index = 0; index < selection.rangeCount; index += 1) {
          saved.push(selection.getRangeAt(index).cloneRange());
        }
        // Before the probe replaces it, because that is the only moment the direction exists.
        const direction = captureDirection(selection);
        selection.selectAllChildren(probe);
        mapped = selection.toString() === "a";
        restoreSelection(selection, saved, direction);
      }
      probe.remove();
    }
  } catch {
    mapped = false;
  }
  cache.__sbFastCopyMapped = mapped;
  return mapped;
}

/** Hidden, invisible or unselectable images contribute no alt text natively. */
function nativeWouldEmitAlt(image: HTMLImageElement): boolean {
  const computed = getComputedStyle(image);
  if (computed.display === "none") return false;
  if (computed.visibility !== "visible") return false;
  const selectable = computed.userSelect ?? computed.webkitUserSelect;
  if (selectable === "none") return false;
  return true;
}

/** `style.removeProperty` does not restore the serialised attribute. */
function restoreStyleAttribute(element: Element, had: string | null): void {
  if (had !== null) {
    element.setAttribute("style", had);
    return;
  }
  // removeAttribute("style") leaves style="" once touched (Chromium); drop the attribute node.
  try {
    element.attributes.removeNamedItem("style");
  } catch {
    element.removeAttribute("style");
  }
}

/** Returns the undo list so the caller can guarantee the restore runs even if `toString()` throws. */
function patchClipboardDeltas(root: Element): Array<() => void> {
  const undo: Array<() => void> = [];

  // The clipboard carries SOURCE text. Include the root itself: querySelectorAll("*") excludes it,
  // and text-transform inherits, so getComputedStyle(root) covers ancestors.
  const scoped: HTMLElement[] = [];
  if (root instanceof HTMLElement) scoped.push(root);
  scoped.push(...Array.from(root.querySelectorAll<HTMLElement>("*")));
  for (const element of scoped) {
    const transform = getComputedStyle(element).textTransform;
    if (!TRANSFORMED.has(transform)) continue;
    // Restore the raw attribute: removeProperty leaves `style=""` or rewrites the serialisation.
    const had = element.getAttribute("style");
    element.style.setProperty("text-transform", "none", "important");
    undo.push(() => restoreStyleAttribute(element, had));
  }

  // Keep the alt holder boxless: beside a block image it gets an anonymous block and newline.
  for (const image of Array.from(
    root.querySelectorAll<HTMLImageElement>("img[alt]"),
  )) {
    const alt = image.getAttribute("alt");
    if (!alt) continue;
    // Only images the native iterator would emit, e.g. not ImagePreview's `invisible` loading state.
    if (!nativeWouldEmitAlt(image)) continue;
    const had = image.getAttribute("style");
    image.style.setProperty("display", "none", "important");
    const holder = image.ownerDocument.createElement("span");
    holder.textContent = alt;
    image.parentNode?.insertBefore(holder, image);
    undo.push(() => {
      holder.remove();
      restoreStyleAttribute(image, had);
    });
  }

  return undo;
}

/** Captures only direction: holder insertions shift element offsets; live Ranges track the DOM. */
type SelectionDirection = { readonly backward: boolean };

function captureDirection(selection: Selection): SelectionDirection {
  const { anchorNode, anchorOffset, focusNode, focusOffset } = selection;
  if (!anchorNode || !focusNode) return { backward: false };
  try {
    const probe = anchorNode.ownerDocument?.createRange();
    if (!probe) return { backward: false };
    probe.setStart(anchorNode, anchorOffset);
    probe.setEnd(anchorNode, anchorOffset);
    // -1 means the focus lies before the anchor, which is a selection dragged upwards.
    return { backward: probe.comparePoint(focusNode, focusOffset) < 0 };
  } catch {
    // Different trees, or a detached node. Forward is the safe assumption.
    return { backward: false };
  }
}

/**
 * Restore the selection including its direction: `addRange` always yields a forward selection.
 * Multi-range selections (Firefox only) still use `addRange`; this path does not run there.
 */
function restoreSelection(
  selection: Selection,
  saved: readonly Range[],
  direction: SelectionDirection,
): void {
  selection.removeAllRanges();
  if (saved.length === 1) {
    // The live range, already adjusted by holder insertions, ordered by drag direction.
    const range = saved[0];
    try {
      if (direction.backward) {
        selection.setBaseAndExtent(
          range.endContainer,
          range.endOffset,
          range.startContainer,
          range.startOffset,
        );
      } else {
        selection.setBaseAndExtent(
          range.startContainer,
          range.startOffset,
          range.endContainer,
          range.endOffset,
        );
      }
      return;
    } catch {
      // A detached node is better answered with the range than with nothing at all.
    }
  }
  for (const range of saved) selection.addRange(range);
}

const FORMULA = ".katex";

function formulaAt(node: Node): Element | null {
  const element = node.nodeType === 1 ? (node as Element) : node.parentElement;
  return element?.closest(FORMULA) ?? null;
}

/** The formulas the range touches, not one it lies in. */
function formulasIn(range: Range): HTMLElement[] {
  const container = range.commonAncestorContainer as Element;
  if (container.nodeType !== 1) return [];
  return Array.from(container.querySelectorAll<HTMLElement>(FORMULA)).filter(
    (formula) => range.intersectsNode(formula),
  );
}

const hasText = (part: Range | string) => /[^\s\u200b]/.test(part.toString());

/** Takes in a formula the range ends in, or leaves it out when none of its drawn part is selected. */
function snapToFormulas(range: Range): boolean {
  const first = formulaAt(range.startContainer);
  const last = formulaAt(range.endContainer);
  const rest = range.cloneRange();
  if (first && first === last) {
    const drawn = first.querySelector(".katex-html") ?? first;
    rest.selectNodeContents(drawn);
    rest.setEnd(range.startContainer, range.startOffset);
    if (hasText(rest)) return false;
    rest.selectNodeContents(drawn);
    rest.setStart(range.endContainer, range.endOffset);
    if (hasText(rest)) return false;
    range.selectNode(first);
    return true;
  }
  if (first) {
    rest.setEndAfter(first);
    if (hasText(rest)) range.setStartBefore(first);
    else range.setStartAfter(first);
  }
  if (last) {
    rest.setEnd(range.endContainer, range.endOffset);
    rest.setStartBefore(last.querySelector(".katex-html") ?? last);
    if (hasText(rest)) range.setEndAfter(last);
    else range.setEndBefore(last);
  }
  return first !== null || last !== null;
}

/**
 * KaTeX draws a formula twice, once for screen readers, so "10" is copied as "1010". Puts one text in
 * the place of each selected formula until the returned function is called.
 */
export function swapFormulas(selection: Selection): (() => void) | null {
  const saved: Range[] = [];
  const whole: Range[] = [];
  for (let index = 0; index < selection.rangeCount; index += 1) {
    const range = selection.getRangeAt(index);
    saved.push(range.cloneRange());
    const formula = formulaAt(range.startContainer);
    const before = whole.at(-1);
    const gap = before?.cloneRange();
    gap?.collapse(false);
    gap?.setEnd(range.startContainer, range.startOffset);
    // Firefox cannot select a root sign, so it splits the selection there.
    if (before && gap && formula && formula === formulaAt(before.endContainer) && !hasText(gap)) {
      before.setEnd(range.endContainer, range.endOffset);
    } else {
      whole.push(range.cloneRange());
    }
  }

  const formulas = new Set<HTMLElement>();
  let snapped = false;
  for (const range of whole) {
    if (snapToFormulas(range)) snapped = true;
    for (const formula of formulasIn(range)) formulas.add(formula);
  }
  if (!snapped && formulas.size === 0) return null;

  // The text is smaller than the formula, so a scrolled box could lose its place.
  const scrolled = new Map<Element, [number, number]>();
  for (const formula of formulas) {
    let box = formula.parentElement;
    for (; box && !scrolled.has(box); box = box.parentElement) {
      scrolled.set(box, [box.scrollLeft, box.scrollTop]);
    }
  }

  const direction = captureDirection(selection);
  const undo: Array<() => void> = [];
  const putBack = () => {
    for (const step of undo) step();
    for (const [box, [left, top]] of scrolled) {
      if (box.scrollLeft !== left) box.scrollLeft = left;
      if (box.scrollTop !== top) box.scrollTop = top;
    }
    restoreSelection(selection, saved, direction);
  };
  try {
    for (const formula of formulas) {
      const mark = formula.closest(".katex-display") ? "$$" : "$";
      const text = formulaText(formula, mark);
      if (!text) continue;
      const had = formula.getAttribute("style");
      const holder = formula.ownerDocument.createElement("span");
      holder.textContent = text;
      undo.push(() => {
        holder.remove();
        restoreStyleAttribute(formula, had);
      });
      formula.before(holder);
      formula.style.setProperty("display", "none", "important");
    }
    restoreSelection(selection, whole, direction);
  } catch (error) {
    putBack();
    throw error;
  }
  return putBack;
}

/** The string the browser would have copied. The selection is restored whatever happens. */
export function faithfulSelectionText(
  selection: Selection,
  root: Element,
): string {
  const saved: Range[] = [];
  for (let index = 0; index < selection.rangeCount; index += 1) {
    saved.push(selection.getRangeAt(index).cloneRange());
  }
  const direction = captureDirection(selection);
  const undo = patchClipboardDeltas(root);
  let raw: string;
  try {
    if (undo.length > 0) restoreSelection(selection, saved, direction);
    raw = selection.toString();
  } finally {
    for (let index = undo.length - 1; index >= 0; index -= 1) undo[index]();
    if (undo.length > 0) restoreSelection(selection, saved, direction);
  }
  // Both engines' clipboards fold a no-break space to a plain one; neither `toString()` does.
  return raw.replace(/\u00a0/g, " ");
}

/** Pure; every rejection carries its reason so tests can tell the failure modes apart. */
export function decideThreadCopy(
  event: CopyEventLike,
  selection: SelectionLike | null,
  viewport: ThreadViewportLike,
  engineIsMapped = true,
): ThreadCopyDecision {
  // Somebody upstream already produced this clipboard payload. Do not overwrite it.
  if (event.defaultPrevented) {
    return { kind: "native", reason: "already-handled" };
  }

  // No transfer to write into, so preventing the default would copy nothing at all.
  if (!event.clipboardData) {
    return { kind: "native", reason: "no-clipboard-data" };
  }

  // A copy out of a text control is the control's own selection; window.getSelection() is stale.
  if (matchesAncestor(event.target, EDITABLE_ORIGIN)) {
    return { kind: "native", reason: "editable-origin" };
  }

  // A caret rather than a selection. The browser copies nothing; so should we.
  if (!selection || selection.isCollapsed || selection.rangeCount === 0) {
    return { kind: "native", reason: "empty-selection" };
  }

  // A selection leaving the thread has an ancestor above the viewport; its text is unproven.
  for (let index = 0; index < selection.rangeCount; index += 1) {
    if (
      !viewport.contains(selection.getRangeAt(index).commonAncestorContainer)
    ) {
      return { kind: "native", reason: "selection-leaves-thread" };
    }
  }

  if (scopeOf(selection, viewport).querySelector(FORM_CONTROL) != null) {
    return { kind: "native", reason: "form-control" };
  }

  // Last: the only branch that touches the document.
  if (!engineIsMapped) {
    return { kind: "native", reason: "unmapped-engine" };
  }

  return { kind: "fast" };
}

/** Only `copy`: a cut must mutate the document, and the thread is not editable. */
export function attachThreadFastCopy(viewport: HTMLElement): () => void {
  const onCopy = (event: ClipboardEvent) => {
    const view = viewport.ownerDocument.defaultView;
    if (!view) return;
    const selection = view.getSelection();
    // Gate first, probe second: the probe rewrites window.getSelection(), and Chromium mirrors a
    // focused form control's own selection through it, so probing an editable-origin copy would
    // erase that highlight before the browser serialises it. Only a fast-path candidate may touch
    // the document; `true` keeps decideThreadCopy's ordering and is re-checked by the probe.
    const decision = decideThreadCopy(event, selection, viewport, true);
    if (decision.kind !== "fast") return;
    if (!engineClipboardIsMapped(view as Window & typeof globalThis)) return;

    let putFormulasBack: ReturnType<typeof swapFormulas> = null;
    let text: string;
    let html = "";
    try {
      putFormulasBack = swapFormulas(selection as Selection);
      text = faithfulSelectionText(
        selection as Selection,
        scopeElement(selection as Selection, viewport),
      );
      if (selection?.rangeCount === 1) {
        html = selectionHtml(selection.getRangeAt(0), text);
      }
    } catch {
      // The patch failed; let the browser copy (slow and right beats fast and wrong).
      return;
    } finally {
      putFormulasBack?.();
    }
    // A non-collapsed selection can serialise to ""; writing it would clear the clipboard.
    if (text === "") return;

    event.preventDefault();
    event.clipboardData?.setData("text/plain", text);
    if (html !== "") event.clipboardData?.setData("text/html", html);
  };

  viewport.addEventListener("copy", onCopy);
  return () => viewport.removeEventListener("copy", onCopy);
}

/** The browser fills a drag of selected text before it starts, so the formulas in it are replaced. */
function dragFormulasOnce(event: DragEvent, selection: Selection): void {
  const data = event.dataTransfer;
  // A link or an image has a uri-list, and what the page drags itself has no html.
  if (
    !data?.types.includes("text/html") ||
    data.types.some((type) => !/^text\/(?:plain|html|_moz_html\w+)$/.test(type))
  ) {
    return;
  }

  const parts: HTMLElement[] = [];
  for (let index = 0; index < selection.rangeCount; index += 1) {
    const range = selection.getRangeAt(index);
    const around = formulaAt(range.commonAncestorContainer) as HTMLElement | null;
    for (const formula of around ? [around] : formulasIn(range)) {
      const part = range.cloneRange();
      if (!formula.contains(range.startContainer)) part.setStart(formula, 0);
      if (!formula.contains(range.endContainer)) part.setEndAfter(formula);
      if (hasText(part)) parts.push(formula);
    }
  }

  const putFormulasBack = swapFormulas(selection);
  if (!putFormulasBack) return;
  let text: string;
  let texts: Array<string | null>;
  try {
    const root = scopeElement(selection, document.body);
    text = faithfulSelectionText(selection, root).replace(/\n+$/, "");
    texts = parts.map((formula, index) =>
      formula.style.display !== "none"
        ? null
        : parts.indexOf(formula) === index
          ? (formula.previousSibling?.textContent ?? "")
          : "",
    );
  } finally {
    putFormulasBack();
  }

  const page = new DOMParser().parseFromString(data.getData("text/html"), "text/html");
  const drawn = Array.from(page.querySelectorAll(FORMULA));
  const filled = drawn.filter((formula) => hasText(formula.textContent ?? ""));
  const aligned = filled.length === parts.length;
  if (!aligned) data.clearData();
  data.setData("text/plain", text);
  if (!aligned) return;
  for (const formula of drawn) {
    const once = texts[filled.indexOf(formula)];
    if (once !== null) formula.replaceWith(once ?? "");
  }
  // Safari drops what has it from html a page writes.
  for (const block of page.querySelectorAll<HTMLElement>(`[style*="content-visibility"]`)) {
    block.style.removeProperty("content-visibility");
  }
  data.setData("text/html", page.body.innerHTML);
}

/** For the copies the browser makes itself, in other engines and outside a thread, and for drags. */
export function watchFormulaCopy(document: Document): void {
  let putFormulasBack: ReturnType<typeof swapFormulas> = null;
  const settle = () => {
    putFormulasBack?.();
    putFormulasBack = null;
  };
  const selectionOf = (event: Event): Selection | null => {
    const target = event.target as Node | null;
    const from = target?.nodeType === 3 ? target.parentElement : target;
    return event.defaultPrevented || matchesAncestor(from, EDITABLE_ORIGIN)
      ? null
      : document.getSelection();
  };
  document.addEventListener("copy", (event) => {
    settle();
    const selection = selectionOf(event);
    putFormulasBack = selection && swapFormulas(selection);
    if (!putFormulasBack) return;
    // The browser reads the page after this event. A frame callback still beats the paint, and a
    // hidden page has no frames.
    requestAnimationFrame(settle);
    setTimeout(settle, 0);
  });
  document.addEventListener("dragstart", (event) => {
    const selection = selectionOf(event);
    if (selection) dragFormulasOnce(event, selection);
  });
}

function scopeElement(selection: Selection, viewport: HTMLElement): Element {
  if (selection.rangeCount !== 1) return viewport;
  const container = selection.getRangeAt(0).commonAncestorContainer;
  if (container.nodeType === 1) return container as Element;
  return container.parentElement ?? viewport;
}
