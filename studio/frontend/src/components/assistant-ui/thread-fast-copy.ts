// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { formulaText } from "./formula-text.ts";

/** Form controls are refused to protect passwords. */

import { selectionHtml } from "./thread-copy-html.ts";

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

/** A textarea elsewhere in the viewport must not refuse every copy. */
function scopeOf(
  selection: SelectionLike,
  viewport: ThreadViewportLike,
): Pick<ThreadViewportLike, "querySelector"> {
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

/** WebKit's toString() may append trailing block breaks the clipboard lacks. */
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

function nativeWouldEmitAlt(image: HTMLImageElement): boolean {
  const computed = getComputedStyle(image);
  if (computed.display === "none") return false;
  if (computed.visibility !== "visible") return false;
  const selectable = computed.userSelect ?? computed.webkitUserSelect;
  if (selectable === "none") return false;
  return true;
}

function restoreStyleAttribute(element: Element, had: string | null): void {
  if (had !== null) {
    element.setAttribute("style", had);
    return;
  }
  // removeAttribute leaves style="" once touched (Chromium).
  try {
    element.attributes.removeNamedItem("style");
  } catch {
    element.removeAttribute("style");
  }
}

function patchClipboardDeltas(root: Element): Array<() => void> {
  const undo: Array<() => void> = [];

  // querySelectorAll excludes root, which carries inherited text-transform.
  const scoped: HTMLElement[] = [];
  if (root instanceof HTMLElement) scoped.push(root);
  scoped.push(...Array.from(root.querySelectorAll<HTMLElement>("*")));
  for (const element of scoped) {
    const transform = getComputedStyle(element).textTransform;
    if (!TRANSFORMED.has(transform)) continue;
    const had = element.getAttribute("style");
    element.style.setProperty("text-transform", "none", "important");
    undo.push(() => restoreStyleAttribute(element, had));
  }

  // No box for the alt holder: beside a block image it adds a newline.
  for (const image of Array.from(
    root.querySelectorAll<HTMLImageElement>("img[alt]"),
  )) {
    const alt = image.getAttribute("alt");
    if (!alt) continue;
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

type SelectionDirection = { readonly backward: boolean };

function captureDirection(selection: Selection): SelectionDirection {
  const { anchorNode, anchorOffset, focusNode, focusOffset } = selection;
  if (!anchorNode || !focusNode) return { backward: false };
  try {
    const probe = anchorNode.ownerDocument?.createRange();
    if (!probe) return { backward: false };
    probe.setStart(anchorNode, anchorOffset);
    probe.setEnd(anchorNode, anchorOffset);
    return { backward: probe.comparePoint(focusNode, focusOffset) < 0 };
  } catch {
    return { backward: false };
  }
}

/** addRange always yields a forward selection. */
function restoreSelection(
  selection: Selection,
  saved: readonly Range[],
  direction: SelectionDirection,
): void {
  selection.removeAllRanges();
  if (saved.length === 1) {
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
      // Fall back.
    }
  }
  for (const range of saved) selection.addRange(range);
}

const FORMULA = ".katex";

function formulaAt(node: Node): Element | null {
  const element = node.nodeType === 1 ? (node as Element) : node.parentElement;
  return element?.closest(FORMULA) ?? null;
}

function formulasIn(range: Range): HTMLElement[] {
  const container = range.commonAncestorContainer as Element;
  if (container.nodeType !== 1) return [];
  return Array.from(container.querySelectorAll<HTMLElement>(FORMULA)).filter(
    (formula) => range.intersectsNode(formula),
  );
}

const hasText = (part: Range | string) => /[^\s\u200b]/.test(part.toString());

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

/** KaTeX would copy "10" as "1010". */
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
    // Firefox splits the selection at a root sign.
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
  // Clipboards turn U+00A0 into a space; toString() does not.
  return raw.replace(/\u00a0/g, " ");
}

export function decideThreadCopy(
  event: CopyEventLike,
  selection: SelectionLike | null,
  viewport: ThreadViewportLike,
  engineIsMapped = true,
): ThreadCopyDecision {
  if (event.defaultPrevented) {
    return { kind: "native", reason: "already-handled" };
  }

  if (!event.clipboardData) {
    return { kind: "native", reason: "no-clipboard-data" };
  }

  if (matchesAncestor(event.target, EDITABLE_ORIGIN)) {
    return { kind: "native", reason: "editable-origin" };
  }

  if (!selection || selection.isCollapsed || selection.rangeCount === 0) {
    return { kind: "native", reason: "empty-selection" };
  }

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

  if (!engineIsMapped) {
    return { kind: "native", reason: "unmapped-engine" };
  }

  return { kind: "fast" };
}

export function attachThreadFastCopy(viewport: HTMLElement): () => void {
  const onCopy = (event: ClipboardEvent) => {
    const view = viewport.ownerDocument.defaultView;
    if (!view) return;
    const selection = view.getSelection();
    // The probe would erase a focused form control's highlight.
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
      return;
    } finally {
      putFormulasBack?.();
    }
    // Writing "" would clear the clipboard.
    if (text === "") return;

    event.preventDefault();
    event.clipboardData?.setData("text/plain", text);
    if (html !== "") event.clipboardData?.setData("text/html", html);
  };

  viewport.addEventListener("copy", onCopy);
  return () => viewport.removeEventListener("copy", onCopy);
}

function dragFormulasOnce(event: DragEvent, selection: Selection): void {
  const data = event.dataTransfer;
  // A link or image drag has a uri-list; the page's own drags have no html.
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
    // Hidden pages have no animation frames.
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
