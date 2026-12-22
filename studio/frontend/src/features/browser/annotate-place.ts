// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Where a mark on Unsloth's own markup (a file, a document, an Unsloth page) is: what the pointer is
// on, how to say it to the model, and how to find it again once the view is gone and back.

import type { AnnotationLocation, PercentBox } from "@/features/chat/utils/document-annotations";
import type { ElementPlace, MarkAnchor, Place, TextPlace } from "./annotate-marks";

export type ShownKind = "pdf" | "slides" | "sheet" | "code" | "other";

/** What is on screen, read once per pointer event or redraw. */
export type Scene = {
  root: Element;
  kind: ShownKind;
  view: string;
  lines: LineView | null;
  indexes: Map<Element, TextIndex>;
};

/** What the pointer is on, or a drag took in. */
export type Hit =
  | { kind: "text"; ranges: Range[] }
  | { kind: "lines"; view: LineView; first: number; last: number }
  | { kind: "cells"; rows: [number, number] | null; columns: [string, string] | null; cells: HTMLElement[] }
  | { kind: "area"; surface: Element; box: PercentBox };

const MAX_QUOTE_CHARS = 280;
const MAX_LINES_CHARS = 4000;
const MAX_PLACE_CHARS = 2000;
const MAX_SECTION_CHARS = 120;

const shown = (element: Element) => element.getClientRects().length > 0;

export function clip(text: string, max: number): string {
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

/** The shown tab's content; hidden tabs keep theirs in the same page element. */
export function contentRoot(page: Element): Element {
  return page.querySelector('[data-browser-page] > [aria-hidden="false"]') ?? page;
}

export function readScene(page: Element, kind: ShownKind, view: string): Scene {
  const root = contentRoot(page);
  return { root, kind, view, lines: kind === "code" ? lineView(root) : null, indexes: new Map() };
}

// ---- Lines of code and text

export type LineView = {
  count: number;
  /** One line, from 0. */
  text: (line: number) => string;
  range: (first: number, last: number) => Range;
  /** Line numbers in the file, and whether it is the old one; null when they aren't known. */
  place: (first: number, last: number) => Pick<AnnotationLocation, "lines" | "removed"> | null;
};

function elementLines(
  elements: readonly Element[],
  text: (element: Element) => string,
  place: LineView["place"],
): LineView {
  return {
    count: elements.length,
    text: (line) => text(elements[line]!),
    range: (first, last) => {
      const range = document.createRange();
      range.setStart(elements[first]!, 0);
      range.setEnd(elements[last]!, elements[last]!.childNodes.length);
      return range;
    },
    place,
  };
}

/** Where each line starts; a trailing newline starts none. */
export function lineStarts(text: string): number[] {
  const starts = [0];
  for (let at = text.indexOf("\n"); at !== -1 && at + 1 < text.length; at = text.indexOf("\n", at + 1)) starts.push(at + 1);
  return starts;
}

const startsOf = new WeakMap<Text, { length: number; starts: number[] }>();

function textLines(node: Text): LineView {
  const known = startsOf.get(node);
  const starts = known?.length === node.length ? known.starts : lineStarts(node.data);
  startsOf.set(node, { length: node.length, starts });
  const end = (line: number) => starts[line + 1] ?? node.length;
  return {
    count: node.length === 0 ? 0 : starts.length,
    text: (line) => node.data.slice(starts[line], end(line)).replace(/\r?\n$/, ""),
    // The newline too: alone, it is all a blank line has to measure.
    range: (first, last) => {
      const range = document.createRange();
      range.setStart(node, starts[first] ?? 0);
      range.setEnd(node, end(last));
      return range;
    },
    place: filePlace,
  };
}

const filePlace: LineView["place"] = (first, last) => ({ lines: [first + 1, last + 1] });

const rowNumber = (cell: Element | undefined) => Number.parseInt(cell?.textContent ?? "", 10) || null;

const SIGNS: Record<string, string> = { add: "+", remove: "-" };

function diffLines(rows: Element[]): LineView {
  const entries = rows.map((row) => {
    // The edge, the old and new numbers when there are any, then the code.
    const [, before, after] = row.children.length === 4 ? row.children : [];
    return { kind: row.getAttribute("data-diff-row") ?? "", before: rowNumber(before), after: rowNumber(after) };
  });
  const code = rows.map((row) => row.lastElementChild ?? row);
  const signs = new Map(code.map((element, index) => [element, SIGNS[entries[index]!.kind] ?? " "]));
  return elementLines(
    code,
    (element) => `${signs.get(element)}${element.textContent ?? ""}`,
    (first, last) => {
      const marked = entries.slice(first, last + 1);
      const kept = marked.filter((row) => row.kind !== "remove");
      const removed = kept.length === 0;
      const numbers = (removed ? marked.map((row) => row.before) : kept.map((row) => row.after)).filter((number) => number !== null);
      return numbers.length > 0 ? { lines: [numbers[0]!, numbers.at(-1)!], ...(removed && { removed }) } : null;
    },
  );
}

/** The file's lines as shown: a diff's rows, highlighted code, or one block of plain text. */
function lineView(root: Element): LineView | null {
  const diffView = [...root.querySelectorAll("[data-diff-view]")].find(shown);
  if (diffView) return diffLines([...diffView.querySelectorAll("[data-diff-row]")]);
  const code = [...root.querySelectorAll('[data-streamdown="code-block-body"] code')].find(shown);
  if (code) {
    const diff = code.closest('[data-language="diff"]') !== null;
    return elementLines([...code.children], (line) => line.textContent?.replace(/\n$/, "") ?? "", diff ? () => null : filePlace);
  }
  const plain = [...root.querySelectorAll('pre:not([aria-hidden="true"])')].find(shown);
  return plain?.firstChild instanceof Text ? textLines(plain.firstChild) : null;
}

/** The line at a height; `clamp` takes the first or last when it is past them. */
export function lineAt(view: Pick<LineView, "count" | "range">, y: number, clamp = false): number | null {
  if (view.count === 0) return null;
  const rect = (line: number) => view.range(line, line).getBoundingClientRect();
  let low = 0;
  let high = view.count;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (rect(middle).top <= y) low = middle + 1;
    else high = middle;
  }
  const line = Math.max(0, low - 1);
  if (clamp || (low > 0 && low < view.count)) return line;
  // Just outside the text still means its first or last line.
  const { top, bottom, height } = rect(line);
  return y >= top - height / 2 && y <= bottom + height / 2 ? line : null;
}

const joinLines = (view: Pick<LineView, "text">, first: number, last: number) =>
  Array.from({ length: last - first + 1 }, (_, step) => view.text(first + step)).join("\n");

/** Where `text`'s lines are now: in place, else the nearest run of the same lines. */
export function findLines(view: Pick<LineView, "count" | "text">, first: number, last: number, text: string): number | null {
  const span = last - first;
  const opening = text.split("\n", 1)[0];
  const here = (start: number) =>
    view.text(start).slice(0, MAX_LINES_CHARS) === opening && joinLines(view, start, start + span).slice(0, MAX_LINES_CHARS) === text;
  const lastStart = view.count - 1 - span;
  for (let away = 0; away <= Math.max(first, lastStart - first); away++) {
    if (first + away <= lastStart && here(first + away)) return first + away;
    if (away > 0 && first - away >= 0 && first - away <= lastStart && here(first - away)) return first - away;
  }
  return null;
}

// ---- Spreadsheet cells, by the row numbers and column letters shown

const gridOf = (root: Element) => [...root.querySelectorAll<HTMLTableElement>("table")].find(shown) ?? null;
const sheetName = (root: Element) =>
  [...root.querySelectorAll<HTMLElement>("[data-sheet]")].find(shown)?.dataset.sheet ?? "";

/** A before B, Z before AA. */
export const byColumn = (a: string, b: string) => a.length - b.length || (a < b ? -1 : a > b ? 1 : 0);

function shownColumns(grid: HTMLTableElement): string[] {
  return [...(grid.tHead?.rows[0]?.cells ?? [])].map((cell) => cell.textContent ?? "");
}

function cellsIn(root: Element, rows: [number, number] | null, columns: [string, string] | null): HTMLElement[] {
  const grid = gridOf(root);
  if (!grid) return [];
  const letters = shownColumns(grid);
  return [...grid.tBodies].flatMap((body) => [...body.rows]).flatMap((row) => {
    const number = rowNumber(row.cells[0]);
    if (number === null || (rows && (number < rows[0] || number > rows[1]))) return [];
    return [...row.cells].filter((_, index) => {
      const letter = letters[index];
      return letter && (!columns || (byColumn(letter, columns[0]) >= 0 && byColumn(letter, columns[1]) <= 0));
    });
  });
}

/** "B7", "B7:C9", "7:7" or "B:B". */
export function cellsName(rows: [number, number] | null, columns: [string, string] | null): string {
  if (!rows) return columns ? columns.join(":") : "";
  if (!columns) return rows.join(":");
  const from = `${columns[0]}${rows[0]}`;
  const to = `${columns[1]}${rows[1]}`;
  return from === to ? from : `${from}:${to}`;
}

function cellAt(target: Element, root: Element): Hit | null {
  const grid = gridOf(root);
  const cell = target.closest<HTMLTableCellElement>("td, th");
  const row = cell?.parentElement as HTMLTableRowElement | null | undefined;
  if (!grid || !cell || !row || !grid.contains(cell)) return null;
  const letter = shownColumns(grid)[cell.cellIndex];
  const number = row.parentElement === grid.tHead ? null : rowNumber(row.cells[0]);
  const rows: [number, number] | null = number === null ? null : [number, number];
  const columns: [string, string] | null = letter ? [letter, letter] : null;
  if (!rows && !columns) return null;
  return { kind: "cells", rows, columns, cells: cellsIn(root, rows, columns) };
}

function cellsUnder(root: Element, area: DOMRect): Hit | null {
  const grid = gridOf(root);
  if (!grid) return null;
  const letters = shownColumns(grid);
  const found = cellsIn(root, null, null).filter((cell) => overlaps(cell.getBoundingClientRect(), area));
  const first = found[0] as HTMLTableCellElement | undefined;
  const last = found.at(-1) as HTMLTableCellElement | undefined;
  if (!first || !last) return null;
  const number = (cell: HTMLTableCellElement) => rowNumber((cell.parentElement as HTMLTableRowElement).cells[0])!;
  const rows: [number, number] = [number(first), number(last)];
  const columns: [string, string] = [letters[first.cellIndex]!, letters[last.cellIndex]!];
  return { kind: "cells", rows, columns, cells: found };
}

/** Rows on lines and cells between tabs. */
function cellsText(cells: readonly HTMLElement[]): string {
  const rows = new Map<Element, string[]>();
  for (const cell of cells) {
    const row = cell.parentElement!;
    rows.set(row, [...(rows.get(row) ?? []), (cell.textContent ?? "").replace(/\s+/g, " ").trim()]);
  }
  return [...rows.values()].map((row) => row.join("\t").trimEnd()).join("\n").replace(/\n+$/, "");
}

// ---- Areas, in percent of the picture, page or document they are on

export const overlaps = (a: DOMRect, b: DOMRect) =>
  a.width > 0 && a.height > 0 && a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top;

const percent = (value: number) => Math.round(Math.min(100, Math.max(0, value)) * 10) / 10;

export function percentBox(area: DOMRect, surface: DOMRect): PercentBox {
  const left = percent(((area.left - surface.left) / surface.width) * 100);
  const top = percent(((area.top - surface.top) / surface.height) * 100);
  return {
    left,
    top,
    width: percent(((area.right - surface.left) / surface.width) * 100 - left),
    height: percent(((area.bottom - surface.top) / surface.height) * 100 - top),
  };
}

const WHOLE: PercentBox = { left: 0, top: 0, width: 100, height: 100 };

// PDF pages and slides: virtualized, and remounted at a new width on zoom.
const ITEM = "[data-index]";

export const itemOf = (node: Node): HTMLElement | null =>
  (node instanceof Element ? node : node.parentElement)?.closest<HTMLElement>(ITEM) ?? null;

/** A page without the gap and number under it. */
function pageSurface(item: Element, kind: ShownKind): Element {
  if (kind === "pdf") return item.querySelector("canvas") ?? item.firstElementChild ?? item;
  return (kind === "slides" && item.firstElementChild?.firstElementChild) || item;
}

function areaOn(root: Element, kind: ShownKind, area: DOMRect): Hit | null {
  const at = [document.elementFromPoint(area.left, area.top), document.elementFromPoint(area.left + area.width / 2, area.top + area.height / 2)];
  const target = at.find((element) => element && root.contains(element));
  const item = (target && itemOf(target)) ?? [...root.querySelectorAll(ITEM)].find((page) => overlaps(page.getBoundingClientRect(), area));
  const surface = item && root.contains(item) ? pageSurface(item, kind) : blankSurface(target ?? root, root);
  const rect = surface.getBoundingClientRect();
  if (!overlaps(rect, area)) return null;
  return { kind: "area", surface, box: percentBox(area, rect) };
}

/** The content that scrolls under the pointer, so an area keeps its place in it. */
function blankSurface(target: Element, root: Element): Element {
  for (let element: Element | null = target; element && element !== root.parentElement; element = element.parentElement) {
    const { overflowY } = getComputedStyle(element);
    if (/auto|scroll/.test(overflowY)) return element.firstElementChild ?? element;
  }
  return root;
}

// ---- What the pointer is on

// The blocks a click marks whole. Anything else marks the nearest element that holds text itself.
const BLOCK = "p, li, h1, h2, h3, h4, h5, h6, pre, blockquote, td, th, dt, dd, figcaption, caption, img";
const NESTED_BLOCK = "ul, ol, table, pre, blockquote, div";

const hasOwnText = (element: Element) =>
  [...element.childNodes].some((node) => node.nodeType === Node.TEXT_NODE && node.textContent?.trim());

const rangeOf = (element: Element): Range => {
  const range = document.createRange();
  range.selectNodeContents(element);
  return range;
};

function pdfLine(span: Element): Range[] {
  const layer = span.closest(".textLayer");
  if (!layer) return [];
  const target = span.getBoundingClientRect();
  const middle = target.top + target.height / 2;
  return [...layer.querySelectorAll("span")]
    .filter((candidate) => {
      if (candidate.querySelector("span") || !candidate.textContent?.trim()) return false;
      const rect = candidate.getBoundingClientRect();
      return Math.abs(rect.top + rect.height / 2 - middle) < Math.max(target.height, rect.height) * 0.6;
    })
    .map(rangeOf);
}

function blockRange(block: Element): Range {
  const range = document.createRange();
  if (block.tagName === "IMG") {
    range.selectNode(block);
    return range;
  }
  range.selectNodeContents(block);
  if (block.tagName === "LI") {
    const nested = [...block.children].find((child) => child.matches(NESTED_BLOCK));
    if (nested) range.setEndBefore(nested);
  }
  return range;
}

/** The text of a saved page shown in a frame, as a notebook's output is; null for a page kept apart from Unsloth. */
const frameText = (element: Element): string | null =>
  element instanceof HTMLIFrameElement ? (element.contentDocument?.body?.innerText ?? null) : null;

/** What a click would mark. */
export function hitAt(scene: Scene, target: Element, y: number): Hit | null {
  const { root, kind, lines } = scene;
  if (lines) {
    const line = lineAt(lines, y);
    return line === null ? null : { kind: "lines", view: lines, first: line, last: line };
  }
  if (kind === "sheet") return cellAt(target, root);
  if (target.closest(".textLayer")) {
    const line = pdfLine(target);
    return line.length > 0 ? { kind: "text", ranges: line } : null;
  }
  // Its frame lets the pointer through while annotating.
  const saved = target.firstElementChild;
  if (saved && frameText(saved) !== null) return { kind: "area", surface: saved, box: WHOLE };
  let block = target.closest(BLOCK);
  if (block && !root.contains(block)) block = null;
  if (!block) {
    let element: Element | null = target;
    while (element && element !== root && !hasOwnText(element)) element = element.parentElement;
    if (!element || !root.contains(element) || element === root) return null;
    block = element;
  }
  return block.tagName === "IMG"
    ? { kind: "area", surface: block, box: WHOLE }
    : { kind: "text", ranges: [blockRange(block)] };
}

function blocksIn(root: Element, area: DOMRect): Range[] {
  const candidates = [...root.querySelectorAll(BLOCK), ...root.querySelectorAll(".textLayer span")].filter(
    (element) =>
      (element.closest(".textLayer") ? !element.querySelector("span") && element.textContent?.trim() : true) &&
      overlaps(element.getBoundingClientRect(), area),
  );
  const found = candidates.flatMap((element) => {
    const range = blockRange(element);
    return [...range.getClientRects()].some((rect) => overlaps(rect, area)) ? [{ element, range }] : [];
  });
  // Drop blocks containing another hit (list items already stop before nested lists).
  return found
    .filter(
      ({ element, range }) =>
        !found.some(
          (other) => other.element !== element && element.contains(other.element) && range.intersectsNode(other.element),
        ),
    )
    .map(({ range }) => range);
}

/** What a drag marks: text, lines or cells it touches, else that part of the page. */
export function hitIn(scene: Scene, area: DOMRect): Hit | null {
  const { root, kind, lines } = scene;
  if (lines) {
    const first = lineAt(lines, area.top, true);
    const last = lineAt(lines, area.bottom, true);
    return first === null || last === null ? null : { kind: "lines", view: lines, first, last };
  }
  const cells = kind === "sheet" ? cellsUnder(root, area) : null;
  if (cells) return cells;
  const ranges = blocksIn(root, area).filter((range) => range.toString().trim() || selectedElement(range));
  if (ranges.some((range) => range.toString().trim())) return { kind: "text", ranges };
  const image = ranges[0] && selectedElement(ranges[0]);
  if (image) return { kind: "area", surface: image, box: percentBox(area, image.getBoundingClientRect()) };
  return areaOn(root, kind, area);
}

const sameRange = (a: Range | undefined, b: Range | undefined) =>
  a?.startContainer === b?.startContainer &&
  a?.startOffset === b?.startOffset &&
  a?.endContainer === b?.endContainer &&
  a?.endOffset === b?.endOffset;

export function sameHit(a: Hit | null, b: Hit | null): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  if (a.kind === "text" && b.kind === "text")
    return a.ranges.length === b.ranges.length && a.ranges.every((range, index) => sameRange(range, b.ranges[index]));
  if (a.kind === "lines" && b.kind === "lines") return a.first === b.first && a.last === b.last;
  if (a.kind === "cells" && b.kind === "cells") return a.cells[0] === b.cells[0] && a.cells.length === b.cells.length;
  return a.kind === "area" && b.kind === "area" && a.surface === b.surface;
}

export function rectsOf(hit: Hit): DOMRect[] {
  switch (hit.kind) {
    case "text":
      return hit.ranges.flatMap((range) => [...range.getClientRects()]);
    case "lines":
      return [...hit.view.range(hit.first, hit.last).getClientRects()];
    case "cells":
      return hit.cells.map((cell) => cell.getBoundingClientRect());
    default:
      return [boxOn(hit.surface, hit.box)];
  }
}

function boxOn(surface: Element, box: PercentBox): DOMRect {
  const rect = surface.getBoundingClientRect();
  return new DOMRect(
    rect.left + (rect.width * box.left) / 100,
    rect.top + (rect.height * box.top) / 100,
    (rect.width * box.width) / 100,
    (rect.height * box.height) / 100,
  );
}

// ---- What is sent

/** A whole code block, whose lines are elements with nothing between them. */
function codeOf([range, ...others]: Range[]): string | null {
  const block = range?.commonAncestorContainer;
  const code = others.length === 0 && block instanceof Element && block.matches("pre") ? block.firstElementChild : null;
  if (!code?.matches("code") || code.childElementCount === 0) return null;
  return [...code.children].map((line) => line.textContent?.replace(/\n$/, "") ?? "").join("\n");
}

function quoteOf(ranges: Range[]): string {
  const code = codeOf(ranges);
  if (code !== null) return clip(code, MAX_LINES_CHARS);
  const text = ranges.map((range) => range.toString()).join(" ").replace(/\s+/g, " ").trim();
  return clip(text, MAX_QUOTE_CHARS);
}

/** The nearest heading before `node`. */
function sectionOf(root: Element, node: Node): string | undefined {
  let found: Element | null = null;
  for (const heading of root.querySelectorAll("h1, h2, h3, h4, h5, h6")) {
    const at = heading.compareDocumentPosition(node);
    if (at & Node.DOCUMENT_POSITION_CONTAINED_BY) return undefined;
    if (!(at & Node.DOCUMENT_POSITION_FOLLOWING)) break;
    found = heading;
  }
  const text = found?.textContent?.replace(/\s+/g, " ").trim();
  return text ? clip(text, MAX_SECTION_CHARS) : undefined;
}

function pagePlace({ root, kind }: Scene, node: Node): AnnotationLocation {
  const item = itemOf(node);
  const number = Number(item?.dataset.index) + 1;
  if (item && number > 0) return kind === "slides" ? { slide: number } : { page: number };
  const section = sectionOf(root, node);
  return section ? { section } : {};
}

export type Described = { anchor: MarkAnchor; quote: string; location?: AnnotationLocation; surface?: Element };

/** A hit as it is kept and sent; `surface` is the picture an area is on. */
export function describe(scene: Scene, hit: Hit): Described {
  const { root, view } = scene;
  switch (hit.kind) {
    case "lines": {
      const { first, last } = hit;
      const text = joinLines(hit.view, first, last);
      const place = hit.view.place(first, last);
      return {
        anchor: { kind: "lines", view, first, last, text: text.slice(0, MAX_LINES_CHARS) },
        quote: clip(text, MAX_LINES_CHARS),
        ...(place && { location: place }),
      };
    }
    case "cells": {
      const { rows, columns } = hit;
      const sheet = sheetName(root);
      return {
        anchor: { kind: "cells", view, sheet, rows, columns },
        quote: clip(cellsText(hit.cells), MAX_LINES_CHARS),
        location: { ...(sheet && { sheet }), cells: cellsName(rows, columns) },
      };
    }
    case "area": {
      const text = frameText(hit.surface);
      return {
        anchor: { kind: "area", view, on: elementPlace(scene, hit.surface), box: hit.box },
        quote: clip(text ?? "", MAX_LINES_CHARS),
        location: { ...pagePlace(scene, hit.surface), ...(text === null && { box: hit.box }) },
        ...(text === null && { surface: hit.surface }),
      };
    }
    default: {
      const location = pagePlace(scene, hit.ranges[0]!.startContainer);
      return {
        anchor: { kind: "text", view, places: hit.ranges.map((range) => placeOf(scene, range)) },
        quote: quoteOf(hit.ranges),
        ...(Object.keys(location).length > 0 && { location }),
      };
    }
  }
}

// ---- Places that outlive the view

/** A page's text nodes and where each starts, built once and shared by all its ranges. */
export type TextIndex = { nodes: Text[]; starts: number[]; at: Map<Node, number>; length: number };

function textIndex(item: Element): TextIndex {
  const nodes: Text[] = [];
  const starts: number[] = [];
  const at = new Map<Node, number>();
  let length = 0;
  const walker = document.createTreeWalker(item, NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    nodes.push(node as Text);
    starts.push(length);
    at.set(node, length);
    length += node.textContent?.length ?? 0;
  }
  return { nodes, starts, at, length };
}

function indexOf({ indexes }: Scene, item: Element): TextIndex {
  const index = indexes.get(item) ?? textIndex(item);
  indexes.set(item, index);
  return index;
}

/** Index of the last item `test` holds for, when it holds for a prefix; else -1. */
function lastWhere<T>(items: readonly T[], test: (item: T) => boolean): number {
  let low = 0;
  let high = items.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (test(items[middle] as T)) low = middle + 1;
    else high = middle;
  }
  return low - 1;
}

/** Characters of the page before a boundary point. */
function offsetIn(index: TextIndex, node: Node, offset: number): number {
  const start = index.at.get(node);
  if (start !== undefined) return start + offset;
  // A point beside a text node, as around a span's own text.
  const next = node.childNodes[offset];
  const after = next && index.at.get(next);
  if (after !== undefined) return after;
  const prior = node.childNodes[offset - 1];
  const before = prior && index.at.get(prior);
  if (before !== undefined) return before + (prior.textContent?.length ?? 0);
  // Elsewhere between nodes: count the text nodes that start before it.
  const point = document.createRange();
  point.setStart(node, offset);
  const last = lastWhere(index.nodes, (text) => point.comparePoint(text, 0) < 0);
  const text = index.nodes[last];
  return text ? (index.starts[last] ?? 0) + text.length : 0;
}

/** The text node and offset `offset` characters in; a start between nodes takes the next. */
function pointIn(index: TextIndex, offset: number, start: boolean): [Node, number] | null {
  const found = lastWhere(index.starts, (at) => (start ? at <= offset : at < offset));
  const node = index.nodes[Math.max(found, 0)];
  const local = offset - (index.starts[Math.max(found, 0)] ?? 0);
  return node && local >= 0 && local <= node.length ? [node, local] : null;
}

/** The element a range selects whole, as an image's does. */
function selectedElement(range: Range): Element | null {
  const node = range.startContainer.childNodes[range.startOffset];
  return node instanceof Element &&
    range.endContainer === range.startContainer &&
    range.endOffset === range.startOffset + 1
    ? node
    : null;
}

function elementPlace({ root, kind }: Scene, element: Element): ElementPlace {
  const item = itemOf(element);
  const page = item && root.contains(item) ? item : null;
  // A page is its own place, however its canvas and text are laid out inside.
  if (page && pageSurface(page, kind) === element) return { item: page.dataset.index ?? "", path: [], tag: "" };
  const from: Element = page ?? root;
  const path: number[] = [];
  for (let node = element; node !== from && node.parentElement; node = node.parentElement) {
    path.unshift([...node.parentElement.children].indexOf(node));
  }
  return { item: page?.dataset.index ?? "", path, tag: element.tagName };
}

function placeOf(scene: Scene, range: Range): Place {
  const text = range.toString();
  const element = selectedElement(range);
  if (!text.trim() && element) return elementPlace(scene, element);
  const item = itemOf(range.startContainer);
  const whole = item && scene.root.contains(item) && item.contains(range.endContainer) ? item : null;
  const index = indexOf(scene, whole ?? scene.root);
  return {
    item: whole?.dataset.index ?? "",
    start: offsetIn(index, range.startContainer, range.startOffset),
    end: offsetIn(index, range.endContainer, range.endOffset),
    text: text.slice(0, MAX_PLACE_CHARS),
  };
}

/** `away`: not on screen now, as a page scrolled off or another view of the file. `missing`: what it marked is gone. */
export type Found = Hit | "away" | "missing";

const pageAt = ({ root }: Scene, item: string) =>
  item === "" ? root : root.querySelector(`${ITEM}[data-index="${CSS.escape(item)}"]`);

function findElement(scene: Scene, place: ElementPlace): Element | "away" | "missing" {
  const page = pageAt(scene, place.item);
  if (!page) return "away";
  if (place.tag === "") return pageSurface(page, scene.kind);
  let element: Element | undefined = page;
  for (const step of place.path) element = element?.children[step];
  if (element?.tagName === place.tag) return element;
  return page.childElementCount === 0 || !page.textContent?.trim() ? "away" : "missing";
}

function findRange(scene: Scene, place: Place): Range | "away" | "missing" {
  const range = document.createRange();
  if ("path" in place) {
    const element = findElement(scene, place);
    if (typeof element === "string") return element;
    range.selectNode(element);
    return range;
  }
  const page = pageAt(scene, place.item);
  if (!page) return "away";
  const index = indexOf(scene, page);
  const span = place.end - place.start;
  const at = (start: number) => {
    const from = pointIn(index, start, true);
    const to = pointIn(index, start + span, false);
    if (!from || !to) return false;
    range.setStart(...from);
    range.setEnd(...to);
    return startsAs(range, place);
  };
  if (at(place.start)) return range;
  // Its text is not drawn yet.
  if (index.length === 0) return "away";
  const start = nearest(index.nodes.map((node) => node.data).join(""), place.text, place.start);
  return start !== null && at(start) ? range : "missing";
}

/** Where `text` is in `whole`, closest to `from`. */
export function nearest(whole: string, text: string, from: number): number | null {
  if (!text.trim()) return null;
  const after = whole.indexOf(text, from);
  const before = whole.lastIndexOf(text, from);
  if (after === -1) return before === -1 ? null : before;
  return before === -1 || after - from <= from - before ? after : before;
}

const startsAs = (range: Range, place: TextPlace) => {
  const text = range.toString();
  return text.length === place.end - place.start && text.startsWith(place.text);
};

/** Whether a range still holds what was marked; removed nodes collapse it onto what is left. */
function holds(range: Range, place: Place): boolean {
  if (!("path" in place)) return startsAs(range, place);
  return selectedElement(range)?.tagName === place.tag && range.startContainer.isConnected;
}

/** Remembers where marks were found, and what was looked for in vain since the page last changed. */
export class PlaceCache {
  private readonly found = new WeakMap<MarkAnchor, Range[]>();
  private readonly missed = new WeakMap<MarkAnchor, { epoch: number; found: "away" | "missing" }>();
  private epoch = 0;

  /** The page's content changed: look again. */
  changed(): void {
    this.epoch++;
  }

  ranges(scene: Scene, anchor: Extract<MarkAnchor, { kind: "text" }>): Range[] | "away" | "missing" {
    const known = this.found.get(anchor);
    if (known?.every((range, index) => holds(range, anchor.places[index]!))) return known;
    return this.once(anchor, () => {
      const ranges: Range[] = [];
      for (const place of anchor.places) {
        const range = findRange(scene, place);
        if (typeof range === "string") return range;
        ranges.push(range);
      }
      this.found.set(anchor, ranges);
      return ranges;
    });
  }

  /** Runs a search, unless it already failed on this content. */
  once<T extends number | Range[]>(anchor: MarkAnchor, search: () => T | "away" | "missing"): T | "away" | "missing" {
    const missed = this.missed.get(anchor);
    if (missed?.epoch === this.epoch) return missed.found;
    const found = search();
    if (typeof found === "string") this.missed.set(anchor, { epoch: this.epoch, found });
    return found;
  }

  remember(anchor: MarkAnchor, hit: Hit): void {
    if (hit.kind === "text") this.found.set(anchor, hit.ranges);
  }
}

/** Finds a mark in what is on screen. */
export function locate(scene: Scene, anchor: MarkAnchor, cache: PlaceCache): Found {
  if (anchor.kind === "web" || anchor.view !== scene.view) return "away";
  switch (anchor.kind) {
    case "lines": {
      const { lines } = scene;
      if (!lines?.count) return "away";
      const first = cache.once(anchor, () => findLines(lines, anchor.first, anchor.last, anchor.text) ?? "missing");
      return typeof first === "string" ? first : { kind: "lines", view: lines, first, last: first + anchor.last - anchor.first };
    }
    case "cells": {
      if (scene.kind !== "sheet" || sheetName(scene.root) !== anchor.sheet) return "away";
      const cells = cellsIn(scene.root, anchor.rows, anchor.columns);
      return cells.length > 0 ? { ...anchor, kind: "cells", cells } : "away";
    }
    case "area": {
      const surface = findElement(scene, anchor.on);
      return typeof surface === "string" ? surface : { kind: "area", surface, box: anchor.box };
    }
    default: {
      const ranges = cache.ranges(scene, anchor);
      return typeof ranges === "string" ? ranges : { kind: "text", ranges };
    }
  }
}
