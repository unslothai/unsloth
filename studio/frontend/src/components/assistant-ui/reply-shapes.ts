// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Element, ElementContent } from "hast";
import { isSignedGalleryMediaUrl, protectedBackendMediaPath } from "../../lib/api-base.ts";
import { isWrittenDate, isYearNumber, runsBackwards } from "../../lib/written-dates.ts";
import {
  asciiDigits,
  decimalMarkOf,
  readWrittenColumns,
  readWrittenNumber,
} from "../../lib/written-numbers.ts";
import { sandboxFileForSrc } from "./sandbox-files.ts";

/** Which ordinary Markdown has a richer form, read from the tree that Streamdown draws. */

// Stands for what has no text, such as an image or a formula, so that no number is read around it.
const NO_TEXT = "\uFFFC";
const RAISED = "⁰¹²³⁴⁵⁶⁷⁸⁹";
const LOWERED = "₀₁₂₃₄₅₆₇₈₉";

function find(node: Element, tag: string): Element | undefined {
  for (const child of node.children) {
    if (child.type !== "element") continue;
    const found = child.tagName === tag ? child : find(child, tag);
    if (found) return found;
  }
  return undefined;
}

/** The TeX of a formula if it is plain text, such as "5.4". */
function formulaText(node: Element): string {
  const [tex] = find(node, "annotation")?.children ?? [];
  return tex?.type === "text" && !/[\\{}^_&]/.test(tex.value) ? tex.value : NO_TEXT;
}

function digits(text: string, of: string): string {
  return text.replace(/[0-9]/g, (digit) => of[Number(digit)] ?? digit);
}

/** The text a reader sees. Raised and lowered digits stay apart from the number beside them. */
export function textOf(node: ElementContent): string {
  if (node.type === "text") return node.value;
  if (node.type !== "element") return "";
  if (node.tagName === "br") return "\n";
  if (node.tagName === "wbr") return "";
  if ([node.properties.className].flat().includes("katex")) return formulaText(node);
  if (node.children.length === 0) return /^(?:t[dhr]|li|p)$/.test(node.tagName) ? "" : NO_TEXT;
  const text = node.children.map(textOf).join("");
  if (node.tagName === "sup") return digits(text, RAISED);
  return node.tagName === "sub" ? digits(text, LOWERED) : text;
}

function elements(node: Element, ...tags: string[]): Element[] {
  return node.children.filter(
    (child): child is Element => child.type === "element" && tags.includes(child.tagName),
  );
}

export type TableCells = { headers: Element[]; rows: Element[][] };

/** The cells of a table with one header row and no merged cells. */
export function cellsOf(table: Element): TableCells | null {
  const rows = elements(table, "thead", "tbody", "tfoot").flatMap((section) =>
    elements(section, "tr").map((row) => ({
      head: section.tagName === "thead",
      cells: elements(row, "td", "th"),
    })),
  );
  const [first, ...rest] = rows;
  if (!first || rest.some((row) => row.head)) return null;
  if (!first.head && !first.cells.every((cell) => cell.tagName === "th")) return null;
  if (first.cells.every((cell) => textOf(cell).trim() === "")) return null;
  const merged = ({ properties }: Element) =>
    Number(properties.colSpan ?? 1) !== 1 || Number(properties.rowSpan ?? 1) !== 1;
  if (rows.some(({ cells }) => cells.length !== first.cells.length || cells.some(merged))) return null;
  return { headers: first.cells, rows: rest.map((row) => row.cells) };
}

/** How many figures a table shows: one row of 2 to 6 short cells, at least one of them a number. Otherwise 0. */
export function figuresIn(table: Element): number {
  const cells = cellsOf(table);
  if (cells?.rows.length !== 1) return 0;
  const [row] = cells.rows;
  if (row.length < 2 || row.length > 6) return 0;
  const short = (cell: Element, most: number) => {
    const text = textOf(cell).trim();
    return text !== "" && [...text].length <= most && !text.includes(NO_TEXT) && !find(cell, "a");
  };
  const fit =
    cells.headers.every((cell) => short(cell, 40)) &&
    row.every((cell) => short(cell, 24)) &&
    row.some((cell) => readWrittenNumber(textOf(cell)) !== null);
  return fit ? row.length : 0;
}

export type ChartSeries = {
  name: string;
  values: number[];
  /** The numbers as the cells write them. */
  texts: string[];
};

/** What is drawn on one scale: up to four columns with one unit. */
export type ChartPanel = { unit: string; series: ChartSeries[] };

export type TableNumbers = {
  labels: string[];
  panels: ChartPanel[];
  /** Where the labels stand along a line: at their own numbers, or one after the other from the oldest date. */
  readonly positions: number[];
  readonly kind: "bars" | "line";
};

const NUMBER_HEADER = /(?:^|[\s_-])(?:ids?|uuid|no\.|nr\.?|n[°º]\.?)$|[#№]$|^(?:编号|編號|序号|序號|番号|번호)$/i;
const CAMEL_CASE_ID = /[a-z]I[dD]$/;
/** Digits that begin with a zero, or 9 and more in a row. */
const ID_DIGITS = /(?<![\d.,'’\u066B\u066C\s])(?:0\d|\d{9})/;
const PANEL_SERIES = 4;
const PANEL_RANGE = 10;

const largest = (values: number[]) => values.reduce((top, value) => Math.max(top, Math.abs(value)), 0);

/** Whether a column still shows on the scale of a panel. */
function fitsScale({ series }: ChartPanel, values: number[]): boolean {
  const tops = [...series.map((other) => largest(other.values)), largest(values)].filter((top) => top > 0);
  return tops.length === 0 || Math.max(...tops) <= PANEL_RANGE * Math.min(...tops);
}

/** The numbers of a table as a chart, or null for a table without any that can be drawn. */
export function chartOf(table: Element, locale: string): TableNumbers | null {
  const cells = cellsOf(table);
  if (!cells || cells.rows.length < 2) return null;
  const plain = (cell: Element) => textOf(cell).replaceAll(NO_TEXT, "").replace(/\s+/g, " ").trim();
  const names = cells.headers.map(plain);
  const columns = names.map((_, at) => cells.rows.map((row) => plain(row[at])));
  const numbers = readWrittenColumns(columns, decimalMarkOf(locale));
  const areIds = (at: number) =>
    NUMBER_HEADER.test(names[at]) ||
    CAMEL_CASE_ID.test(names[at]) ||
    columns[at].some((text) => ID_DIGITS.test(asciiDigits(text)));
  const areYears = (at: number) =>
    columns[at].every((text) => /^\d{4}$/.test(asciiDigits(text))) &&
    numbers[at]?.values.every((value) => isYearNumber(value, locale)) === true;
  const areValues = (at: number) => numbers[at] !== null && !areIds(at) && !areYears(at);

  // A first column that only counts the rows leaves the labels to names beside it.
  const counts = columns[0].every((text, row) => asciiDigits(text).replace(/^#|[.)]$/g, "") === String(row + 1));
  const labelled = counts && names.length > 1 && !areValues(1) ? 1 : 0;
  const panels: ChartPanel[] = [];
  for (let at = labelled + 1; at < names.length; at += 1) {
    const column = numbers[at];
    if (!column || !areValues(at)) continue;
    const { unit, values } = column;
    const added = { name: names[at], values, texts: columns[at] };
    const panel = panels.find(
      (one) => one.unit === unit && one.series.length < PANEL_SERIES && fitsScale(one, values),
    );
    if (panel) panel.series.push(added);
    else panels.push({ unit, series: [added] });
  }
  if (panels.length === 0) return null;

  const labels = columns[labelled];
  const distinct = new Set(labels).size === labels.length;
  const own = distinct ? numbers[labelled]?.values : undefined;
  const steps = own?.slice(1).map((value, before) => Math.sign(value - own[before]));
  const ordered = !areIds(labelled) && steps?.every((step) => step !== 0 && step === steps[0]) === true;
  return {
    labels,
    panels,
    // Both are read when the chart is drawn. The first date ever read takes some 50 ms.
    get positions() {
      if (own) return own;
      const backwards = this.kind === "line" && runsBackwards(labels);
      return labels.map((_, row) => (backwards ? labels.length - 1 - row : row));
    },
    get kind() {
      return ordered || (distinct && labels.every(isWrittenDate)) ? "line" : "bars";
    },
  };
}

/** Where an element stands in its block. Streamdown's blocks compare places too, not elements. */
export function placeOf(node: Element | undefined): string {
  const start = node?.position?.start;
  return start ? `${start.line}:${start.column}` : "";
}

/** The bold text that an item begins with. Around its text can be a paragraph, or a span for its direction. */
function boldStart(item: Element): string | null {
  const first = item.children.find((child) => child.type !== "text" || child.value.trim() !== "");
  if (first?.type !== "element") return null;
  if (first.tagName === "strong") return textOf(first);
  return first.tagName === "p" || first.tagName === "span" ? boldStart(first) : null;
}

export type DatedList = {
  /** The places of its items, in their order. */
  items: readonly string[];
  /** A date is too long for one line beside its text. */
  long: boolean;
};

/** A list of 3 or more items that each start with a bold date or time. */
export function datedListOf(list: Element): DatedList | null {
  const items = elements(list, "li");
  if (items.length < 3) return null;
  // "1969:" and "1969 –" are dates too.
  const dates = items.map((item) => boldStart(item)?.replace(/[\s:：–—-]+$/, ""));
  if (!dates.every(Boolean) || !dates.every((date = "") => isWrittenDate(date))) return null;
  const places = items.map(placeOf);
  if (places.includes("")) return null;
  return { items: places, long: dates.some((date = "") => date.length > 20) };
}

export type GalleryPicture = { src: string; alt: string };

/** An image from Studio's gallery, or the still picture of a gallery video. */
const STUDIO_PICTURE = /\/(?:images\/gallery\/[^/?#]+\/file(?:-signed)?|video\/gallery\/[^/?#]+\/frame)(?:[?#]|$)/;

function isStored(src: string): boolean {
  if (sandboxFileForSrc(src) !== null) return true;
  return (
    STUDIO_PICTURE.test(src) &&
    (protectedBackendMediaPath(src) !== null || isSignedGalleryMediaUrl(src))
  );
}

/** The pictures of a paragraph of 2 or more stored images and nothing else. */
export function galleryOf(paragraph: Element): GalleryPicture[] | null {
  const pictures: GalleryPicture[] = [];
  for (const child of paragraph.children) {
    if (child.type === "text" ? child.value.trim() === "" : child.type === "comment") continue;
    if (child.type !== "element") return null;
    if (child.tagName === "br") continue;
    const { src, alt } = child.properties;
    if (child.tagName !== "img" || typeof src !== "string" || !isStored(src)) return null;
    pictures.push({ src, alt: typeof alt === "string" ? alt : "" });
  }
  return pictures.length >= 2 ? pictures : null;
}
