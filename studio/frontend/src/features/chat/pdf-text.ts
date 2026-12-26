// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { pdfDataOptions } from "../../lib/pdf-data";
import { normalizeExtractedText } from "./extracted-text";

const MAX_COMMENTED_CHARS = 200;

function commentLine(kind: string, author: string, on: string, text: string): string {
  const quote = on.length > MAX_COMMENTED_CHARS ? `${on.slice(0, MAX_COMMENTED_CHARS)}…` : on;
  return `[${kind}${author && ` by ${author}`}${quote && ` on "${quote}"`}: ${text}]`;
}

const PDF_HIDDEN = 2;
const PDF_NOTE_SKIP = new Set(["Popup", "Link", "Widget"]);

function pdfNoteLines(
  annotations: {
    subtype?: string;
    contentsObj?: { str?: string };
    titleObj?: { str?: string };
    overlaidText?: string;
    annotationFlags?: number;
  }[],
  page: number,
): string[] {
  const oneLine = (value: string | undefined) => (value ?? "").replace(/\s+/g, " ").trim();
  return annotations.flatMap(({ subtype, contentsObj, titleObj, overlaidText, annotationFlags = 0 }) => {
    const note = oneLine(contentsObj?.str);
    if (!note || annotationFlags & PDF_HIDDEN || PDF_NOTE_SKIP.has(subtype ?? "")) return [];
    return [commentLine(`Note on page ${page}`, oneLine(titleObj?.str), oneLine(overlaidText), note)];
  });
}

const PDF_NOTE_TYPES = new Set(Array.from({ length: 26 }, (_, index) => index + 1).filter((type) => ![2, 16, 20].includes(type)));

async function pdfNotePages(
  pdf: { getAnnotationsByType?: (types: Set<number>, skip: Set<number>) => Promise<object[]> },
  count: number,
): Promise<number[]> {
  const every = Array.from({ length: count }, (_, index) => index);
  try {
    const found = (await pdf.getAnnotationsByType!(PDF_NOTE_TYPES, new Set())) as { pageIndex?: number }[];
    if (found.some(({ pageIndex }) => pageIndex === undefined)) return every;
    return [...new Set(found.map(({ pageIndex }) => pageIndex!))].sort((a, b) => a - b);
  } catch {
    return every;
  }
}

function pdfFormFieldLines(
  annotations: {
    fieldType?: string;
    fieldName?: string;
    fieldValue?: unknown;
    alternativeText?: string;
    radioButton?: boolean;
    hidden?: boolean;
    password?: boolean;
    options?: { exportValue?: unknown; displayValue?: unknown }[];
  }[],
): string[] {
  const fields = new Map<string, string>();
  for (const {
    fieldType,
    fieldName,
    fieldValue,
    alternativeText,
    radioButton,
    hidden,
    password,
    options,
  } of annotations) {
    const value = [fieldValue]
      .flat()
      .filter((part) => typeof part === "string")
      .map((part) => {
        const shown = options?.find((option) => option.exportValue === part);
        return typeof shown?.displayValue === "string"
          ? shown.displayValue
          : part;
      })
      .join(", ");
    const unchecked = fieldType === "Btn" && value === "Off";
    if (!fieldName || !value.trim() || unchecked || hidden || password) {
      continue;
    }
    // A radio widget's /TU tooltip names one option, not the group's selected value.
    const tooltip = radioButton ? "" : alternativeText;
    const label = tooltip?.replace(/\s+/g, " ").trim() || fieldName;
    fields.set(fieldName, `${label}: ${value}`);
  }
  return [...fields.values()];
}

// The server's OCR_MIN_CHARS: a page number or Bates stamp does not make a scanned page readable.
const SCANNED_PAGE_MAX_CHARS = 16;

type Matrix = [number, number, number, number, number, number];
const multiply = (m: Matrix, n: Matrix): Matrix => [
  m[0] * n[0] + m[2] * n[1],
  m[1] * n[0] + m[3] * n[1],
  m[0] * n[2] + m[2] * n[3],
  m[1] * n[2] + m[3] * n[3],
  m[0] * n[4] + m[2] * n[5] + m[4],
  m[1] * n[4] + m[3] * n[5] + m[5],
];

const compose = (m: Matrix, n: unknown): Matrix =>
  (n as ArrayLike<number> | null | undefined)?.length === 6
    ? multiply(m, Array.from(n as ArrayLike<number>) as Matrix)
    : m;

function* withMatrix(
  OPS: Record<string, number>,
  fnArray: number[],
  argsArray: unknown[][],
): Generator<[fn: number, args: unknown[] | undefined, ctm: Matrix]> {
  const stack: Matrix[] = [];
  let ctm: Matrix = [1, 0, 0, 1, 0, 0];
  for (const [i, fn] of fnArray.entries()) {
    const args = argsArray[i];
    if (fn === OPS.save) stack.push(ctm);
    else if (fn === OPS.restore || fn === OPS.paintFormXObjectEnd) ctm = stack.pop() ?? ctm;
    else if (fn === OPS.transform) ctm = multiply(ctm, args as Matrix);
    else if (fn === OPS.paintFormXObjectBegin) {
      stack.push(ctm);
      ctm = compose(ctm, args?.[0]);
    } else if (fn === OPS.beginAnnotation) {
      // From the page's own space: its rect transform, then its /Matrix. Annotations come last.
      ctm = compose(compose([1, 0, 0, 1, 0, 0], args?.[2]), args?.[3]);
    } else yield [fn, args, ctm];
  }
}

// As the server: a page with text is a scan only under an image covering half of it, not a logo.
function paintsPageImage(
  OPS: Record<string, number>,
  fnArray: number[],
  argsArray: unknown[][],
  [left, bottom, right, top]: number[],
  share: number,
): boolean {
  const images = new Set([OPS.paintImageXObject, OPS.paintInlineImageXObject, OPS.paintImageMaskXObject]);
  for (const [fn, , ctm] of withMatrix(OPS, fnArray, argsArray)) {
    if (!images.has(fn)) continue;
    if (share === 0) return true;
    const xs = [ctm[4], ctm[0] + ctm[4], ctm[2] + ctm[4], ctm[0] + ctm[2] + ctm[4]];
    const ys = [ctm[5], ctm[1] + ctm[5], ctm[3] + ctm[5], ctm[1] + ctm[3] + ctm[5]];
    const width = Math.min(right, Math.max(...xs)) - Math.max(left, Math.min(...xs));
    const height = Math.min(top, Math.max(...ys)) - Math.max(bottom, Math.min(...ys));
    if (width > 0 && height > 0 && width * height >= (right - left) * (top - bottom) * share) return true;
  }
  return false;
}

// An upright rule at x = `at` running from y = `from` to `to`, or a flat one at y = `at` from x = `from` to `to`.
type PdfRule = { at: number; from: number; to: number };
type PdfRules = { upright: PdfRule[]; flat: PdfRule[] };
type PdfRow = { bounds: number[]; bottom: number; top: number; cells: string[]; line: number };

// Stands for one table row while the text around it is normalized.
const PDF_ROW_MARK = "\u0000";
// Edges this close are one border: a thick or doubled rule, or two cells' sides. A wider filled shape is a background.
const PDF_RULE_NEAR = 3;

const nearPdfRules = (a: number[], b: number[]) =>
  a.length === b.length && a.every((x, i) => Math.abs(x - b[i]!) <= PDF_RULE_NEAR);

/** The rules a page draws: the straight edges of stroked paths, and filled bars, sorted by `at`. */
function pdfRules(OPS: Record<string, number>, fnArray: number[], argsArray: unknown[][]): PdfRules {
  const upright: PdfRule[] = [];
  const flat: PdfRule[] = [];
  const strokes = new Set([
    OPS.stroke,
    OPS.closeStroke,
    OPS.fillStroke,
    OPS.eoFillStroke,
    OPS.closeFillStroke,
    OPS.closeEOFillStroke,
  ]);
  const rule = (left: number, bottom: number, right: number, top: number, within: number) => {
    if (right - left <= within) upright.push({ at: (left + right) / 2, from: bottom, to: top });
    if (top - bottom <= within) flat.push({ at: (bottom + top) / 2, from: left, to: right });
  };
  for (const [fn, args, m] of withMatrix(OPS, fnArray, argsArray)) {
    // pdf.js 5 lists a path as [the operator that paints it, [draw codes and points], bounds].
    const paint = fn === OPS.constructPath ? (args?.[0] as number) : undefined;
    const stroked = strokes.has(paint!);
    const painted = stroked || paint === OPS.fill || paint === OPS.eoFill;
    const path = painted ? (args?.[1] as ArrayLike<number>[] | null)?.[0] : null;
    if (!path) continue;
    const edge = (a: number[], b: number[]) =>
      rule(Math.min(a[0]!, b[0]!), Math.min(a[1]!, b[1]!), Math.max(a[0]!, b[0]!), Math.max(a[1]!, b[1]!), 0.5);
    let start = [0, 0];
    let at = start;
    // The shape being drawn, as left, bottom, right, top.
    let shape: number[] | null = null;
    const fill = () => {
      if (shape && !stroked) rule(shape[0]!, shape[1]!, shape[2]!, shape[3]!, PDF_RULE_NEAR);
      shape = null;
    };
    for (let i = 0; i < path.length; ) {
      // 0 moves, 1 draws a line, 2 and 3 draw curves past two and one control points, 4 closes the shape.
      const code = path[i++];
      if (code === 4) {
        if (stroked) edge(at, start);
        at = start;
        continue;
      }
      if (code !== 0 && code !== 1 && code !== 2 && code !== 3) break;
      if (code === 0) fill();
      let to = at;
      for (let points = code === 2 ? 3 : code === 3 ? 2 : 1; points > 0; points--, i += 2) {
        to = [m[0] * path[i]! + m[2] * path[i + 1]! + m[4], m[1] * path[i]! + m[3] * path[i + 1]! + m[5]];
        const [left, bottom, right, top]: number[] = shape ?? [to[0]!, to[1]!, to[0]!, to[1]!];
        shape = [Math.min(left!, to[0]!), Math.min(bottom!, to[1]!), Math.max(right!, to[0]!), Math.max(top!, to[1]!)];
      }
      if (code === 1 && stroked) edge(at, to);
      else if (code === 0) start = to;
      at = to;
    }
    fill();
  }
  // Chrome paints dashed borders as subpaths and dotted borders as separate fills.
  const joinDashes = (rules: PdfRule[]): PdfRule[] => {
    const joined: PdfRule[] = [];
    for (const rule of rules.sort((a, b) => a.at - b.at || a.from - b.from)) {
      if (rule.to <= rule.from) continue;
      const prev = joined.at(-1);
      if (prev && prev.at === rule.at && rule.from <= prev.to + PDF_RULE_NEAR) {
        prev.to = Math.max(prev.to, rule.to);
      } else {
        joined.push(rule);
      }
    }
    return joined;
  };
  return { upright: joinDashes(upright), flat: joinDashes(flat) };
}

type PdfTextItem = { str: string; font: string; x: number; y: number; width: number; height: number; dir: string; hasEOL: boolean; forward: boolean };

// The letters and vowel marks of right-to-left scripts.
const RTL_TEXT = /(?=[\p{L}\p{M}])[\u0590-\u08ff\ufb1d-\ufdff\ufe70-\ufeff\u{10800}-\u{10fff}\u{1e800}-\u{1efff}]/gu;
const LETTER = /\p{L}/gu;
// The characters that right-to-left text leaves in place beside digits: bidi classes ES, CS and ET.
const NUMBER = /[-+\u2212±∓#\p{Sc}]?\p{N}+(?:[-+\u2212⁺⁻₊₋±.,:/\u2044°′″\u00a0\u066b\u066c]+\p{N}+)*[%٪‰‱°′″‴\p{Sc}]*/u;
const WHOLE_NUMBER = new RegExp(`^${NUMBER.source}$`, "u");
const NUMBER_OR_CHAR = new RegExp(`${NUMBER.source}|[^]`, "gu");
const MIRRORED = "()[]{}<>«»‹›≤≥≦≧⩽⩾≪≫";

type PdfPiece = PdfTextItem & { kind: "rtl" | "ltr" | "number" | "mark" | "other" };

function pdfPiece(item: PdfTextItem): PdfPiece {
  const has = (pattern: RegExp) => item.str.search(pattern) >= 0;
  const kind = has(/^\s*[\p{M}\0]+\s*$/u) ? "mark" : has(RTL_TEXT) ? "rtl" : has(LETTER) ? "ltr" : has(NUMBER) ? "number" : "other";
  return { ...item, kind, hasEOL: false };
}

/** Whether `next` is drawn after `piece`, on its line and to its right, within `reach` times the type's height. */
function drawnAfter(piece: PdfPiece, next: PdfPiece, reach: number): boolean {
  const em = Math.max(piece.height, next.height);
  const gap = next.x - piece.x - piece.width;
  const rise = Math.abs(next.y - piece.y);
  if (!next.forward || gap > em * reach) return false;
  // A vowel mark has no width: it hangs over its letter, which is drawn after it.
  return piece.width && next.width ? next.x > piece.x && rise < em * 0.7 : gap > -em && rise < em;
}

/** Pieces that stand from left to right, in the order a right-to-left line is read. A left-to-right phrase and a
 *  number in it keep their own order. `turn`: a bracket is listed as it looks, which faces the other way. */
function rightToLeft(pieces: PdfPiece[], turn: boolean): PdfPiece[] {
  const is = (index: number, ...kinds: PdfPiece["kind"][]) => index < pieces.length && kinds.includes(pieces[index]!.kind);
  const words: PdfPiece[][] = [];
  // Where the next right-to-left piece stands, and whether a left-to-right word comes before it.
  let stop = 0;
  let phrase = false;
  // In the font of its digits, a sign in a piece of its own is one that right-to-left order has moved.
  const isSign = (sign: number, digits: number, signs: RegExp) =>
    Math.max(sign, digits) < stop &&
    signs.test(pieces[sign]!.str) &&
    WHOLE_NUMBER.test(pieces[digits]!.str) &&
    pieces[sign]!.font !== pieces[digits]!.font;
  for (let start = 0, end = 0; start < pieces.length; start = end) {
    if (start >= stop) {
      phrase = false;
      for (stop = start; is(stop, "ltr", "number", "other"); stop++) phrase ||= is(stop, "ltr");
    }
    const piece = pieces[start]!;
    end = start + 1;
    if (phrase && !is(start, "other")) for (end = stop; is(end - 1, "other"); ) end--;
    else {
      const first = isSign(start, end, /^[\u2212±∓#\p{Sc}]$/u) ? end : start;
      if (is(first, "number")) {
        // One number can be drawn in several pieces.
        for (let next = (end = first + 1); next < stop; end = ++next) {
          if (/^[.,:/\u2044\u066b\u066c]$/.test(pieces[next]!.str) || isSign(next, next - 1, /^[\u2212⁺⁻₊₋°′″]$/)) next++;
          if (!is(next, "number")) break;
        }
        if (isSign(end, end - 1, /^[%٪‰‱°′″‴\p{Sc}]$/u)) end++;
      }
    }
    if (end === start + 1 && (is(start, "other") || (is(start, "number") && piece.dir === "ltr"))) {
      const parts = piece.str.match(NUMBER_OR_CHAR) ?? [];
      const str = parts.map((part) => (turn && MIRRORED[MIRRORED.indexOf(part) ^ 1]) || part).reverse().join("");
      words.push([{ ...piece, str }]);
    } else words.push(pieces.slice(start, end));
  }
  return words.reverse().flat();
}

/** Chrome, InDesign and others draw a right-to-left line from left to right, piece by piece. pdf.js turns the
 *  letters inside each piece around but lists the pieces as they are drawn. */
function pdfReadingOrder(page: PdfTextItem[]): PdfTextItem[] {
  const all = page.map(({ str }) => str).join("");
  const letters = all.match(RTL_TEXT)?.length ?? 0;
  if (!letters) return page;
  const rtlPage = letters * 2 > (all.match(LETTER)?.length ?? 0);
  // Justified words can stand as far apart as the columns of a table, which a line without right-to-left words gives away.
  // Words further apart than that are no row: a page number and a date in two corners.
  const lines: PdfPiece[][] = [[]];
  for (const item of page) {
    if (item.str.trim()) lines.at(-1)!.push(pdfPiece(item));
    if (item.hasEOL) lines.push([]);
  }
  const isColumn = (word: PdfPiece, next?: PdfPiece) => next && !drawnAfter(word, next, 0.75) && drawnAfter(word, next, 12);
  const table = lines.some((line) => line.every(({ kind }) => kind !== "rtl") && line.some((word, i) => isColumn(word, line[i + 1])));
  const reach = rtlPage && !table ? 4 : 0.75;
  // Runs drawn from left to right, each from its first word to its last, and between them the gaps and line ends.
  const runs: PdfPiece[][] = [];
  // Cells of a left-to-right row: a number at the right end of one is the next cell, not the start of its text.
  const cells = new Set<PdfPiece[]>();
  let last: PdfPiece | undefined;
  let before: PdfPiece | undefined;
  let gap: PdfPiece[] = [];
  for (const item of page) {
    const piece = pdfPiece(item);
    if (item.str.trim()) {
      if (!rtlPage && last) {
        // Right-to-left text has the space before its comma as drawn, so this comma parts two items of a list.
        if (last.kind === "other" && /[,;]\s+$/.test([last, ...gap].map(({ str }) => str).join(""))) last.kind = "ltr";
        // Words drawn from right to left: the last one is not beside what stands past the one before it.
        if (before && last.x + last.width < before.x + last.height * 0.1 && before.x < piece.x) last = undefined;
      }
      const run = last && drawnAfter(last, piece, reach) ? runs.at(-1)! : [];
      if (!run.length) {
        before = last;
        if (!rtlPage && last?.kind === "ltr") cells.add(run);
      }
      const mark = run.at(-1);
      if (!run.length) runs.push(gap, run);
      else if (mark?.kind !== "mark" || piece.kind === "mark") run.push(...gap);
      // A gap between a mark and its letter is a space only if the mark is listed with one. It comes before both.
      else if (mark.str !== mark.str.trim()) run.splice(-1, 1, ...gap, { ...mark, str: mark.str.trim() });
      run.push(piece);
      gap = [];
      if (piece.kind !== "mark" || !last || last.kind === "mark") last = piece;
    } else gap.push(piece);
    if (item.hasEOL) {
      gap.push({ ...piece, str: "", hasEOL: true });
      last = before = undefined;
    }
  }
  runs.push(gap);
  const edges = runs.flatMap((run) => (run[0]?.str.trim() ? [[run[0].x, run.at(-1)!.x + run.at(-1)!.width] as const] : []));
  const left = Math.min(...edges.map(([start]) => start));
  const right = Math.max(...edges.map(([, end]) => end));
  // A left-to-right line on a right-to-left page has mostly left-to-right letters and starts where others start.
  const isLtrLine = (run: PdfPiece[]) => {
    const line = run.map(({ str }) => str).join("");
    if ((line.match(RTL_TEXT)?.length ?? 0) * 2 >= (line.match(LETTER)?.length ?? 0)) return false;
    const start = run[0]!.x;
    const end = run.at(-1)!.x + run.at(-1)!.width;
    const starts = edges.filter(([x]) => Math.abs(x - start) < 1).length;
    const ends = edges.filter(([, x]) => Math.abs(x - end) < 1).length;
    return starts === ends ? start - left + run[0]!.height < right - end : starts > ends;
  };
  const read = (turn: boolean) =>
    runs.flatMap((run) => {
      const whole = (!cells.has(run) && run.every((piece) => piece.kind !== "ltr")) || (rtlPage && !isLtrLine(run));
      const pieces: PdfPiece[] = [];
      for (let start = 0, end = 0; start < run.length; start = end) {
        end = whole ? run.length : start + 1;
        for (let i = end; run[start]!.kind === "rtl" && i < run.length && run[i]!.kind !== "ltr"; i++) {
          if (run[i]!.kind === "rtl") end = i + 1;
        }
        const part = run.slice(start, end);
        const words = part.filter(({ str, kind }) => str.trim() && kind !== "mark");
        const turned = words.length > 1 && words.some(({ kind }) => kind === "rtl");
        pieces.push(...(turned ? rightToLeft(part, turn) : part));
      }
      return pieces;
    });
  // Some files list a bracket as it looks on the page, others as it was typed. It faces the words it holds.
  const facing = (pieces: PdfPiece[]) =>
    pieces
      .map(({ str, hasEOL }) => str + (hasEOL ? "\n" : ""))
      .join("")
      .match(/(?<![\p{L}\p{N}])[([{<«‹]\S|\S[)\]}>»›](?![\p{L}\p{N}])/gu)?.length ?? 0;
  const [plain, turned] = [read(false), read(true)];
  return facing(plain) > facing(turned) ? plain : turned;
}

const CURRENCY = String.raw`(?:\p{Sc}|EUR|USD|GBP|CHF|SEK|NOK|DKK|PLN|R\$|kr\.?|Fr\.?|zł)`;
const AMOUNT = new RegExp(
  String.raw`^\(?[-+\u2212]?\s*(?:${CURRENCY}\s*)?[-+\u2212]?\d{1,3}(?:[ ,.\u00a0]?\d{3})*` +
    String.raw`(?:[.,](?:\d{1,2}|[-\u2013]{1,2}))?(?:\s*${CURRENCY})?\)?[-*+]?$`,
  "u",
);
const GROUPED = /(?<=\d)[ ,.\u00a0](?=\d{3}(?!\d))/g;
const NOT_GIVEN = /^\s*n\/?a\s*$/i;
const VALUE = new RegExp(`[\\p{N}\\p{Pd}]|${NOT_GIVEN.source}`, "iu");

type PdfLine = { items: PdfTextItem[]; text: string; left: number; right: number; y: number; em: number; kind?: "amount" | "name" };

type Extent = { left: number; right: number };
const extent = (lines: Extent[]): Extent => ({
  left: Math.min(...lines.map(({ left }) => left)),
  right: Math.max(...lines.map(({ right }) => right)),
});
const meets = (a: Extent, b: Extent) => a.left < b.right && a.right > b.left;

/** Canva and others draw the names of a list as one block of text and its prices as another, so the prices follow as
 *  a bare list. Each goes behind the name on its printed line; a list that leaves any doubt stays as it is drawn. */
function amountsBesideNames(page: PdfTextItem[], flat: PdfRule[] = []): PdfTextItem[] {
  if (page.some(({ str }) => str.search(RTL_TEXT) >= 0)) return page;
  const lines: PdfLine[] = [];
  let line: PdfLine | undefined;
  for (const item of page) {
    const isBlank = !item.str.trim();
    if (!isBlank && line?.em && Math.abs(item.y - line.y) > Math.max(item.height, line.em) * 0.5) line = undefined;
    if (!line) lines.push((line = { items: [], text: "", left: 0, right: -Infinity, y: 0, em: 0 }));
    line.items.push(item);
    line.text += (!isBlank && item.x - line.right > item.height * 0.3 ? " " : "") + item.str;
    if (!isBlank) {
      if (!line.em) Object.assign(line, { left: item.x, y: item.y, em: item.height });
      line.right = Math.max(line.right, item.x + item.width);
    }
    if (item.hasEOL) line = undefined;
  }
  const words = lines.filter((l) => l.em);
  const runs: PdfLine[][] = [[]];
  for (const l of words) {
    if (l.items.every((item) => !item.str.trim() || (item.dir === "ltr" && item.forward))) {
      l.kind = AMOUNT.test(l.text.trim()) ? "amount" : /\p{L}.*\p{L}/su.test(l.text) && !NOT_GIVEN.test(l.text) ? "name" : undefined;
    }
    const above = runs.at(-1)!.at(-1);
    const [left, right] = above ? [l.left - above.left, l.right - above.right] : [0, 0];
    const isUnder = above && l.y < above.y && Math.min(Math.abs(left), Math.abs(right), Math.abs(left + right) / 2) < l.em * 0.3;
    if (l.kind !== "amount" || !isUnder) runs.push([]);
    if (l.kind === "amount") runs.at(-1)!.push(l);
  }
  const lists = runs.filter((run) => run.length > 2);
  if (!lists.length) return page;

  const byHeight = [...words].sort((a, b) => a.y - b.y);
  const firstFrom = (y: number) => {
    let [low, high] = [0, byHeight.length];
    while (low < high) {
      const middle = (low + high) >> 1;
      if (byHeight[middle]!.y < y) low = middle + 1;
      else high = middle;
    }
    return low;
  };
  // More pieces than that are no row of a list.
  const rowOf = (l: PdfLine, reach: number) => {
    const [from, to] = [firstFrom(l.y - l.em * reach), firstFrom(l.y + l.em * reach)];
    return to - from > 200 ? [] : byHeight.slice(from, to).sort((a, b) => a.left - b.left);
  };
  const isBefore = (a: PdfLine, b: PdfLine) => a.right <= b.left + b.em * 0.3;
  const namesBefore = (l: PdfLine, row: PdfLine[]) => {
    const names = row.filter((other) => other.kind === "name" && isBefore(other, l));
    const nearest = Math.max(...names.map(({ right }) => right));
    const column = names.find(({ right }) => right === nearest);
    return names.filter(({ right }) => right > column!.left).sort((a, b) => Math.abs(a.y - l.y) - Math.abs(b.y - l.y));
  };
  // Rules over and under an amount and its neighbour that both end before the name are those of a table the name is not in.
  const isApart = (l: PdfLine, name: PdfLine, row: PdfLine[]) => {
    const across = flat.filter((rule) => rule.from <= l.left && rule.to >= l.right);
    const nearest = [across.filter((rule) => rule.at <= l.y).at(-1), across.find((rule) => rule.at > l.y)];
    return nearest.every(
      (rule) =>
        rule && (rule.from > name.left || rule.to < name.right) &&
        row.some((other) => other !== l && other.left >= rule.from && other.right <= rule.to),
    );
  };
  const place = (l: PdfLine) => {
    const row = rowOf(l, 0.4);
    const name = namesBefore(l, row)[0];
    // A price between a dish and the smaller line under it could stand behind either.
    const isBetween = rowOf(l, 0.8).some(
      (other) =>
        name && other.y !== name.y && other.kind === "name" && other.left < name.right && other.right > name.left &&
        Math.abs(other.y - l.y) - Math.abs(name.y - l.y) < l.em * 0.3,
    );
    return { name: isBetween || (name && isApart(l, name, row)) ? undefined : name, next: row.find((other) => other !== l && isBefore(l, other)), last: row.slice(-2) };
  };
  const places = new Map(words.flatMap((l) => (l.kind === "amount" ? [[l, place(l)] as const] : [])));
  const nameOf = (l: PdfLine) => places.get(l)!.name!;
  // Whether this page prints its amounts before their names, like "£5 Manicure".
  let first = 0;
  for (const { name, next } of places.values()) {
    if (!name && next?.kind === "name") first++;
    else if (name && !next) first--;
  }
  const isListOfNames = (list: PdfLine[]) => {
    const names = list.flatMap((l) => places.get(l)!.name ?? []);
    if (names.length < list.length) return false;
    const rise = list.map((l, i) => (l.y - names[i]!.y) / l.em);
    const isEven = rise.every((r, i) => !i || Math.abs(r - rise[i - 1]!) < 0.2) && Math.max(...rise) - Math.min(...rise) < 0.4;
    if (!isEven && rise.some((r) => Math.abs(r) > 0.3)) return false;
    const share = (test: (l: PdfLine, index: number) => boolean) => list.filter(test).length / list.length;
    // The scale of a chart and the line numbers of a page count on in even steps, or in powers of ten.
    const value = list.map((l) => Number(l.text.replace(GROUPED, "").replace(",", ".").replace(/[\u2212\u2013]/g, "-").replace(/[^\d.-]/g, "")));
    const step = value[1]! - value[0]!;
    const isEvenScale = step && value.every((v, i) => !i || Math.abs(v - value[i - 1]! - step) < 1e-6);
    const isLogScale =
      new Set(list.map((l) => l.text.trim())).size === list.length && list.every((l) => /^0*10*$/.test(l.text.replace(/\D/g, "")));
    if (!/\p{Sc}/u.test(list[0]!.text) && (isEvenScale || isLogScale)) return false;
    // A number close to the words on its right can be theirs: a form number and its title.
    const leads = (l: PdfLine) => {
      const { next } = places.get(l)!;
      return /^\d+$/.test(l.text.trim()) && next?.kind === "name" && next.left - l.right < l.em * 4;
    };
    const endsInName = (l: PdfLine) => {
      const { name, last: [before, end] } = places.get(l)!;
      if (before?.kind !== "amount" || end?.kind !== "name") return false;
      return first >= 0 || end.left - before.right < before.left - name!.right;
    };
    // Lines of running text beside a column of numbers start in lower case.
    const isProse = (_: PdfLine, i: number) => /^[^\p{L}\p{N}]*\p{Ll}/u.test(names[i]!.text);
    return share(leads) < 0.5 && share(endsInName) < 0.5 && share(isProse) < 1 / 3;
  };
  const kept = new Set(lists.filter(isListOfNames));
  const listed = new Set([...kept].flat());
  // A list moves whole or not at all: part of a row's amounts would pass for all of them.
  const listsOf = new Map<PdfLine, PdfLine[][]>();
  for (const list of kept) for (const l of list) listsOf.set(nameOf(l), [...(listsOf.get(nameOf(l)) ?? []), list]);
  const unsure: PdfLine[] = [];
  for (const l of kept.size ? words : []) {
    if (l.kind === "name" || listed.has(l) || !VALUE.test(l.text)) continue;
    unsure.push(...namesBefore(l, rowOf(l, 0.8)).filter((name) => Math.abs(name.y - l.y) < name.em * 0.8));
  }
  // An empty cell draws nothing, so beside a column that has one the other price of its row could be of either.
  for (const list of kept) {
    const x = extent(list);
    // From the names to the prices: words in the column of the prices, like "Free", are a price and no name.
    const row = extent([...list, ...list.map(nameOf)]);
    const steps = list.slice(1).map((l, i) => list[i]!.y - l.y).sort((a, b) => a - b);
    // Rows further away than that are another part of the page.
    const reach = steps[steps.length >> 1]! * 1.9;
    const [top, bottom, em] = [list[0]!.y + reach, list.at(-1)!.y - reach, list[0]!.em];
    const near = byHeight.slice(firstFrom(bottom - em), firstFrom(top + em)).filter((l) => places.get(l)?.name);
    const priced = new Set(near.filter((l) => meets(l, x)).map(nameOf));
    const alone = near.filter((l) => l.y > bottom && l.y < top && !priced.has(nameOf(l)) && meets(nameOf(l), row));
    if (alone.length) for (const l of [...list, ...alone]) unsure.push(nameOf(l));
  }
  // Behind a name the prices read left to right, but the headings of their columns keep the order they are read in.
  const lastOf = new Map<PdfLine, PdfLine>();
  for (const l of listed) {
    if (l.left < (lastOf.get(nameOf(l))?.left ?? -Infinity)) unsure.push(nameOf(l));
    lastOf.set(nameOf(l), l);
  }
  for (let name = unsure.pop(); name; name = unsure.pop()) {
    for (const list of listsOf.get(name) ?? []) if (kept.delete(list)) unsure.push(...list.map(nameOf));
  }
  if (!kept.size) return page;
  const gone = new Set([...kept].flat());
  const moved = new Map<PdfLine, PdfLine[]>();
  for (const l of gone) moved.set(nameOf(l), [...(moved.get(nameOf(l)) ?? []), l]);
  let isOpen = false;
  return lines.flatMap((l) => {
    const last = l.items.at(-1)!;
    const end = { ...last, str: "", hasEOL: true };
    const wasOpen = isOpen;
    isOpen = !gone.has(l) && !last.hasEOL;
    if (gone.has(l)) return wasOpen ? [end] : [];
    const amounts = moved.get(l)?.sort((a, b) => a.left - b.left);
    if (!amounts) return l.items;
    isOpen = false;
    const kept = [l, ...amounts].flatMap(({ items }) => [...items.map((item) => ({ ...item, hasEOL: false })), { ...last, str: " ", hasEOL: false }]);
    return [...kept.slice(0, -1), end];
  });
}

/** A printed line as a row of a ruled table: each piece of its text in the cell whose four rules enclose it.
 *  Null unless every piece sits in such a cell and the cells share one rule above and one below. */
function pdfTableRow(line: PdfTextItem[], { upright, flat }: PdfRules): Omit<PdfRow, "line"> | null {
  const words = line.filter((item) => item.str.trim());
  const em = Math.max(0, ...words.map((item) => item.height));
  if (!em || words.some((item) => item.dir !== "ltr" || !item.forward)) return null;
  const y = words[0]!.y;
  const bounds: number[] = [];
  // A rule shorter than the type is a glyph's stem or a tick mark, not the side of a cell.
  for (const { at } of upright.filter((rule) => rule.from <= y && y <= rule.to && rule.to - rule.from >= em)) {
    if (!bounds.length || at - bounds.at(-1)! > PDF_RULE_NEAR) bounds.push(at);
  }
  const cells = bounds.slice(1).map(() => "");
  let last = -1;
  let between = "";
  for (const item of line) {
    if (!item.str.trim()) {
      between += item.str;
      continue;
    }
    // Placed before neighbours are joined: in a tight table the gap across a rule is no wider than a space.
    const slot = bounds.filter((x) => x <= item.x).length - 1;
    if (slot < 0 || slot >= cells.length || item.x + item.width > bounds[slot + 1]!) return null;
    cells[slot] += (slot === last ? between : " ") + item.str;
    last = slot;
    between = "";
  }
  const below = flat.findIndex((rule) => rule.at >= y);
  const above = flat.findIndex((rule) => rule.at > y);
  const enclosure = (i: number): [number, number] => {
    const across = (rule: PdfRule) =>
      rule.from <= bounds[i]! + PDF_RULE_NEAR && rule.to >= bounds[i + 1]! - PDF_RULE_NEAR;
    // Walk out from the line to the nearest rule across the cell: a whole-page scan per cell freezes a dense sheet.
    let down = (below < 0 ? flat.length : below) - 1;
    while (down >= 0 && !across(flat[down]!)) down--;
    let up = above < 0 ? flat.length : above;
    while (up < flat.length && !across(flat[up]!)) up++;
    return [flat[down]?.at ?? -Infinity, flat[up]?.at ?? Infinity];
  };
  let first = cells.findIndex(Boolean);
  if (first < 0) return null;
  let end = first + 1;
  const [bottom, top] = enclosure(first);
  if (!Number.isFinite(bottom + top)) return null;
  // Walk from the text to the table sides, not to unrelated uprights elsewhere on the page.
  for (const step of [-1, 1]) {
    for (let i = step < 0 ? first - 1 : end; i >= 0 && i < cells.length; i += step) {
      const [under, over] = enclosure(i);
      if (under === -Infinity && over === Infinity) break;
      // A partially enclosed cell or one spanning rows makes the row ambiguous.
      if (Math.abs(under - bottom) > PDF_RULE_NEAR || Math.abs(over - top) > PDF_RULE_NEAR) return null;
      if (step < 0) first = i;
      else end = i + 1;
    }
  }
  if (end - first < 2 || cells.slice(end).some(Boolean)) return null;
  return {
    bounds: bounds.slice(first, end + 1),
    bottom,
    top,
    cells: cells.slice(first, end).map((text) => text.replace(/\s+/g, " ").trim()),
  };
}

/** The plain join of a page's items, except that each row of a ruled table with an empty cell, which the join
 *  would drop, becomes PDF_ROW_MARK and goes to `rows` with a tab per column. A table is rows stacked between the
 *  same upright rules, one with every cell filled. `listRules` runs only for a page with a line in two pieces. */
async function pdfPageText(
  page: PdfTextItem[],
  rows: string[],
  listRules: () => Promise<PdfRules | null>,
): Promise<string> {
  const lines: PdfTextItem[][] = [[]];
  for (const item of page) {
    lines.at(-1)!.push(item);
    if (item.hasEOL) lines.push([]);
  }
  const text = lines.map((line) => line.map(({ str, hasEOL }) => str + (hasEOL ? "\n" : "")).join(""));
  const words = lines.map((line) => line.filter((item) => item.str.trim()));
  const rules = words.some((line) => line.length > 1) ? await listRules() : null;
  if (!rules) return text.join("");
  const grid = lines
    .flatMap((line, index): PdfRow[] => {
      const row = pdfTableRow(line, rules);
      return row ? [{ ...row, line: index }] : [];
    })
    .sort((a, b) => b.top - a.top);
  const tabbed = new Map<number, string>();
  while (grid.length) {
    const table = [grid.shift()!];
    for (let i = 0; i < grid.length; i++) {
      const under = table.at(-1)!;
      if (nearPdfRules([...grid[i]!.bounds, grid[i]!.top], [...under.bounds, under.bottom])) {
        table.push(...grid.splice(i--, 1));
      }
    }
    const { bounds, top } = table[0]!;
    const { bottom } = table.at(-1)!;
    const held = new Set(table.map((row) => row.line));
    // Other text inside the outline leaves the rows uncertain: a merged cell's, or a second printed line between
    // the same rules, which may be a wrapped cell or another row with no rule over it.
    const stray = words.some(
      (line, index) =>
        !held.has(index) &&
        line.some(
          (item) => item.y > bottom && item.y < top && item.x < bounds.at(-1)! && item.x + item.width > bounds[0]!,
        ),
    );
    const full = table.filter((row) => row.cells.every(Boolean)).length;
    if (stray || !full || full === table.length) continue;
    for (const row of table) {
      text[row.line] = PDF_ROW_MARK + (lines[row.line]!.at(-1)?.hasEOL ? "\n" : "");
      tabbed.set(row.line, row.cells.join("\t"));
    }
  }
  // Each mark takes the row at the same place in `rows`, so rows go in the order their marks stand in the text.
  for (const line of [...tabbed.keys()].sort((a, b) => a - b)) rows.push(tabbed.get(line)!);
  return text.join("");
}

const withPageNumbers = (pages: string[]): string =>
  pages
    .map((text, index) => (text.trim() ? `## Page ${index + 1}\n\n${text}` : text))
    .join("\n\n");

export type PdfText = { text: string; notes: string; hasScannedPage: boolean };

/** Runs in a worker where one can start (read-pdf.ts), so it uses nothing of the page. */
export async function readPdfText(file: Blob, password?: string): Promise<PdfText> {
  const [{ getDocumentProxy, getResolvedPDFJS }, buffer] = await Promise.all([
    import("unpdf"),
    file.arrayBuffer().then((bytes) => new Uint8Array(bytes)),
  ]);
  const { cMapUrl, cMapPacked } = pdfDataOptions();
  const pdf = await getDocumentProxy(buffer, { cMapUrl, cMapPacked, ...(password ? { password } : {}) });
  let pages: string[];
  let tabled: string[] = [];
  const rows: string[] = [];
  let notes: string[] = [];
  let hasScannedPage = false;
  try {
    // Keep the text matrix: a 180° baseline still has dir="ltr", but its columns run toward decreasing x.
    const items = await Promise.all(Array.from({ length: pdf.numPages }, async (_, index) => {
      const page = await pdf.getPage(index + 1);
      const content = await page.getTextContent();
      return pdfReadingOrder(content.items.flatMap((item): PdfTextItem[] => {
        if (!("str" in item)) return [];
        const { str, fontName: font, width, height, dir, hasEOL, transform } = item;
        return [{ str, font, width, height, dir, hasEOL, x: transform[4]!, y: transform[5]!, forward: transform[0]! > 0 }];
      }));
    }));
    const listRules = async (index: number) => {
      const [{ OPS }, proxy] = await Promise.all([getResolvedPDFJS(), pdf.getPage(index + 1)]);
      const { fnArray, argsArray } = await proxy.getOperatorList();
      // Else the page holds its decoded images until the document closes.
      proxy.cleanup();
      return pdfRules(OPS, fnArray, argsArray);
    };
    // One page at a time: listing a page's operators decodes its images.
    for (const [index, page] of items.entries()) {
      if (amountsBesideNames(page) === page) continue;
      items[index] = amountsBesideNames(page, (await listRules(index).catch(() => null))?.flat);
    }
    const text = items.map((page) =>
      page.map(({ str, hasEOL }) => str + (hasEOL ? "\n" : "")).join(""),
    );
    // getAnnotations re-reads the text under each link, so only forms call it
    const hasFields = await pdf.getFieldObjects().then(Boolean, () => false);
    const fields = await Promise.all(
      text.map(async (_, index) => {
        const annotations = hasFields
          ? await pdf
              .getPage(index + 1)
              .then((page) => page.getAnnotations())
              .catch(() => [])
          : [];
        return pdfFormFieldLines(annotations);
      }),
    );
    const withFields = (source: string[]) =>
      source.map((pageText, index) => [pageText, ...fields[index]!].filter(Boolean).join("\n"));
    pages = withFields(text);
    // A scan's header or footer sits in the top or bottom tenth; any body text, even a slide title, means typed.
    const candidates = await Promise.all(
      items.map(async (page, index) => {
        const { view, rotate } = await pdf.getPage(index + 1);
        // On a /Rotate 90 or 270 page the visual top and bottom are the x edges.
        const sideways = rotate % 180 === 90;
        const [low, high] = sideways ? [view[0]!, view[2]!] : [view[1]!, view[3]!];
        const margin = (high - low) * 0.1;
        const hasBody = page.some(
          (item) =>
            (sideways ? item.x : item.y) > low + margin &&
            (sideways ? item.x : item.y) < high - margin &&
            item.str.trim(),
        );
        return text[index]!.trim().length < SCANNED_PAGE_MAX_CHARS || !hasBody ? [index] : [];
      }),
    ).then((indexes) => indexes.flat());
    if (candidates.length) {
      const { OPS } = await getResolvedPDFJS();
      // Sequential, stopping at the first: listing a page's operators decodes its images.
      for (const index of candidates) {
        const page = await pdf.getPage(index + 1);
        hasScannedPage = await page
          .getOperatorList()
          .then(
            ({ fnArray, argsArray }) =>
              paintsPageImage(OPS, fnArray, argsArray, page.view, text[index]!.trim() ? 0.5 : 0),
            () => false,
          );
        if (hasScannedPage) break;
      }
    }
    // A scan goes to the server reader whole, so its tables are not looked for.
    if (!hasScannedPage) {
      const marked: string[] = [];
      // One page at a time: listing a page's operators decodes its images.
      for (const [index, page] of items.entries()) {
        marked.push(await pdfPageText(page, rows, () => listRules(index).catch(() => null)));
      }
      tabled = withFields(marked);
    }
    notes = (
      await Promise.all(
        (await pdfNotePages(pdf, items.length)).map((index) =>
          pdf
            .getPage(index + 1)
            .then((page) => page.getAnnotations())
            .then((annotations) => pdfNoteLines(annotations, index + 1))
            .catch(() => []),
        ),
      )
    ).flat();
  } finally {
    await pdf.destroy();
  }
  const parts = rows.length ? normalizeExtractedText(withPageNumbers(tabled)).split(PDF_ROW_MARK) : [];
  // A NUL of the file's own would shift every row after it, so such a file keeps the plain join.
  const text =
    parts.length === rows.length + 1
      ? parts.map((part, index) => part + (rows[index] ?? "")).join("")
      : normalizeExtractedText(withPageNumbers(pages));
  return { text, notes: notes.join("\n"), hasScannedPage };
}
