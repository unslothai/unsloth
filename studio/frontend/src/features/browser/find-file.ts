// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Find in an open file. Text and .docx files are searched as drawn; PDFs, slides and sheets draw
// only a part, so their own text is searched (file-text.ts) and each match is found again once drawn.

import { type FileText, fileTextIn, onFileText } from "@/components/file-viewer/file-text";
import type { FindTargetResult } from "@/features/find-in-page";
import { EMPTY_FIND_RESULT } from "@/features/find-in-page";
import {
  cancelRevealPasses,
  clearHighlights,
  firstMatchFromViewport,
  paintHighlights,
  paintWindow,
  rangeForMatch,
  revealRangeWhenPainted,
  selectRangeFallback,
  supportsHighlightApi,
} from "@/features/find-in-page/lib/find-dom";
import {
  type FindElementLike,
  type FindTextIndex,
  MAX_MATCHES,
  buildTextIndex,
  findMatches,
  indexPieces,
} from "@/features/find-in-page/lib/find-text-index";

const REDRAW_MS = 120;

/** A match in a file drawn in part: which of its item's matches it is. */
type Place = { item: string; nth: number };

const indexOf = (element: Element) => buildTextIndex(element as unknown as FindElementLike);

/** Highlighted code without its language label, or plain text, which is one long node. */
function indexOfCode(root: Element): FindTextIndex {
  const shown = (selector: string) => [...root.querySelectorAll(selector)].find((element) => element.getClientRects().length > 0);
  const body = shown('[data-streamdown="code-block-body"]');
  const plain = body || shown("[data-diff-view]") ? null : shown('pre:not([aria-hidden="true"])')?.firstChild;
  return plain instanceof Text ? indexPieces([{ node: plain, data: plain.data }], true) : indexOf(body ?? root);
}

export type FileFind = { step: (delta: -1 | 1) => void; stop: () => void };

/** Searches the file shown in `root` until stopped; `report` gets the count as it grows. */
export function findInFile(root: Element, query: string, isCode: boolean, report: (result: FindTargetResult) => void): FileFind {
  let text: FileText | undefined;
  let places: Place[] = [];
  let index: FindTextIndex | null = null;
  let active = -1;
  /** Go to the active match as soon as it is drawn. */
  let reveal = true;
  let reading: AbortController | null = null;
  let timer = 0;
  let stopped = false;

  const paint = (ranges: Range[], current: Range | null) => {
    if (supportsHighlightApi()) paintHighlights(ranges, current);
    else selectRangeFallback(current);
    if (!reveal || !current) return;
    reveal = false;
    revealRangeWhenPainted(current);
  };

  const drawPlaces = (source: FileText) => {
    const current = places[active];
    const wanted = new Set(places.map(({ item }) => item));
    const ranges: Range[] = [];
    let currentRange: Range | null = null;
    for (const [item, element] of source.drawn()) {
      if (!wanted.has(item)) continue;
      const drawn = source.index?.(element) ?? indexOf(element);
      const found = findMatches(drawn, query).flatMap((match) => rangeForMatch(drawn, match) ?? []);
      ranges.push(...found);
      if (item === current?.item) currentRange = found[Math.min(current.nth, found.length - 1)] ?? null;
    }
    paint(ranges, currentRange);
    report({ count: places.length, active, capped: places.length >= MAX_MATCHES });
  };

  const drawText = () => {
    index = isCode ? indexOfCode(root) : indexOf(root);
    const matches = findMatches(index, query, MAX_MATCHES + 1);
    const capped = matches.length > MAX_MATCHES;
    if (capped) matches.length = MAX_MATCHES;
    if (matches.length === 0) active = -1;
    else if (active < 0) active = Math.max(0, firstMatchFromViewport(index, matches));
    else active = Math.min(active, matches.length - 1);
    const { from, to } = paintWindow(matches.length, Math.max(active, 0));
    const drawn = index;
    const current = matches[active];
    paint(
      matches.slice(from, to).flatMap((match) => rangeForMatch(drawn, match) ?? []),
      current ? rangeForMatch(drawn, current) : null,
    );
    report({ count: matches.length, active, capped });
  };

  const draw = () => {
    timer = 0;
    if (stopped) return;
    const source = fileTextIn(root);
    if (source?.file !== text?.file) {
      text = source;
      places = [];
      active = -1;
      reveal = true;
      reading?.abort();
      reading = null;
      if (source) void read(source);
    }
    text = source;
    if (source) drawPlaces(source);
    else drawText();
  };
  const redraw = () => {
    if (!timer) timer = window.setTimeout(draw, REDRAW_MS);
  };

  const read = async (source: FileText) => {
    const run = new AbortController();
    reading = run;
    await source.read((item, content) => {
      if (places.length >= MAX_MATCHES) {
        run.abort();
        return;
      }
      const found = findMatches(indexPieces([{ node: null, data: content }]), query, MAX_MATCHES - places.length).length;
      for (let nth = 0; nth < found; nth++) places.push({ item, nth });
      if (found === 0) return;
      // The first match from where the reader is, once the search gets there.
      if (active < 0 && source.ahead(item)) go(places.length - found);
      redraw();
    }, run.signal);
    if (stopped || reading !== run) return;
    if (active < 0 && places.length > 0) go(0);
    draw();
  };

  const go = (next: number) => {
    active = next;
    reveal = true;
    const place = places[next];
    if (text && place && !text.drawn().some(([item]) => item === place.item)) text.show(place.item);
  };

  const observer = new MutationObserver(redraw);
  observer.observe(root, { childList: true, subtree: true, characterData: true });
  // Other text is all there; a file drawn in part shows more as it scrolls.
  const onScroll = () => {
    if (text) redraw();
  };
  root.addEventListener("scroll", onScroll, { capture: true, passive: true });
  const unlisten = onFileText(redraw);
  draw();

  return {
    step: (delta) => {
      if (!text) {
        const count = index ? findMatches(index, query).length : 0;
        if (count === 0) return;
        active = (active + delta + count) % count;
        reveal = true;
        draw();
        return;
      }
      if (places.length === 0) return;
      go((active + delta + places.length) % places.length);
      draw();
    },
    stop: () => {
      stopped = true;
      reading?.abort();
      window.clearTimeout(timer);
      observer.disconnect();
      root.removeEventListener("scroll", onScroll, { capture: true });
      unlisten();
      cancelRevealPasses();
      clearHighlights();
      if (!supportsHighlightApi()) selectRangeFallback(null);
      report(EMPTY_FIND_RESULT);
    },
  };
}
