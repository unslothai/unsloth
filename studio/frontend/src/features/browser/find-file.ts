// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type FileText, fileTextIn, onFileText } from "@/components/file-viewer/file-text";
import type { FindTargetResult } from "@/features/find-in-page";
import { EMPTY_FIND_RESULT } from "@/features/find-in-page";
import { type FoundText, foundInFrames, inReadingOrder, paintFrames, revealInFrame } from "./find-frames";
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
  BLOCK_SEPARATOR,
  type FindElementLike,
  type FindTextIndex,
  MAX_MATCHES,
  buildTextIndex,
  findMatches,
  indexPieces,
} from "@/features/find-in-page/lib/find-text-index";

const REDRAW_MS = 120;

type Place = { item: string; nth: number };

const indexOf = (element: Element) => buildTextIndex(element as unknown as FindElementLike);

/** The lines' own text nodes: asking for each element's style again on every recolour is slow in a long diff. */
function diffPieces(diff: Element) {
  const pieces: { node: Text | null; data: string }[] = [];
  for (const row of diff.querySelectorAll("[data-diff-row]")) {
    const texts = document.createTreeWalker(row, NodeFilter.SHOW_TEXT);
    for (let node = texts.nextNode() as Text | null; node; node = texts.nextNode() as Text | null) pieces.push({ node, data: node.data });
    pieces.push({ node: null, data: BLOCK_SEPARATOR });
  }
  return pieces;
}

function indexOfCode(root: Element): FindTextIndex {
  const shown = (selector: string) => [...root.querySelectorAll(selector)].find((element) => element.getClientRects().length > 0);
  const body = shown('[data-streamdown="code-block-body"]');
  if (body) return indexOf(body);
  const diff = shown("[data-diff-view]");
  if (diff) return indexPieces(diffPieces(diff), true);
  const plain = shown('pre:not([aria-hidden="true"])')?.firstChild;
  return plain instanceof Text ? indexPieces([{ node: plain, data: plain.data }], true) : indexOf(root);
}

export type FileFind = { step: (delta: -1 | 1) => void; stop: () => void };

export function findInFile(root: Element, query: string, isCode: boolean, report: (result: FindTargetResult) => void): FileFind {
  let text: FileText | undefined;
  let places: Place[] = [];
  let shownMatches = 0;
  let active = -1;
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
    report({ count: places.length, active, capped: places.length >= MAX_MATCHES, truncated: source.cut });
  };

  const drawFound = (found: FoundText[], capped: boolean, truncated: boolean) => {
    shownMatches = found.length;
    active = Math.min(Math.max(active, 0), found.length - 1);
    const current = found[active]!;
    const revealing = reveal;
    paint(found.flatMap(({ range, frame }) => (frame ? [] : [range])), current.frame ? null : current.range);
    paintFrames(root, found, current);
    if (revealing && current.frame) {
      reveal = false;
      revealInFrame(current);
    }
    report({ count: found.length, active, capped, truncated });
  };

  const drawText = () => {
    const index = isCode ? indexOfCode(root) : indexOf(root);
    const truncated = root.querySelector("[data-file-cut]") !== null;
    const matches = findMatches(index, query, MAX_MATCHES + 1);
    const capped = matches.length > MAX_MATCHES;
    if (capped) matches.length = MAX_MATCHES;
    const framed = foundInFrames(root, query, MAX_MATCHES - matches.length);
    if (framed.length > 0) {
      const page = matches.flatMap((match): FoundText[] => {
        const range = rangeForMatch(index, match);
        return range ? [{ range, frame: null }] : [];
      });
      drawFound(inReadingOrder(page, framed), capped, truncated);
      return;
    }
    paintFrames(root, [], null);
    shownMatches = matches.length;
    if (matches.length === 0) active = -1;
    else if (active < 0) active = Math.max(0, firstMatchFromViewport(index, matches));
    else active = Math.min(active, matches.length - 1);
    const { from, to } = paintWindow(matches.length, Math.max(active, 0));
    const current = matches[active];
    paint(
      matches.slice(from, to).flatMap((match) => rangeForMatch(index, match) ?? []),
      current ? rangeForMatch(index, current) : null,
    );
    report({ count: matches.length, active, capped, truncated });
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
  const onScroll = () => {
    if (text) redraw();
  };
  root.addEventListener("scroll", onScroll, { capture: true, passive: true });
  const unlisten = onFileText(redraw);
  draw();

  return {
    step: (delta) => {
      if (!text) {
        if (shownMatches === 0) return;
        active = (active + delta + shownMatches) % shownMatches;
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
      paintFrames(root, [], null);
      if (!supportsHighlightApi()) selectRangeFallback(null);
      report(EMPTY_FIND_RESULT);
    },
  };
}
