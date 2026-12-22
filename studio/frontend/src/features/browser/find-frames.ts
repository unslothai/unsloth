// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import { FIND_HIGHLIGHT, FIND_HIGHLIGHT_ACTIVE, rangeForMatch } from "@/features/find-in-page/lib/find-dom";
import { type FindElementLike, buildTextIndex, findMatches } from "@/features/find-in-page/lib/find-text-index";

export type FoundText = { range: Range; frame: HTMLIFrameElement | null };

const framesOf = (root: Element) => [...root.querySelectorAll<HTMLIFrameElement>("iframe[data-find-frame]")];

export function foundInFrames(root: Element, query: string, limit: number): FoundText[] {
  const found: FoundText[] = [];
  for (const frame of framesOf(root)) {
    const body = frame.contentDocument?.body;
    if (!body) continue;
    const index = buildTextIndex(body as unknown as FindElementLike);
    for (const match of findMatches(index, query, limit - found.length)) {
      const range = rangeForMatch(index, match);
      if (range) found.push({ range, frame });
    }
    if (found.length >= limit) break;
  }
  return found;
}

export function inReadingOrder(page: readonly FoundText[], frames: readonly FoundText[]): FoundText[] {
  const merged: FoundText[] = [];
  let next = 0;
  for (const found of frames) {
    while (next < page.length && page[next]!.range.comparePoint(found.frame!, 0) > 0) merged.push(page[next++]!);
    merged.push(found);
  }
  return [...merged, ...page.slice(next)];
}

export function paintFrames(root: Element, found: readonly FoundText[], current: FoundText | null): void {
  for (const frame of framesOf(root)) {
    const view = frame.contentWindow as (Window & { CSS?: typeof CSS; Highlight?: typeof Highlight }) | null;
    const registry = view?.CSS?.highlights;
    if (!registry || !view?.Highlight) continue;
    const own = found.filter((text) => text.frame === frame).map(({ range }) => range);
    const active = current?.frame === frame ? [current.range] : [];
    for (const [name, ranges, priority] of [[FIND_HIGHLIGHT, own, 0], [FIND_HIGHLIGHT_ACTIVE, active, 1]] as const) {
      if (ranges.length === 0) {
        registry.delete(name);
        continue;
      }
      const highlight = new view.Highlight(...ranges);
      highlight.priority = priority;
      registry.set(name, highlight);
    }
  }
}

export function revealInFrame({ range, frame }: FoundText): void {
  const view = frame?.contentWindow;
  if (!frame || !view) return;
  const inside = range.getBoundingClientRect();
  if (inside.top < 0 || inside.bottom > view.innerHeight) view.scrollBy(0, inside.top - view.innerHeight / 3);
  if (inside.left < 0 || inside.right > view.innerWidth) view.scrollBy(inside.left - view.innerWidth / 3, 0);
  let scroller = frame.parentElement;
  while (scroller && !(scroller.scrollHeight > scroller.clientHeight && /auto|scroll/.test(getComputedStyle(scroller).overflowY))) {
    scroller = scroller.parentElement;
  }
  if (!scroller) return;
  const box = frame.getBoundingClientRect();
  const shown = scroller.getBoundingClientRect();
  const top = box.top + range.getBoundingClientRect().top * (box.height / (frame.clientHeight || 1));
  if (top < shown.top + 40 || top > shown.bottom - 60) scroller.scrollBy(0, top - shown.top - shown.height / 3);
}
