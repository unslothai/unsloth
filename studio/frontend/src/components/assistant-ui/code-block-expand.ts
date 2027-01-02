// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

function scrollerOf(element: HTMLElement): HTMLElement | null {
  for (let node = element.parentElement; node; node = node.parentElement) {
    if (/auto|scroll/.test(getComputedStyle(node).overflowY)) return node;
  }
  return null;
}

const topOf = (element: Element) => element.getBoundingClientRect().top;

/** An open box scrolls with the chat, a folded one inside itself: swap the two so the lines stay put. */
export function foldInPlace(
  { block, bar, body }: { block: HTMLElement; bar: Element; body: HTMLElement },
  expanded: boolean,
  toggle: () => void,
): void {
  const firstLine = topOf(body) - body.scrollTop;
  const barTop = topOf(bar);
  toggle();
  const moved = expanded ? topOf(body) - firstLine : topOf(block) - barTop;
  if (moved) scrollerOf(block)?.scrollBy({ top: moved, behavior: "instant" });
  if (!expanded) body.scrollTop = topOf(body) - firstLine;
}

/** Brings a block's own top to its pinned bar, so closing it leaves the bar under the pointer. */
export function unpinBar(block: HTMLElement, bar: Element): void {
  const moved = topOf(block) - topOf(bar);
  if (moved < -1) scrollerOf(block)?.scrollBy({ top: moved, behavior: "instant" });
}

export function setCodeBlockExpanded(actions: HTMLElement, expanded: boolean): void {
  const wrapper = actions.parentElement;
  const body = wrapper?.querySelector<HTMLElement>('[data-streamdown="code-block-body"]');
  const bar = actions.firstElementChild;
  const toggle = () => void wrapper?.toggleAttribute("data-code-expanded", expanded);
  if (!body || !bar) toggle();
  else foldInPlace({ block: actions, bar, body }, expanded, toggle);
}

/** Marks `bar` data-pinned while it is stuck, for surfaces that should only then sit behind it. */
export function watchPinned(bar: HTMLElement): () => void {
  const scroller = scrollerOf(bar);
  if (!scroller || typeof IntersectionObserver === "undefined") return () => undefined;
  const px = (value: string) => Number.parseFloat(value) || 0;
  const line = px(getComputedStyle(scroller).paddingTop) + px(getComputedStyle(bar).top) + 1;
  const observer = new IntersectionObserver(
    ([entry]) =>
      bar.toggleAttribute(
        "data-pinned",
        entry.intersectionRatio < 1 && entry.boundingClientRect.top < (entry.rootBounds?.top ?? 0),
      ),
    { root: scroller, rootMargin: `${-line}px 0px 0px 0px`, threshold: [0, 1] },
  );
  observer.observe(bar);
  return () => {
    observer.disconnect();
    bar.removeAttribute("data-pinned");
  };
}

/** Whether `box` is taller than its folded height, `--fold-cap`, folded or not. */
export function exceedsFoldCap(box: HTMLElement): boolean {
  const cap = Number.parseFloat(getComputedStyle(box).getPropertyValue("--fold-cap"));
  return box.scrollHeight > (Number.isFinite(cap) ? cap : box.clientHeight) + 1;
}
