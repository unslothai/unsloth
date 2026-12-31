// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

function scrollerOf(element: HTMLElement): HTMLElement | null {
  for (let node = element.parentElement; node; node = node.parentElement) {
    if (/auto|scroll/.test(getComputedStyle(node).overflowY)) return node;
  }
  return null;
}

/** An open block scrolls with the chat, a folded one inside its box: swap the two so the lines stay put. */
export function setCodeBlockExpanded(actions: HTMLElement, expanded: boolean): void {
  const wrapper = actions.parentElement;
  const body = wrapper?.querySelector<HTMLElement>('[data-streamdown="code-block-body"]');
  const bar = actions.firstElementChild;
  if (!wrapper || !body || !bar) {
    wrapper?.toggleAttribute("data-code-expanded", expanded);
    return;
  }
  const topOf = (element: Element) => element.getBoundingClientRect().top;
  const firstLine = topOf(body) - body.scrollTop;
  const barTop = topOf(bar);
  wrapper.toggleAttribute("data-code-expanded", expanded);
  const moved = expanded ? topOf(body) - firstLine : topOf(actions) - barTop;
  if (moved) scrollerOf(wrapper)?.scrollBy({ top: moved, behavior: "instant" });
  if (!expanded) body.scrollTop = topOf(body) - firstLine;
}
