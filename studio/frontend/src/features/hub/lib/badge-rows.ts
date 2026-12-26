// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/* CSS :has() here slowed the whole app. */
export const BADGE_ROW_ATTRIBUTE = "data-badge-row";
const BADGE_ROW = ":scope > a:nth-of-type(2) > img";

export function markBadgeRows(root: ParentNode): void {
  for (const el of root.querySelectorAll("p, div")) {
    const on = el.querySelector(BADGE_ROW) !== null;
    if (on !== el.hasAttribute(BADGE_ROW_ATTRIBUTE))
      el.toggleAttribute(BADGE_ROW_ATTRIBUTE, on);
  }
}

export function badgeRowsRef(
  root: HTMLElement | null,
): (() => void) | undefined {
  if (!root) return undefined;
  markBadgeRows(root);
  const observer = new MutationObserver(() => markBadgeRows(root));
  observer.observe(root, { childList: true, subtree: true });
  return () => observer.disconnect();
}
