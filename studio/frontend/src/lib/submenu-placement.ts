// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Avoids a React loop.
export function isSubmenuClosing(
  content: HTMLElement,
  trigger = content.ownerDocument.getElementById(
    content.getAttribute("aria-labelledby") ?? "",
  ),
): boolean {
  return (
    content.dataset.state === "closed" ||
    trigger?.closest('[role="menu"]')?.getAttribute("data-state") === "closed"
  );
}
