// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Radix keeps portaled menus mounted during exit. Measuring a shrinking
// anchor on each ref attachment can feed new offsets back into React.
// A pending hover can reopen the submenu while its parent is still closing.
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
