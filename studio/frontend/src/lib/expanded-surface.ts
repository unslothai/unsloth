// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The drawing or page that fills the window. It lies in the browser's top layer, above every
// z-index. Imports nothing, because the notices load it when the app starts.

let expanded: Element | null = null;
const listeners = new Set<() => void>();

function change(next: Element | null): void {
  expanded = next;
  for (const listener of [...listeners]) listener();
}

/** Returns the function that takes it back. */
export function setExpanded(element: Element): () => void {
  change(element);
  return () => {
    if (expanded === element) change(null);
  };
}

export function isExpanded(): boolean {
  return expanded !== null;
}

export function subscribeExpanded(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}
