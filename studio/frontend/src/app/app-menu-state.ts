// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import type { AppMenuAction } from "./app-menu-chords";

type Handlers = Partial<Record<AppMenuAction, (() => void) | null>>;

/** What the title bar menus draw; the app shell fills it in. */
export const useAppMenuState = create<{
  enabled: readonly string[];
  labels: Partial<Record<AppMenuAction, string | null>>;
}>(() => ({ enabled: [], labels: {} }));

let handlers: Handlers = {};

export function setAppMenuHandlers(next: Handlers): void {
  handlers = next;
}

/** False when nothing handles the action right now. */
export function runAppMenuAction(action: AppMenuAction): boolean {
  const handler = handlers[action];
  handler?.();
  return Boolean(handler);
}
