// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { shouldUseCustomWindowTitlebar } from "@/components/tauri/window-titlebar";
import { useKeyboardShortcutsStore } from "@/features/settings/stores/keyboard-shortcuts-store";
import { isMacPlatform } from "@/features/settings/lib/keyboard-shortcuts";
import { isChatWindow, isTauri } from "@/lib/api-base";
import { useEffect, useMemo } from "react";
import { type AppMenuAction, menuAccelerators, menuShortcutLabels } from "./app-menu-chords";
import { runAppMenuAction, setAppMenuHandlers, useAppMenuState } from "./app-menu-state";

export type { AppMenuAction } from "./app-menu-chords";

const hasNativeMenus = isTauri && isMacPlatform();
export const hasAppMenus =
  hasNativeMenus || shouldUseCustomWindowTitlebar() || (isChatWindow && isMacPlatform());

// Serialized, so the unmount disable never lands before the sync it follows.
let syncQueue: Promise<unknown> = Promise.resolve();
function sync(
  enabled: string[],
  accelerators: Partial<Record<AppMenuAction, string | null>> = {},
): void {
  syncQueue = syncQueue
    .then(() => import("@tauri-apps/api/core"))
    .then(({ invoke }) => invoke("set_app_menu_actions", { enabled, accelerators }))
    .catch(() => undefined);
}

export function useAppMenuActions(
  handlers: Record<AppMenuAction, (() => void) | null>,
  ready: boolean,
): void {
  useEffect(() => {
    setAppMenuHandlers(ready ? handlers : {});
  });
  const enabled = ready
    ? (Object.keys(handlers) as AppMenuAction[]).filter((action) => handlers[action]).join(",")
    : "";
  const overrides = useKeyboardShortcutsStore((s) => s.overrides);
  const accelerators = useMemo(
    () => (hasNativeMenus ? JSON.stringify(menuAccelerators(overrides)) : "{}"),
    [overrides],
  );

  useEffect(() => {
    if (!hasAppMenus) return;
    const actions = enabled ? enabled.split(",") : [];
    if (hasNativeMenus) sync(actions, JSON.parse(accelerators));
    else useAppMenuState.setState({ enabled: actions });
  }, [enabled, accelerators]);

  useEffect(() => {
    if (!hasAppMenus || hasNativeMenus) return;
    useAppMenuState.setState({ labels: menuShortcutLabels(overrides) });
  }, [overrides]);

  useEffect(() => {
    if (!hasAppMenus) return;
    return () => {
      setAppMenuHandlers({});
      if (hasNativeMenus) sync([]);
      else useAppMenuState.setState({ enabled: [] });
    };
  }, []);

  // macOS has one menu bar for every window, and sends a focused chat window its actions this way.
  useEffect(() => {
    if (!isChatWindow) return;
    const run = (event: Event) => void runAppMenuAction((event as CustomEvent<AppMenuAction>).detail);
    window.addEventListener("app-menu-action", run);
    return () => window.removeEventListener("app-menu-action", run);
  }, []);

  useEffect(() => {
    if (!hasNativeMenus) return;
    let disposed = false;
    let unlisten: (() => void) | undefined;
    void import("@tauri-apps/api/event")
      .then(({ listen }) =>
        listen<AppMenuAction>("app-menu-action", ({ payload }) => {
          runAppMenuAction(payload);
        }),
      )
      .then((cleanup) => {
        if (disposed) cleanup();
        else unlisten = cleanup;
      })
      .catch(() => undefined);
    return () => {
      disposed = true;
      unlisten?.();
    };
  }, []);
}
