// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useBrowserStore } from "@/features/browser";
import { useIsCompact } from "@/hooks/use-mobile";
import { create } from "zustand";
import { useChatRuntimeStore } from "./chat-runtime-store";

export const useActivitySidebar = create<{
  open: boolean;
  page: "summary" | "files";
}>(() => ({ open: false, page: "summary" }));

// Run settings takes the same place; beside the side panel both float instead.
useChatRuntimeStore.subscribe((state, last) => {
  if (state.settingsPanelOpen !== last.settingsPanelOpen && !useBrowserStore.getState().open)
    useActivitySidebar.setState({ open: false });
});

export function showActivitySidebar(page: "summary" | "files"): void {
  useChatRuntimeStore.getState().setSettingsPanelOpen(false);
  useActivitySidebar.setState({ open: true, page });
}

export function useActivitySidebarFits(): boolean {
  const compact = useIsCompact();
  const panel = useBrowserStore((state) => state.open);
  return !(compact || panel);
}

export function useActivitySidebarShown(): boolean {
  const fits = useActivitySidebarFits();
  const settings = useChatRuntimeStore((state) => state.settingsPanelOpen);
  return useActivitySidebar((state) => state.open) && fits && !settings;
}
