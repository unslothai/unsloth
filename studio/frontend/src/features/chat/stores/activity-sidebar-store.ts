// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useBrowserStore } from "@/features/browser";
import { useIsCompact } from "@/hooks/use-mobile";
import { create } from "zustand";
import { useChatRuntimeStore } from "./chat-runtime-store";

/** `open` is kept while there is no room, so the sidebar comes back with it. */
export const useActivitySidebar = create<{
  open: boolean;
  page: "summary" | "files";
}>(() => ({ open: false, page: "summary" }));

/** Run settings and the side panel come first; beside them the menu opens instead. */
export function useActivitySidebarFits(): boolean {
  const compact = useIsCompact();
  const settings = useChatRuntimeStore((state) => state.settingsPanelOpen);
  const panel = useBrowserStore((state) => state.open);
  return !(compact || settings || panel);
}
