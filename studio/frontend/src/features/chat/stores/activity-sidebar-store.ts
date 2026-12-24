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

export function useActivitySidebarFits(): boolean {
  const compact = useIsCompact();
  const settings = useChatRuntimeStore((state) => state.settingsPanelOpen);
  const panel = useBrowserStore((state) => state.open);
  return !(compact || settings || panel);
}
