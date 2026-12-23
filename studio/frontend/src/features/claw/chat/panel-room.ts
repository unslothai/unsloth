// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect } from "react";
import { useBrowserStore } from "@/features/browser";
import { useRunSettingsDock } from "@/features/chat";
import { isMobileViewport, useIsMobile } from "@/hooks/use-mobile";
import type { ClawTab } from "../claw-search";
import { useClawStore } from "../store";

const sidePanelDocked = (state: { open: boolean; floating: boolean }) => state.open && !state.floating;
const summaryPops = () => !isMobileViewport() && sidePanelDocked(useBrowserStore.getState());

/** Beside the side panel the summary is a popup over the chat, closed until asked for. */
export function useSummaryPops(): boolean {
  const docked = useBrowserStore(sidePanelDocked);
  return !useIsMobile() && docked;
}

export function useSummaryPopup(pane: ClawTab): void {
  const pops = useSummaryPops();
  useEffect(() => {
    if (!pops) useClawStore.setState({ summaryPopup: false });
  }, [pops]);
  useEffect(() => {
    if (pane !== "chat" && summaryPops()) useClawStore.setState({ summaryPopup: true });
  }, [pane]);
}

export function uncoverPanel(): void {
  const browser = useBrowserStore.getState();
  if (browser.fullView) browser.setFullView(false);
  useClawStore.setState({ runSettingsOpen: false, summaryPopup: summaryPops() });
}

export function showAgentRunSettings(): void {
  useClawStore.setState({ runSettingsOpen: true, summaryPopup: false });
}

export function useSummaryCovered(): boolean {
  const runSettingsOpen = useClawStore((state) => state.runSettingsOpen);
  const floats = useRunSettingsDock((state) => state.slot !== null);
  const fullView = useBrowserStore((state) => state.open && state.fullView);
  return fullView || (runSettingsOpen && !floats);
}
