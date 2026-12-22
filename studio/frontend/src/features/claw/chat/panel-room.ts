// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type RefObject, useLayoutEffect } from "react";
import { useShallow } from "zustand/react/shallow";
import { useBrowserStore } from "@/features/browser";
import { useRunSettingsDock } from "@/features/chat";
import { useClawPanelWidth } from "@/hooks/use-claw-panel-width";
import { useClawStore } from "../store";

const CHAT_MIN_PX = 360;

const browserDocked = (state: { open: boolean; floating: boolean }) => state.open && !state.floating;

/** Beside the docked browser the summary would squeeze the chat to a sliver, so it steps aside. */
export function usePanelCrowded(stage: RefObject<HTMLElement | null>): void {
  const docked = useBrowserStore(browserDocked);
  const { width, scale } = useClawPanelWidth();
  useLayoutEffect(() => {
    const el = stage.current;
    const set = (panelCrowded: boolean) => {
      if (useClawStore.getState().panelCrowded !== panelCrowded) useClawStore.setState({ panelCrowded });
    };
    if (!(docked && el)) {
      set(false);
      return;
    }
    const measure = () => set(el.clientWidth < (width + CHAT_MIN_PX) * scale);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, [docked, width, scale, stage]);
}

/** For a panel asked for by name: whatever took its place gives way. The browser keeps its pages. */
export function uncoverPanel(): void {
  if (useClawStore.getState().panelCrowded) useBrowserStore.getState().closePanel();
  useClawStore.setState({ runSettingsOpen: false });
}

/** Over the side panel while that is open, in the summary's place otherwise. */
export function showAgentRunSettings(): void {
  useClawStore.setState({ runSettingsOpen: true });
}

export function useSummaryCovered(): boolean {
  const { runSettingsOpen, panelCrowded } = useClawStore(
    useShallow(({ runSettingsOpen, panelCrowded }) => ({ runSettingsOpen, panelCrowded })),
  );
  const floats = useRunSettingsDock((state) => state.slot !== null);
  return panelCrowded || (runSettingsOpen && !floats);
}
