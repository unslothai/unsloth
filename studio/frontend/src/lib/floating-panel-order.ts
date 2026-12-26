// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { Z_LAYER } from "./z-layers.ts";

export type FloatingPanelId = "resource-monitor" | "api-monitor";

interface FloatingPanelOrderState {
  top: FloatingPanelId | null;
  /** A no-op write must not notify. */
  raise: (id: FloatingPanelId) => void;
}

export const useFloatingPanelOrderStore = create<FloatingPanelOrderState>(
  (set) => ({
    top: null,
    raise: (id) => set((state) => (state.top === id ? state : { top: id })),
  }),
);

export function floatingPanelZIndex(
  id: FloatingPanelId,
  top: FloatingPanelId | null,
  hidden = false,
): number {
  return hidden || top === id
    ? Z_LAYER.FLOATING_PANEL_TOP
    : Z_LAYER.FLOATING_PANEL;
}

export function useFloatingPanelZIndex(
  id: FloatingPanelId,
  hidden = false,
): number {
  const top = useFloatingPanelOrderStore((state) => state.top);
  return floatingPanelZIndex(id, top, hidden);
}
