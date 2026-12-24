// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

// Session only. A round missing here counts as closed, so tools never flash before their block.
export interface ReasoningRoundState {
  open: Record<string, boolean>;
  hosts: Record<string, HTMLElement>;
  setRoundOpen: (key: string, open: boolean) => void;
  setRoundHost: (key: string, host: HTMLElement | null) => void;
  clearRound: (key: string) => void;
}

export const useReasoningRoundStore = create<ReasoningRoundState>()((set) => ({
  open: {},
  hosts: {},
  setRoundOpen: (key, open) =>
    set((state) =>
      state.open[key] === open
        ? state
        : { open: { ...state.open, [key]: open } },
    ),
  setRoundHost: (key, host) =>
    set((state) => {
      if (host === null) {
        if (!(key in state.hosts)) return state;
        const hosts: Record<string, HTMLElement> = {};
        for (const [id, value] of Object.entries(state.hosts)) {
          if (id !== key) hosts[id] = value;
        }
        return { hosts };
      }
      if (state.hosts[key] === host) return state;
      return { hosts: { ...state.hosts, [key]: host } };
    }),
  clearRound: (key) =>
    set((state) => {
      if (!(key in state.open) && !(key in state.hosts)) return state;
      const open: Record<string, boolean> = {};
      for (const [id, value] of Object.entries(state.open)) {
        if (id !== key) open[id] = value;
      }
      const hosts: Record<string, HTMLElement> = {};
      for (const [id, value] of Object.entries(state.hosts)) {
        if (id !== key) hosts[id] = value;
      }
      return { open, hosts };
    }),
}));

export function setReasoningRoundOpen(key: string, open: boolean): void {
  useReasoningRoundStore.getState().setRoundOpen(key, open);
}

export function setReasoningRoundHost(
  key: string,
  host: HTMLElement | null,
): void {
  useReasoningRoundStore.getState().setRoundHost(key, host);
}

export function clearReasoningRound(key: string): void {
  useReasoningRoundStore.getState().clearRound(key);
}
