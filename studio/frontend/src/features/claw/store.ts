// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { AUTH_SESSION_CLEARED_EVENT, getAuthSessionEpoch } from "@/features/auth";
import {
  type ClawEffect,
  type ClawEventState,
  type CommandCard,
  withCard,
  type PendingSend,
  resolvePendingSend,
} from "./event-state";
import { getClawStatus } from "./status-api";
import type { ClawEvent, ClawStatus } from "./types";

const CLAW_PANEL_KEY = "unsloth_claw_panel";

function readPanelOpen(): boolean {
  try {
    return globalThis.localStorage?.getItem(CLAW_PANEL_KEY) !== "0";
  } catch {
    return true;
  }
}

export function keepPanelOpen(open: boolean): void {
  try {
    localStorage.setItem(CLAW_PANEL_KEY, open ? "1" : "0");
  } catch {
  }
}

export type ClawConnection = "idle" | "connecting" | "open" | "lost";

export type ClawLibraryTab = "memory" | "skills" | "apps" | "mcp";
export type ClawSettingsSection = "claw" | "approvals" | "telegram" | "model";

interface ClawStore extends ClawEventState {
  connection: ClawConnection;
  unavailable: boolean;
  runThreads: Record<string, string>;
  memoryFile: string | null;
  panelOpen: boolean;
  panelChosen: boolean;
  phonePanelOpen: boolean;
  replyQuote: string | null;
  settingsSection: ClawSettingsSection | null;
  introIn: string | null;
  newJobOpen: boolean;
  runSettingsOpen: boolean;
  summaryPopup: boolean;
  task: string | null;
  skillKey: string | null;
  libraryTab: ClawLibraryTab;
  chatThreadId: string | null;
  emptyChat: boolean;
  leftChat: string | null;
  withdrawing: string[];
  setStatus: (status: ClawStatus) => void;
  addPending: (send: PendingSend) => void;
  resolvePending: (clientId: string, inboundId: string | null) => void;
  setWithdrawing: (inboundId: string, on: boolean) => void;
  dropPending: (clientId: string) => void;
  addCard: (card: Omit<CommandCard, "id"> & { id?: string }) => void;
  dismissCard: (id: string) => void;
  clearCards: () => void;
  clearUnseen: () => void;
}

type ClawEffectListener = (effect: ClawEffect, event: ClawEvent | null) => void;

const listeners = new Set<ClawEffectListener>();

export function onClawEffect(listener: ClawEffectListener): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function dispatch(effects: ClawEffect[], event: ClawEvent | null = null): void {
  for (const effect of effects) {
    for (const listener of listeners) {
      try {
        listener(effect, event);
      } catch (error) {
        console.error("claw effect failed", error);
      }
    }
  }
}

const INITIAL = {
  status: null,
  pendingSends: [],
  commandCards: [],
  unseen: 0,
  lastSeq: 0,
  savedIds: [],
  withdrawing: [],
  connection: "idle",
  unavailable: false,
  runThreads: {},
  memoryFile: null,
  panelOpen: readPanelOpen(),
  panelChosen: false,
  phonePanelOpen: false,
  replyQuote: null,
  settingsSection: null,
  introIn: null,
  emptyChat: false,
  leftChat: null,
  newJobOpen: false,
  runSettingsOpen: false,
  summaryPopup: false,
  task: null,
  skillKey: null,
  libraryTab: "memory",
  chatThreadId: null,
} satisfies Partial<ClawStore>;

export const useClawStore = create<ClawStore>()((set) => ({
  ...INITIAL,
  setStatus: (status) => {
    const saved = status.summary_open;
    if (typeof saved === "boolean" && !useClawStore.getState().panelChosen) {
      keepPanelOpen(saved);
      set({ panelOpen: saved, panelChosen: true });
    }
    set((state) => ({
      status,
      unavailable: false,
      // First load: status already holds the backlog; a lower number means Studio restarted.
      lastSeq:
        state.lastSeq === 0 || status.events_seq < state.lastSeq ? status.events_seq : state.lastSeq,
    }));
  },
  addPending: (send) => set((state) => ({ pendingSends: [...state.pendingSends, send] })),
  resolvePending: (clientId, inboundId) =>
    set((state) => ({ pendingSends: resolvePendingSend(state, clientId, inboundId) })),
  setWithdrawing: (inboundId, on) =>
    set((state) => ({
      withdrawing: on
        ? [...state.withdrawing, inboundId]
        : state.withdrawing.filter((id) => id !== inboundId),
      pendingSends: on
        ? state.pendingSends.filter((send) => send.inboundId !== inboundId)
        : state.pendingSends,
    })),
  dropPending: (clientId) =>
    set((state) => ({ pendingSends: state.pendingSends.filter((s) => s.clientId !== clientId) })),
  addCard: (card) =>
    set((state) => ({
      commandCards: withCard(state.commandCards, {
        ...card,
        id: card.id ?? `card-${Date.now()}-${Math.random().toString(36).slice(2)}`,
      }),
    })),
  dismissCard: (id) =>
    set((state) => ({ commandCards: state.commandCards.filter((card) => card.id !== id) })),
  clearCards: () => set({ commandCards: [] }),
  clearUnseen: () => set({ unseen: 0 }),
}));

export function forgetClaw(): void {
  const { connection, lastSeq, panelOpen } = useClawStore.getState();
  useClawStore.setState({ ...INITIAL, connection, lastSeq, panelOpen });
  dispatch([{ kind: "settingsChanged" }, { kind: "jobsChanged" }]);
}

if (typeof window !== "undefined") {
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, () => useClawStore.setState(INITIAL));
}

export async function refreshClawStatus(): Promise<ClawStatus | null> {
  const epoch = getAuthSessionEpoch();
  try {
    const status = await getClawStatus();
    if (getAuthSessionEpoch() !== epoch) return null;
    useClawStore.getState().setStatus(status);
    return status;
  } catch {
    if (getAuthSessionEpoch() === epoch) useClawStore.setState({ unavailable: true });
    return null;
  }
}

export function usesClawEvents(status: ClawStatus | null): boolean {
  return Boolean(status && (status.configured || status.running || status.starting));
}
