// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { AUTH_SESSION_CLEARED_EVENT, authFetch, getAuthSessionEpoch } from "@/features/auth";
import { readSseJsonEvents } from "@/lib/sse-json-events";
import { expectThreadOpen } from "@/lib/thread-open-prefetch";
import { CLAW_API, getClawStatus } from "./api";
import {
  applyClawEvent,
  type ClawEffect,
  type ClawEventState,
  type CommandCard,
  MAX_CARDS,
  type PendingSend,
  resolvePendingSend,
} from "./events";
import type { ClawEvent, ClawStatus } from "./types";

const CLAW_PANEL_KEY = "unsloth_claw_panel";

function readPanelOpen(): boolean {
  try {
    return globalThis.localStorage?.getItem(CLAW_PANEL_KEY) !== "0";
  } catch {
    return true;
  }
}

/** This browser's copy, read before the agent answers. */
export function keepPanelOpen(open: boolean): void {
  try {
    localStorage.setItem(CLAW_PANEL_KEY, open ? "1" : "0");
  } catch {
    // Private mode: the agent still keeps it.
  }
}

export type ClawConnection = "idle" | "connecting" | "open" | "lost";

export type ClawLibraryTab = "memory" | "skills" | "apps" | "mcp";
export type ClawSettingsSection = "claw" | "approvals" | "telegram";

interface ClawStore extends ClawEventState {
  connection: ClawConnection;
  unavailable: boolean;
  runThreads: Record<string, string>;
  memoryFile: string | null;
  panelOpen: boolean;
  /** Opened or closed here, or read from the agent: later status reads leave it alone. */
  panelChosen: boolean;
  replyQuote: string | null;
  panelTab: "activity" | "chats";
  settingsSection: ClawSettingsSection | null;
  skillsOpen: boolean;
  /** The conversation the introduction showed in, where it stays until a reload. */
  introIn: string | null;
  newJobOpen: boolean;
  /** Chat's Run settings, shown in the summary's place. */
  runSettingsOpen: boolean;
  /** The docked browser leaves the summary no room (usePanelCrowded). */
  panelCrowded: boolean;
  /** The skill (`source:name`) the dialog opens on. */
  skillKey: string | null;
  libraryTab: ClawLibraryTab;
  chatThreadId: string | null;
  withdrawing: string[];
  setStatus: (status: ClawStatus) => void;
  apply: (event: ClawEvent) => void;
  addPending: (send: PendingSend) => void;
  resolvePending: (clientId: string, inboundId: string | null) => void;
  setWithdrawing: (inboundId: string, on: boolean) => void;
  dropPending: (clientId: string) => void;
  addCard: (card: Omit<CommandCard, "id"> & { id?: string }) => void;
  dismissCard: (id: string) => void;
  clearCards: () => void;
  clearUnseen: () => void;
}

const listeners = new Set<(effect: ClawEffect) => void>();

export function onClawEffect(listener: (effect: ClawEffect) => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

function dispatch(effects: ClawEffect[]): void {
  for (const effect of effects) {
    for (const listener of listeners) {
      try {
        listener(effect);
      } catch (error) {
        console.error("claw effect failed", error);
      }
    }
  }
}

const SETTLED_APPROVAL_MS = 5000;

function dropSettledApprovalLater(key: string): void {
  window.setTimeout(() => {
    useClawStore.setState((store) =>
      store.status
        ? {
            status: {
              ...store.status,
              approvals: store.status.approvals.filter(
                (approval) => approval.key !== key || approval.outcome === null,
              ),
            },
          }
        : {},
    );
  }, SETTLED_APPROVAL_MS);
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
  replyQuote: null,
  panelTab: "activity",
  settingsSection: null,
  skillsOpen: false,
  introIn: null,
  newJobOpen: false,
  runSettingsOpen: false,
  panelCrowded: false,
  skillKey: null,
  libraryTab: "memory",
  chatThreadId: null,
} satisfies Partial<ClawStore>;

export const useClawStore = create<ClawStore>()((set, get) => ({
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
  apply: (event) => {
    const { state, effects } = applyClawEvent(get(), event);
    set({
      status: state.status,
      pendingSends: state.pendingSends,
      commandCards: state.commandCards,
      unseen: state.unseen,
      lastSeq: state.lastSeq,
      savedIds: state.savedIds,
    });
    dispatch(effects);
    for (const effect of effects) {
      if (effect.kind === "approvalSettled") dropSettledApprovalLater(effect.key);
    }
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
      commandCards: [
        ...state.commandCards,
        { ...card, id: card.id ?? `card-${Date.now()}-${Math.random().toString(36).slice(2)}` },
      ].slice(-MAX_CARDS),
    })),
  dismissCard: (id) =>
    set((state) => ({ commandCards: state.commandCards.filter((card) => card.id !== id) })),
  clearCards: () => set({ commandCards: [] }),
  clearUnseen: () => set({ unseen: 0 }),
}));

/** After the agent is deleted: nothing of it stays on screen. */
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

function expectWindowThread(status: ClawStatus): void {
  if (typeof window === "undefined" || window.location.pathname !== "/agent") return;
  const conversation = new URLSearchParams(window.location.search).get("conversation");
  const threadId = conversation || status.thread_id;
  if (threadId) expectThreadOpen(threadId);
}

const SILENCE_MS = 45_000;
const BACKOFF_MS = [1000, 2000, 4000, 8000, 15000];

export async function followClawEvents(signal: AbortSignal): Promise<void> {
  const store = useClawStore;
  const epoch = getAuthSessionEpoch();
  let attempt = 0;
  let first = true;
  while (!signal.aborted && getAuthSessionEpoch() === epoch) {
    store.setState({ connection: attempt === 0 ? "connecting" : "lost" });
    const status = await refreshClawStatus();
    if (signal.aborted) return;
    if (first && status !== null) {
      expectWindowThread(status);
      first = false;
    }
    if (status === null) {
      await wait(BACKOFF_MS[Math.min(attempt, BACKOFF_MS.length - 1)], signal);
      attempt += 1;
      continue;
    }
    try {
      const after = store.getState().lastSeq;
      const response = await authFetch(`${CLAW_API}/events?after=${after}`, {
        headers: { Accept: "text/event-stream" },
        signal,
      });
      if (!response.ok || !response.body) throw new Error(`events ${response.status}`);
      store.setState({ connection: "open" });
      attempt = 0;
      for await (const event of readSseJsonEvents<ClawEvent>(response.body, SILENCE_MS)) {
        if (getAuthSessionEpoch() !== epoch) return;
        try {
          store.getState().apply(event);
        } catch (error) {
          console.error("claw event", error);
        }
      }
    } catch {
      // Dropped, or the claw routes are gone: reconnect.
    }
    if (signal.aborted) return;
    store.setState({ connection: "lost" });
    await wait(BACKOFF_MS[Math.min(attempt, BACKOFF_MS.length - 1)], signal);
    attempt += 1;
  }
}

function wait(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    const timer = window.setTimeout(resolve, ms);
    signal.addEventListener(
      "abort",
      () => {
        window.clearTimeout(timer);
        resolve();
      },
      { once: true },
    );
  });
}
