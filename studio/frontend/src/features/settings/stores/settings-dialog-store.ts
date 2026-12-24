// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

/** One list so the type and the persisted-tab check cannot drift. */
export const SETTINGS_TABS = [
  "general",
  "profile",
  "accounts",
  "appearance",
  "resources",
  "chat",
  "characters",
  "assistants",
  "personalization",
  "sandbox",
  "voice",
  "connections",
  "connectors",
  "library",
  "knowledge",
  "data",
  "import-export",
  "api-keys",
  "remote-lan",
  "agents",
  "keyboard-shortcuts",
  "browser",
  "computer-use",
  "debugging",
  "about",
] as const;

export type SettingsTab = (typeof SETTINGS_TABS)[number];

export type SettingsScrollTarget =
  | "about-updates"
  | "agents-mcp"
  | "api-keys-audio-api"
  | "api-keys-media-api"
  | "api-keys-training-api"
  | "api-keys-decision-api"
  | "api-keys-agents"
  | "api-keys-mcp"
  | "appearance-sidebar-nav"
  | "appearance-profile-menu"
  | "chat-composer"
  | "chat-menu"
  | "chat-memory"
  | "connections-remote-tools"
  | "browser-html-network"
  | "general-hub"
  | "general-rag-embedding"
  /** Old name of sandbox-permissions, from when Permissions lived in General. */
  | "general-permissions"
  | "library-storage"
  | "remote-lan-keyless"
  | "remote-lan-cors"
  | "resources-caches"
  | "resources-engines"
  | "resources-model-memory"
  | "sandbox-os"
  | "sandbox-permissions";

export interface AudioApiRequest {
  workflow:
    | "speak"
    | "clone"
    | "edit"
    | "convert"
    | "music"
    | "separate"
    | "transcribe";
  model: string | null;
}

export interface MediaApiRequest {
  kind: "images" | "video";
  model: string | null;
}

/** The Train page's form, already narrowed to what the fine-tuning API takes. */
export interface TrainingApiRequest {
  model: string | null;
  /** The uploaded dataset's file name; null for a Hugging Face or S3 dataset. */
  datasetName: string | null;
  datasetFromHub: boolean;
  nEpochs: number;
  batchSize: number;
  seed: number;
  suffix: string | null;
  extras: Record<string, unknown>;
}

/** Which archive the Data tab should open straight into. */
export type ArchivedShelf = "chats" | "images" | "videos" | "audio";

interface OpenDialogOptions {
  memoryScope?: { projectId: string | null };
  scrollTarget?: SettingsScrollTarget;
  focusFallback?: HTMLElement | null;
  opener?: HTMLElement | null;
}

interface SettingsDialogState {
  open: boolean;
  /** Opened without naming a tab: a phone, which has no room for the rail, starts at the tab list. */
  browsing: boolean;
  activeTab: SettingsTab;
  scrollTarget: SettingsScrollTarget | null;
  // The rAF focus in settings-dialog.tsx races Radix's previous-focus capture, so restore it
  // explicitly via onCloseAutoFocus.
  opener: HTMLElement | null;
  openerFallback: HTMLElement | null;
  // DataTab uses it as its initial subpage, then clears it. See requestsFor for its lifetime.
  archivedRequested: ArchivedShelf | null;
  logFamilyRequested: string | null;
  logSourcePathRequested: string | null;
  /** Bumped per click so an identical request still reads as new. */
  logRequestSeq: number;
  // ConnectionsTab hands it to the form, then clears it. Same lifetime as archivedRequested.
  connectionRequested: string | null;
  // The Audio API card applies it, then clears it. Same lifetime as archivedRequested.
  audioApiRequested: AudioApiRequest | null;
  decisionTryRequested: string | null;
  mediaApiRequested: MediaApiRequest | null;
  trainingApiRequested: TrainingApiRequest | null;
  memoryScopeRequested: NonNullable<OpenDialogOptions["memoryScope"]> | null;
  consumeMemoryScopeRequest: () => void;
  openDialog: (tab?: SettingsTab, options?: OpenDialogOptions) => void;
  openArchivedChats: () => void;
  openArchivedMedia: (shelf: Exclude<ArchivedShelf, "chats">) => void;
  openConnectionSettings: (providerId: string, scrollTarget?: SettingsScrollTarget) => void;
  openAudioApi: (request: AudioApiRequest) => void;
  consumeAudioApiRequest: () => void;
  consumeArchivedChatsRequest: () => void;
  openLogs: (family?: string, sourcePath?: string | null) => void;
  consumeLogFamilyRequest: () => void;
  consumeConnectionRequest: () => void;
  openDecisionTry: (model: string) => void;
  consumeDecisionTryRequest: () => void;
  openMediaApi: (request: MediaApiRequest) => void;
  consumeMediaApiRequest: () => void;
  openTrainingApi: (request: TrainingApiRequest) => void;
  consumeTrainingApiRequest: () => void;
  consumeScrollTarget: (target: SettingsScrollTarget) => void;
  closeDialog: () => void;
  setActiveTab: (tab: SettingsTab) => void;
  browseTabs: () => void;
}

function captureOpener(): HTMLElement | null {
  return typeof document !== "undefined" &&
    document.activeElement instanceof HTMLElement &&
    document.activeElement !== document.body
    ? document.activeElement
    : null;
}

function focusForOpen(
  state: SettingsDialogState,
  requestedFallback: HTMLElement | null = null,
  requestedOpener?: HTMLElement | null,
) {
  if (state.open) {
    return {
      opener: state.opener,
      openerFallback: state.openerFallback,
    };
  }
  // Handoff from a dialog that closed first (the command palette).
  if (requestedOpener !== undefined) {
    return { opener: requestedOpener, openerFallback: requestedFallback };
  }
  const opener = captureOpener();
  if (opener?.closest("[data-slot=dialog-content]")) {
    return {
      opener: state.opener,
      openerFallback: state.openerFallback,
    };
  }
  return { opener, openerFallback: requestedFallback };
}

const ACTIVE_TAB_KEY = "unsloth_settings_active_tab";

function loadInitialTab(): SettingsTab {
  if (typeof window === "undefined") return "general";
  let stored: string | null = null;
  try {
    stored = window.localStorage.getItem(ACTIVE_TAB_KEY);
  } catch {
    return "general";
  }
  return (SETTINGS_TABS as readonly string[]).includes(stored ?? "")
    ? (stored as SettingsTab)
    : "general";
}

/** A navigation elsewhere abandons the scroll target. */
const SCROLL_TARGET_TAB: Record<SettingsScrollTarget, SettingsTab> = {
  "chat-composer": "chat",
  "chat-menu": "chat",
  "chat-memory": "personalization",
  "connections-remote-tools": "connections",
  "about-updates": "about",
  "agents-mcp": "agents",
  "api-keys-audio-api": "api-keys",
  "api-keys-media-api": "api-keys",
  "api-keys-training-api": "api-keys",
  "api-keys-decision-api": "api-keys",
  "api-keys-agents": "api-keys",
  "api-keys-mcp": "api-keys",
  "appearance-sidebar-nav": "appearance",
  "appearance-profile-menu": "appearance",
  "browser-html-network": "browser",
  "general-hub": "general",
  "general-rag-embedding": "general",
  "general-permissions": "sandbox",
  "library-storage": "library",
  "remote-lan-keyless": "remote-lan",
  "remote-lan-cors": "remote-lan",
  "resources-caches": "resources",
  "resources-engines": "resources",
  "resources-model-memory": "resources",
  "sandbox-os": "sandbox",
  "sandbox-permissions": "sandbox",
};

/** Permissions moved from General to the top of Sandbox; an old link still lands there. */
export function resolveScrollRequest(
  tab: SettingsTab | undefined,
  target: SettingsScrollTarget | undefined,
): { tab: SettingsTab | undefined; target: SettingsScrollTarget | undefined } {
  if (target === "general-permissions" || target === "sandbox-permissions") {
    return { tab: "sandbox", target: "sandbox-permissions" };
  }
  // Memory moved from Chat to Personalization.
  if (target === "chat-memory") {
    return { tab: "personalization", target };
  }
  return { tab, target };
}

/**
 * A request lives while the dialog is open on the tab that reads it: panels load on first view,
 * so reselecting keeps it, anything else drops it, and closing always does.
 */
function requestsFor(state: SettingsDialogState, tab: SettingsTab) {
  return {
    scrollTarget:
      state.scrollTarget && SCROLL_TARGET_TAB[state.scrollTarget] === tab
        ? state.scrollTarget
        : null,
    archivedRequested: tab === "data" ? state.archivedRequested : null,
    logFamilyRequested: tab === "debugging" ? state.logFamilyRequested : null,
    logSourcePathRequested:
      tab === "debugging" ? state.logSourcePathRequested : null,
    connectionRequested:
      tab === "connections" ? state.connectionRequested : null,
    audioApiRequested: tab === "api-keys" ? state.audioApiRequested : null,
    memoryScopeRequested:
      tab === "personalization" ? state.memoryScopeRequested : null,
  };
}

export const NO_PENDING_LOG_REQUEST = "|";

export function pendingLogRequestKey(state: {
  logFamilyRequested: string | null;
  logSourcePathRequested: string | null;
  logRequestSeq?: number;
}): string {
  if (state.logFamilyRequested == null && state.logSourcePathRequested == null)
    return NO_PENDING_LOG_REQUEST;
  return `${state.logFamilyRequested ?? ""}|${state.logSourcePathRequested ?? ""}|${state.logRequestSeq ?? 0}`;
}


export const useSettingsDialogStore = create<SettingsDialogState>((set) => ({
  open: false,
  browsing: false,
  activeTab: loadInitialTab(),
  scrollTarget: null,
  memoryScopeRequested: null,
  opener: null,
  openerFallback: null,
  archivedRequested: null,
  logFamilyRequested: null,
  logSourcePathRequested: null,
  logRequestSeq: 0,
  connectionRequested: null,
  audioApiRequested: null,
  decisionTryRequested: null,
  mediaApiRequested: null,
  trainingApiRequested: null,
  openDialog: (requestedTab, options) =>
    set((state) => {
      const { tab, target } = resolveScrollRequest(requestedTab, options?.scrollTarget);
      const next = tab ?? state.activeTab;
      const pending = requestsFor(state, next);
      return {
        open: true,
        browsing: requestedTab === undefined && (!state.open || state.browsing),
        activeTab: next,
        // A caller that names a target replaces whatever was still pending.
        scrollTarget: target ?? pending.scrollTarget,
        memoryScopeRequested:
          next === "personalization"
            ? options?.memoryScope ?? pending.memoryScopeRequested
            : null,
        archivedRequested: pending.archivedRequested,
        logFamilyRequested: pending.logFamilyRequested,
        logSourcePathRequested: pending.logSourcePathRequested,
        connectionRequested: pending.connectionRequested,
        audioApiRequested: pending.audioApiRequested,
        ...focusForOpen(state, options?.focusFallback, options?.opener),
      };
    }),
  openArchivedChats: () =>
    set((state) => ({
      open: true,
      browsing: false,
      activeTab: "data",
      scrollTarget: null,
      memoryScopeRequested: null,
      archivedRequested: "chats",
      logFamilyRequested: null,
      logSourcePathRequested: null,
      connectionRequested: null,
      audioApiRequested: null,
      ...focusForOpen(state),
    })),
  openArchivedMedia: (shelf) =>
    set((state) => ({
      open: true,
      browsing: false,
      activeTab: "data",
      scrollTarget: null,
      memoryScopeRequested: null,
      archivedRequested: shelf,
      logFamilyRequested: null,
      logSourcePathRequested: null,
      connectionRequested: null,
      audioApiRequested: null,
      ...focusForOpen(state),
    })),
  openConnectionSettings: (providerId, scrollTarget) =>
    set((state) => ({
      open: true,
      browsing: false,
      activeTab: "connections",
      scrollTarget: scrollTarget ?? null,
      memoryScopeRequested: null,
      archivedRequested: null,
      logFamilyRequested: null,
      logSourcePathRequested: null,
      connectionRequested: providerId,
      audioApiRequested: null,
      ...focusForOpen(state),
    })),
  openAudioApi: (request) =>
    set((state) => ({
      open: true,
      browsing: false,
      activeTab: "api-keys",
      scrollTarget: "api-keys-audio-api",
      memoryScopeRequested: null,
      archivedRequested: null,
      logFamilyRequested: null,
      logSourcePathRequested: null,
      connectionRequested: null,
      audioApiRequested: request,
      ...focusForOpen(state),
    })),
  consumeAudioApiRequest: () => set({ audioApiRequested: null }),
  consumeArchivedChatsRequest: () => set({ archivedRequested: null }),
  openLogs: (family, sourcePath) =>
    set((state) => ({
      open: true,
      browsing: false,
      activeTab: "debugging",
      scrollTarget: null,
      memoryScopeRequested: null,
      archivedRequested: null,
      logFamilyRequested: family ?? null,
      logSourcePathRequested: sourcePath ?? null,
      logRequestSeq: state.logRequestSeq + 1,
      connectionRequested: null,
      audioApiRequested: null,
      ...focusForOpen(state),
    })),
  consumeLogFamilyRequest: () =>
    set({ logFamilyRequested: null, logSourcePathRequested: null }),
  consumeConnectionRequest: () => set({ connectionRequested: null }),
  openDecisionTry: (model) =>
    set((state) => ({
      open: true,
      browsing: false,
      activeTab: "api-keys",
      scrollTarget: "api-keys-decision-api",
      memoryScopeRequested: null,
      archivedRequested: null,
      logFamilyRequested: null,
      logSourcePathRequested: null,
      connectionRequested: null,
      decisionTryRequested: model,
      ...focusForOpen(state),
    })),
  consumeDecisionTryRequest: () => set({ decisionTryRequested: null }),
  openMediaApi: (request) =>
    set((state) => ({
      open: true,
      browsing: false,
      activeTab: "api-keys",
      scrollTarget: "api-keys-media-api",
      memoryScopeRequested: null,
      archivedRequested: null,
      logFamilyRequested: null,
      logSourcePathRequested: null,
      connectionRequested: null,
      audioApiRequested: null,
      mediaApiRequested: request,
      trainingApiRequested: null,
      ...focusForOpen(state),
    })),
  consumeMediaApiRequest: () => set({ mediaApiRequested: null }),
  openTrainingApi: (request) =>
    set((state) => ({
      open: true,
      browsing: false,
      activeTab: "api-keys",
      scrollTarget: "api-keys-training-api",
      memoryScopeRequested: null,
      archivedRequested: null,
      logFamilyRequested: null,
      logSourcePathRequested: null,
      connectionRequested: null,
      audioApiRequested: null,
      mediaApiRequested: null,
      trainingApiRequested: request,
      ...focusForOpen(state),
    })),
  consumeTrainingApiRequest: () => set({ trainingApiRequested: null }),
  consumeMemoryScopeRequest: () => set({ memoryScopeRequested: null }),
  consumeScrollTarget: (target) =>
    set((state) => ({
      scrollTarget: state.scrollTarget === target ? null : state.scrollTarget,
    })),
  // Do NOT clear `opener`: onCloseAutoFocus reads it on the render after `open: false`.
  closeDialog: () =>
    set({
      open: false,
      scrollTarget: null,
      memoryScopeRequested: null,
      archivedRequested: null,
      logFamilyRequested: null,
      logSourcePathRequested: null,
      connectionRequested: null,
      audioApiRequested: null,
      decisionTryRequested: null,
      mediaApiRequested: null,
      trainingApiRequested: null,
    }),
  browseTabs: () => set({ browsing: true }),
  setActiveTab: (tab) => {
    try {
      window.localStorage.setItem(ACTIVE_TAB_KEY, tab);
    } catch {
      // ignore storage failures
    }
    set((state) => ({ activeTab: tab, browsing: false, ...requestsFor(state, tab) }));
  },
}));
