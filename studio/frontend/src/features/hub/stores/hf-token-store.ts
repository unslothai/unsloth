// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { AUTH_SESSION_CLEARED_EVENT } from "../../auth/session-events.ts";
import { reconcileLegacyHfToken } from "../../credentials/reconciliation.ts";
import { isCustomHfEndpoint } from "../../../lib/hf-endpoint.ts";

import { create } from "zustand";
type HfTokenApi = typeof import("../api/hf-token-api");

async function loadHfTokenApi(): Promise<HfTokenApi> {
  return import("../api/hf-token-api");
}

const HF_TOKEN_KEY = "unsloth_hf_token";
const LEGACY_TRAINING_KEY = "unsloth_training_config_v1";
const HF_TOKEN_MIGRATION_KEY = "unsloth_hf_token_migration_v1";

const HF_TOKEN_SYNC_KEY = "unsloth_hf_token_backend_revision";

let backendNotificationRevision = 0;

let stagedLegacyToken = "";

function canUseStorage(): boolean {
  return typeof window !== "undefined";
}

export function normalizeHfToken(raw: string): string {
  return raw.replace(/^[\s"']+|[\s"']+$/g, "");
}

function loadLegacyToken(): string {

  if (!canUseStorage()) return stagedLegacyToken;
  try {
    const direct = window.localStorage.getItem(HF_TOKEN_KEY);
    const migrationCopy = window.localStorage.getItem(HF_TOKEN_MIGRATION_KEY);
    if (migrationCopy !== null) return normalizeHfToken(migrationCopy);
    if (direct !== null) return normalizeHfToken(direct);
    const legacy = window.localStorage.getItem(LEGACY_TRAINING_KEY);
    if (!legacy) return stagedLegacyToken;
    const parsed = JSON.parse(legacy) as { state?: Record<string, unknown> };
    const token = parsed?.state?.hfToken;
    return typeof token === "string"
      ? normalizeHfToken(token)
      : stagedLegacyToken;
  } catch {
    return stagedLegacyToken;
  }
}

function removeLegacyToken(expectedToken: string): void {
  const expected = normalizeHfToken(expectedToken);
  if (!expected) return;
  if (normalizeHfToken(stagedLegacyToken) === expected) stagedLegacyToken = "";
  if (!canUseStorage()) return;
  try {
    const direct = window.localStorage.getItem(HF_TOKEN_KEY);
    if (direct !== null && normalizeHfToken(direct) === expected) {
      window.localStorage.removeItem(HF_TOKEN_KEY);
    }
    const migrationCopy = window.localStorage.getItem(HF_TOKEN_MIGRATION_KEY);
    if (migrationCopy !== null && normalizeHfToken(migrationCopy) === expected) {
      window.localStorage.removeItem(HF_TOKEN_MIGRATION_KEY);
    }
    const raw = window.localStorage.getItem(LEGACY_TRAINING_KEY);
    if (!raw) return;
    const parsed = JSON.parse(raw) as { state?: Record<string, unknown> };
    const trainingToken = parsed.state?.hfToken;
    if (
      !parsed.state ||
      typeof trainingToken !== "string" ||
      normalizeHfToken(trainingToken) !== expected
    ) {
      return;
    }
    delete parsed.state.hfToken;
    window.localStorage.setItem(LEGACY_TRAINING_KEY, JSON.stringify(parsed));
  } catch {
    // Keep legacy data untouched on malformed/unavailable storage.
  }
}

let persistenceRevision = 0;
let persistenceChain: Promise<void> = Promise.resolve();
let lastPersistedToken = "";

function announcePersistedTokenChange(): void {
  if (!canUseStorage()) return;
  try {
    window.localStorage.setItem(
      HF_TOKEN_SYNC_KEY,
      `${Date.now()}:${Math.random().toString(36).slice(2)}`,
    );
  } catch {
    // The current tab is already synchronized; cross-tab sync is best effort.
  }
}

function persistenceErrorMessage(error: unknown): string {
  return error instanceof Error
    ? error.message
    : "Could not save the Hugging Face token.";
}

function persistTokenToBackend(token: string): void {
  const revision = ++persistenceRevision;
  forgetUnavailableRetry();
  const sessionRevision = authSessionRevision;
  useHfTokenStore.setState({ isPersisting: true, persistenceError: null });
  persistenceChain = persistenceChain
    .catch(() => undefined)
    .then(async () => {
      // In-flight writes stay ordered, so an older response never wins last.
      if (revision !== persistenceRevision) return;

      const legacyTokenBeforeSave = loadLegacyToken();
      try {
        const { clearSavedHfToken, loadSavedHfToken, saveHfToken } =
          await loadHfTokenApi();
        const notificationRevisionBeforeWrite = backendNotificationRevision;
        let response = token
          ? await saveHfToken(token)
          : await clearSavedHfToken();

        if (notificationRevisionBeforeWrite !== backendNotificationRevision) {
          // Re-read until no cross-tab notification arrives during the GET.
          let notificationRevision: number;
          do {
            notificationRevision = backendNotificationRevision;
            response = await loadSavedHfToken();
          } while (notificationRevision !== backendNotificationRevision);
        }
        const persistedToken = response.token
          ? normalizeHfToken(response.token)
          : "";
        if (sessionRevision !== authSessionRevision) return;
        lastPersistedToken = persistedToken;
        if (revision === persistenceRevision) {
          removeLegacyToken(legacyTokenBeforeSave);
          announcePersistedTokenChange();
          useHfTokenStore.setState({
            token: persistedToken,
            isPersisting: false,
            persistenceError: null,
          });
        }
      } catch (error) {
        if (revision === persistenceRevision) {
          useHfTokenStore.setState({
            token: lastPersistedToken,
            isPersisting: false,
            persistenceError: persistenceErrorMessage(error),
          });
        }
      }
    });
}


export async function waitForHfTokenPersistence(): Promise<void> {
  while (true) {
    const revision = persistenceRevision;
    await persistenceChain;
    if (revision !== persistenceRevision) continue;
    const state = useHfTokenStore.getState();
    if (state.isPersisting) continue;
    if (state.persistenceError) throw new Error(state.persistenceError);
    return;
  }
}


interface HfTokenStore {
  token: string;
  isPersisting: boolean;
  persistenceError: string | null;
  setToken: (value: string) => void;
  clearToken: () => void;
}

export const useHfTokenStore = create<HfTokenStore>((set) => {
  const applyNormalizedToken = (value: string) => {
    const token = normalizeHfToken(value);
    set((state) => (state.token === token ? state : { token }));
    return token;
  };
  return {
    // Legacy value remains until authenticated bootstrap reconciles it.
    token: loadLegacyToken(),

    isPersisting: false,
    persistenceError: null,
    setToken: (value) => {
      persistTokenToBackend(applyNormalizedToken(value));
    },
    clearToken: () => {
      applyNormalizedToken("");
      persistTokenToBackend("");
    },
  };
});

let serverCredentialHydrated = false;

let authSessionRevision = 0;

export function stageLegacyHfTokenForMigration(value: string): void {
  if (serverCredentialHydrated) return;
  const token = normalizeHfToken(value);
  if (!token) return;
  stagedLegacyToken ||= token;
  if (canUseStorage()) {
    try {
      window.localStorage.setItem(HF_TOKEN_MIGRATION_KEY, token);
    } catch {
      // The in-memory copy still keeps this session working.
    }
  }
  if (!useHfTokenStore.getState().token) {
    useHfTokenStore.setState({ token });
  }
}



const UNAVAILABLE_RETRY_MS = 60_000;
const UNAVAILABLE_RETRIES = 15;
let unavailableRetry: ReturnType<typeof setTimeout> | null = null;
let unavailableRetriesLeft = UNAVAILABLE_RETRIES;

function forgetUnavailableRetry(): void {
  if (unavailableRetry !== null) clearTimeout(unavailableRetry);
  unavailableRetry = null;
  unavailableRetriesLeft = UNAVAILABLE_RETRIES;
}

function readAgainLater(error: unknown): void {
  if ((error as { status?: number } | null)?.status !== 503) return;
  if (unavailableRetry !== null || unavailableRetriesLeft <= 0) return;
  unavailableRetriesLeft -= 1;
  unavailableRetry = setTimeout(() => {
    unavailableRetry = null;
    void hydrateHfTokenFromBackend().catch(() => undefined);
  }, UNAVAILABLE_RETRY_MS);
}

let hydrationPromise: Promise<void> | null = null;
let hydrationReplayRequested = false;

export function hydrateHfTokenFromBackend(): Promise<void> {
  if (hydrationPromise) return hydrationPromise;
  const sessionRevision = authSessionRevision;
  const persistenceRevisionAtStart = persistenceRevision;
  const persistenceWasPending = useHfTokenStore.getState().isPersisting;
  const canApplyHydratedToken = () =>
    !persistenceWasPending && persistenceRevisionAtStart === persistenceRevision;
  const assertCurrentSession = () => {
    if (sessionRevision !== authSessionRevision) {
      throw new Error("Authentication session changed during credential hydration.");
    }
  };

  hydrationPromise = (async () => {
    const { loadSavedHfToken, migrateHfToken } = await loadHfTokenApi();
    await reconcileLegacyHfToken({
      loadSavedToken: async () => {
        const response = await loadSavedHfToken();
        assertCurrentSession();
        serverCredentialHydrated = true;
        return response;
      },
      getLegacyToken: () => {
        assertCurrentSession();
        return loadLegacyToken();
      },
      saveLegacyToken: async (token) => {
        const response = await migrateHfToken(token);
        assertCurrentSession();
        return response;
      },
      applyToken: (token) => {
        assertCurrentSession();
        if (!canApplyHydratedToken()) return;
        lastPersistedToken = normalizeHfToken(token);
        useHfTokenStore.setState({
          token: lastPersistedToken,
          isPersisting: false,
          persistenceError: null,
        });
      },
      removeLegacyToken: (expectedToken) => {
        assertCurrentSession();
        removeLegacyToken(expectedToken);
      },
    });
    if (sessionRevision === authSessionRevision) forgetUnavailableRetry();
  })()
    .catch((error: unknown) => {
      if (sessionRevision === authSessionRevision && canApplyHydratedToken()) readAgainLater(error);
      throw error;
    })
    .finally(() => {
      if (sessionRevision === authSessionRevision) hydrationPromise = null;
    });
  return hydrationPromise;
}


export async function refreshHfTokenFromBackend(): Promise<void> {

  backendNotificationRevision += 1;
  if (!hydrationPromise) return hydrateHfTokenFromBackend();
  hydrationReplayRequested = true;
  try {
    await hydrationPromise;
  } catch {
    // The replay is the authoritative retry.
  }
  if (!hydrationReplayRequested) return;
  hydrationReplayRequested = false;
  return hydrateHfTokenFromBackend();
}

function resetHfCredentialSession(): void {
  authSessionRevision += 1;
  persistenceRevision += 1;
  forgetUnavailableRetry();
  hydrationPromise = null;
  hydrationReplayRequested = false;
  serverCredentialHydrated = false;

  stagedLegacyToken = "";
  lastPersistedToken = "";
  useHfTokenStore.setState({
    token: "",
    isPersisting: false,
    persistenceError: null,
  });
}

if (typeof window !== "undefined") {
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, resetHfCredentialSession);

  window.addEventListener("storage", (event) => {
    if (event.key !== HF_TOKEN_SYNC_KEY || !event.newValue) return;
    void refreshHfTokenFromBackend().catch(() => undefined);
  });
}

export function getHfToken(): string {
  return useHfTokenStore.getState().token;
}

export function mirrorHfTokenInto<T extends { hfToken: string }>(store: {
  getState: () => T;
  setState: (partial: Partial<T>) => void;
}): () => void {
  store.setState({ hfToken: getHfToken() } as Partial<T>);
  return useHfTokenStore.subscribe((state) => {
    if (store.getState().hfToken !== state.token) {
      store.setState({ hfToken: state.token } as Partial<T>);
    }
  });
}

/** huggingface.co only issues `hf_` tokens; a custom endpoint may issue any. */
export function hfApiToken(
  token: string | undefined | null,
): string | undefined {
  const normalized = token ? normalizeHfToken(token) : "";
  if (!normalized) return undefined;
  return normalized.startsWith("hf_") || isCustomHfEndpoint() ? normalized : undefined;
}
