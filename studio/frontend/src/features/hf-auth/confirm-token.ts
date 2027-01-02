// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// eslint-disable-next-line no-restricted-imports
import { AUTH_SESSION_CLEARED_EVENT } from "@/features/auth/session-events";
// eslint-disable-next-line no-restricted-imports
import { useHfTokenStore } from "@/features/hub/stores/hf-token-store";
// eslint-disable-next-line no-restricted-imports
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { type HfTokenValidationResult, validateHfToken } from "./api";
import { useHfTokenWarningStore } from "./store";

export interface PreparedHfToken {
  proceed: boolean;
  token: string | null;
}

interface PrepareHfTokenOptions {
  allowAnonymous?: boolean;
  request?: typeof import("@/features/auth").authFetch;
  active?: () => boolean;
}

const anonymousForSession = new Set<string>();

const VALIDATION_REUSE_MS = 15_000;
let cacheGeneration = 0;
const recentlyValid = new Map<string, number>();
const inFlight = new Map<string, Promise<HfTokenValidationResult>>();

// Raw bearer tokens: expire them.
function dropExpiredValidations(now: number): void {
  for (const [cached, validAt] of recentlyValid) {
    if (now - validAt >= VALIDATION_REUSE_MS) {
      recentlyValid.delete(cached);
    }
  }
}

function validateOncePerBurst(token: string, send?: PrepareHfTokenOptions["request"]): Promise<HfTokenValidationResult> {
  const now = Date.now();
  dropExpiredValidations(now);
  const validAt = recentlyValid.get(token);
  if (validAt != null && now - validAt < VALIDATION_REUSE_MS) {
    return Promise.resolve({ status: "valid", retryAfterSeconds: null });
  }
  const pending = inFlight.get(token);
  if (pending) {
    return pending;
  }
  const generation = cacheGeneration;
  const request = validateHfToken(token, send)
    .then((result) => {
      if (result.status === "valid" && generation === cacheGeneration) {
        recentlyValid.set(token, Date.now());
      }
      return result;
    })
    .finally(() => {
      if (inFlight.get(token) === request) {
        inFlight.delete(token);
      }
    });
  inFlight.set(token, request);
  return request;
}

export function forgetHfTokenValidation(token?: string): void {
  cacheGeneration += 1;
  if (token == null) {
    recentlyValid.clear();
    inFlight.clear();
    return;
  }
  recentlyValid.delete(token);
  inFlight.delete(token);
}

if (typeof window !== "undefined") {
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, () => {
    forgetHfTokenValidation();
  });
}

let lastKnownStoredToken: string | null = null;
let tokenChangeSubscribed = false;

// Lazy: import cycles throw
function ensureTokenChangeSubscription(): void {
  if (tokenChangeSubscribed || typeof useHfTokenStore.subscribe !== "function") {
    return;
  }
  tokenChangeSubscribed = true;
  lastKnownStoredToken = useHfTokenStore.getState().token?.trim() ?? "";
  useHfTokenStore.subscribe((state) => {
    const next = state.token?.trim() ?? "";
    if (lastKnownStoredToken != null && lastKnownStoredToken !== next) {
      forgetHfTokenValidation(lastKnownStoredToken);
    }
    lastKnownStoredToken = next;
  });
}

export async function prepareHfTokenForUse(
  token: string | null | undefined,
  options: PrepareHfTokenOptions = {},
): Promise<PreparedHfToken> {
  ensureTokenChangeSubscription();
  const normalized = token?.trim() ?? "";
  if (!normalized) {
    return { proceed: true, token: null };
  }
  const allowAnonymous = options.allowAnonymous ?? true;
  if (allowAnonymous && anonymousForSession.has(normalized)) {
    return { proceed: true, token: null };
  }

  let validation: HfTokenValidationResult;
  try {
    validation = await validateOncePerBurst(normalized, options.request);
  } catch {
    if (options.active && !options.active()) return { proceed: false, token: null };
    return { proceed: true, token: normalized };
  }
  if (options.active && !options.active()) return { proceed: false, token: null };
  if (validation.status !== "invalid") {
    return { proceed: true, token: normalized };
  }

  const decision = await useHfTokenWarningStore
    .getState()
    .requestDecision(allowAnonymous);
  if (options.active && !options.active()) return { proceed: false, token: null };
  if (decision === "anonymous") {
    anonymousForSession.add(normalized);
    const tokenStore = useHfTokenStore.getState();
    if (tokenStore.token === normalized) {
      tokenStore.clearToken();
    }
    forgetHfTokenValidation(normalized);
    return { proceed: true, token: null };
  }
  if (decision === "replace") {
    useSettingsDialogStore.getState().openDialog("general");
  }
  return { proceed: false, token: normalized };
}
