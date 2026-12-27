// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";

export type TokenLimitPeriod = "day" | "week" | "month";

export type TokenLimitSettings = {
  enabled: boolean;
  period: TokenLimitPeriod;
  limit: number;
  timezone: string;
};

export type TokenLimitStatus = {
  settings: TokenLimitSettings;
  periodStart: number;
  resetsAt: number;
  used: number;
  reached: boolean;
  warning: boolean;
  override: "granted" | "used" | null;
};

const listeners = new Set<(status: TokenLimitStatus) => void>();
let timer: ReturnType<typeof setInterval> | undefined;
let revision = 0;
const CHANGE = "unsloth:token-limit-changed";

function refresh() {
  if (!document.hidden) void fetchTokenLimitStatus("").catch(() => {});
}

function onChange(event: StorageEvent) {
  if (event.key === CHANGE) void fetchTokenLimitStatus("").catch(() => {});
}

export function subscribeTokenLimit(
  listener: (status: TokenLimitStatus) => void,
  onError?: (message: string) => void,
) {
  listeners.add(listener);
  window.addEventListener("storage", onChange);
  void fetchTokenLimitStatus("").catch((error) => {
    if (listeners.has(listener)) onError?.(error.message);
  });
  return () => {
    listeners.delete(listener);
    if (!listeners.size) {
      revision++;
      clearInterval(timer);
      timer = undefined;
      document.removeEventListener("visibilitychange", refresh);
      window.removeEventListener("storage", onChange);
    }
  };
}

async function requestTokenLimit(
  path: string,
  fallbackMessage: string,
  init?: RequestInit,
): Promise<TokenLimitStatus> {
  const started = revision;
  const res = await authFetch(`/api/token-limit${path}`, init);
  if (!res.ok) {
    throw new Error(await readFastApiError(res, fallbackMessage));
  }
  const status = (await res.json()) as TokenLimitStatus;
  if (listeners.size && (init || started === revision)) {
    revision++;
    for (const listener of listeners) listener(status);
    if (status.settings.enabled && !timer) {
      timer = setInterval(refresh, 60_000);
      document.addEventListener("visibilitychange", refresh);
    } else if (!status.settings.enabled && timer) {
      clearInterval(timer);
      timer = undefined;
      document.removeEventListener("visibilitychange", refresh);
    }
  }
  if (init) {
    try {
      localStorage.setItem(CHANGE, String(Date.now()));
    } catch {
      // Storage can be disabled.
    }
  }
  return status;
}

export function fetchTokenLimitStatus(
  fallbackMessage: string,
): Promise<TokenLimitStatus> {
  return requestTokenLimit("/status", fallbackMessage);
}

export function updateTokenLimit(
  patch: Partial<TokenLimitSettings>,
  fallbackMessage: string,
): Promise<TokenLimitStatus> {
  return requestTokenLimit("", fallbackMessage, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
}

export function overrideTokenLimit(
  fallbackMessage: string,
): Promise<TokenLimitStatus> {
  return requestTokenLimit("/override", fallbackMessage, { method: "POST" });
}
