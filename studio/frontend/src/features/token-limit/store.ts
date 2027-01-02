// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  AUTH_SESSION_CLEARED_EVENT,
  authFetch,
  getAuthSessionEpoch,
} from "@/features/auth";
import { subscribeResidentStatusRefresh } from "@/features/hub/lib/resident-status-refresh";
import { translate } from "@/i18n";
import { useEffect } from "react";
import { create } from "zustand";
import type { TokenLimit, TokenLimitMeter } from "./limit";

const PATH = "/api/settings/token-limit";
const DISMISSED_KEY = "unsloth_token_limit_dismissed";
const CHANGE_KEY = "unsloth_token_limit_changed";
const POLL_MS = 20_000;

export class TokenLimitError extends Error {
  readonly status: number;

  constructor(status: number) {
    super(`Token limit request failed with ${status}`);
    this.name = "TokenLimitError";
    this.status = status;
  }
}

export const passwordRefused = (error: unknown) =>
  error instanceof TokenLimitError && error.status === 403;

export function tokenLimitErrorText(error: unknown): string {
  if (passwordRefused(error)) return translate("tokenLimit.correctPassword");
  const slowedDown = error instanceof TokenLimitError && error.status === 429;
  return translate(
    slowedDown ? "tokenLimit.tooManyTries" : "tokenLimit.failed",
  );
}

type TokenLimitState = {
  limit: TokenLimit | null;
  dismissed: string | null;
  settled: boolean;
};

const useStore = create<TokenLimitState>(() => ({
  limit: null,
  dismissed: localStorage.getItem(DISMISSED_KEY),
  settled: false,
}));

window.addEventListener(AUTH_SESSION_CLEARED_EVENT, () => {
  localStorage.removeItem(DISMISSED_KEY);
  useStore.setState({ limit: null, dismissed: null, settled: false });
});

const warningKey = (limit: TokenLimit, meter: TokenLimitMeter) =>
  [limit.resets_at, meter.scope, meter.limit].join();

export function dismissWarning(limit: TokenLimit, meter: TokenLimitMeter) {
  const dismissed = warningKey(limit, meter);
  localStorage.setItem(DISMISSED_KEY, dismissed);
  useStore.setState({ dismissed });
}

export const useWarningDismissed = (meter: TokenLimitMeter | null) =>
  useStore(
    ({ limit, dismissed }) =>
      limit !== null &&
      meter !== null &&
      dismissed === warningKey(limit, meter),
  );

let revision = 0;

async function request(
  path = "",
  method = "GET",
  body?: Record<string, unknown>,
): Promise<TokenLimit> {
  const session = getAuthSessionEpoch();
  const started = ++revision;
  const response = await authFetch(`${PATH}${path}`, {
    method,
    ...(body && {
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  });
  if (!response.ok) throw new TokenLimitError(response.status);
  const limit = (await response.json()) as TokenLimit;
  if (getAuthSessionEpoch() !== session) return limit;
  if (method !== "GET") {
    // A read started before the save completed can still see the old plan.
    revision++;
    try {
      localStorage.setItem(CHANGE_KEY, String(Date.now()));
    } catch {}
  } else if (started !== revision) {
    return limit;
  }
  useStore.setState({ limit });
  return limit;
}

export const refreshTokenLimit = () =>
  request()
    .catch(() => null)
    .finally(() => useStore.setState({ settled: true }));

export const useTokenLimitSettled = () => useStore((state) => state.settled);

export const changeTokenLimit = (
  change: Partial<TokenLimit> & { password?: string },
) => request("", "PUT", change);

export const setTokenLimitPassword = (
  newPassword: string | null,
  password?: string,
) => request("/password", "PUT", { new_password: newPassword, password });

export const allowExtraReply = (password?: string) =>
  request("/extra-reply", "POST", { password });

export const useTokenLimitIsOn = () =>
  useStore((state) => state.limit?.enabled === true);

export const useSavedTokenLimit = () => useStore((state) => state.limit);

let views = 0;
let stopWatching = () => {};

function watch(): () => void {
  let stopPolling: (() => void) | undefined;
  const refresh = () => void refreshTokenLimit();
  const schedule = () => {
    stopPolling?.();
    if (useStore.getState().limit?.enabled === false) return;
    const unsubscribe = subscribeResidentStatusRefresh(refresh);
    const poll = window.setInterval(() => {
      if (!document.hidden) refresh();
    }, POLL_MS);
    stopPolling = () => {
      window.clearInterval(poll);
      unsubscribe();
      stopPolling = undefined;
    };
  };
  const changed = (event: StorageEvent) => {
    if (event.key === CHANGE_KEY) refresh();
  };
  window.addEventListener("storage", changed);
  const stop = useStore.subscribe((state, previous) => {
    if (state.limit?.enabled !== previous.limit?.enabled) schedule();
  });
  schedule();
  refresh();
  return () => {
    stopPolling?.();
    window.removeEventListener("storage", changed);
    stop();
  };
}

export function watchTokenLimit() {
  if (++views === 1) stopWatching = watch();
  return () => {
    if (--views === 0) stopWatching();
  };
}

export function useTokenLimit(): TokenLimit | null {
  useEffect(watchTokenLimit, []);
  return useSavedTokenLimit();
}
