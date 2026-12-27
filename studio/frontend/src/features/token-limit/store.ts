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
};

const useStore = create<TokenLimitState>(() => ({
  limit: null,
  dismissed: localStorage.getItem(DISMISSED_KEY),
}));

window.addEventListener(AUTH_SESSION_CLEARED_EVENT, () => {
  localStorage.removeItem(DISMISSED_KEY);
  useStore.setState({ limit: null, dismissed: null });
});

const warningKey = (limit: TokenLimit, meter: TokenLimitMeter) =>
  [limit.resets_at, meter.scope, meter.limit].join();

/** Hides this 80% warning until the limit resets or changes. */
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

async function request(
  path = "",
  method = "GET",
  body?: Record<string, unknown>,
): Promise<TokenLimit> {
  const session = getAuthSessionEpoch();
  const response = await authFetch(`${PATH}${path}`, {
    method,
    ...(body && {
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  });
  if (!response.ok) throw new TokenLimitError(response.status);
  const limit = (await response.json()) as TokenLimit;
  if (getAuthSessionEpoch() === session) useStore.setState({ limit });
  return limit;
}

export const refreshTokenLimit = () => request().catch(() => null);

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

/** What the last answer said, without asking again. */
export const useSavedTokenLimit = () => useStore((state) => state.limit);

let views = 0;
let stopWatching = () => {};

function watch(): () => void {
  const poll = window.setInterval(() => {
    const { limit } = useStore.getState();
    // Without an answer yet, ask again: one failed request must not hide the limit.
    if (limit && !limit.enabled) return;
    if (!document.hidden || Date.now() >= (limit?.resets_at ?? 0)) {
      void refreshTokenLimit();
    }
  }, POLL_MS);
  const unsubscribe = subscribeResidentStatusRefresh(
    () => void refreshTokenLimit(),
  );
  return () => {
    window.clearInterval(poll);
    unsubscribe();
  };
}

/** The account's limit, kept current while one is set: asked for once however many views show it. */
export function useTokenLimit(): TokenLimit | null {
  useEffect(() => {
    views += 1;
    if (views === 1) {
      void refreshTokenLimit();
      stopWatching = watch();
    }
    return () => {
      views -= 1;
      if (views === 0) stopWatching();
    };
  }, []);
  return useSavedTokenLimit();
}
