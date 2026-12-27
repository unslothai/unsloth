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
import type { TokenLimit } from "./limit";

const PATH = "/api/settings/token-limit";
const DISMISSED_KEY = "unsloth_token_limit_dismissed";
const POLL_MS = 20_000;
// An allowed extra reply can start in any chat or tab.
const POLL_WHILE_READY_MS = 3_000;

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
  askedAt: number;
  dismissed: string | null;
};

const useStore = create<TokenLimitState>(() => ({
  limit: null,
  askedAt: 0,
  dismissed: localStorage.getItem(DISMISSED_KEY),
}));

window.addEventListener(AUTH_SESSION_CLEARED_EVENT, () => {
  localStorage.removeItem(DISMISSED_KEY);
  useStore.setState({ limit: null, dismissed: null });
});

/** Hides the 80% warning until the limit resets. */
export function dismissWarning({ resets_at }: TokenLimit): void {
  localStorage.setItem(DISMISSED_KEY, String(resets_at));
  useStore.setState({ dismissed: String(resets_at) });
}

export const useWarningDismissed = () =>
  useStore(
    ({ limit, dismissed }) =>
      limit !== null && dismissed === String(limit.resets_at),
  );

async function request(
  path = "",
  method = "GET",
  body?: Record<string, unknown>,
): Promise<TokenLimit> {
  const session = getAuthSessionEpoch();
  useStore.setState({ askedAt: Date.now() });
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

/** What the last answer said, without asking again. */
export const useSavedTokenLimit = () => useStore((state) => state.limit);

let views = 0;
let stopWatching = () => {};

function watch(): () => void {
  const poll = window.setInterval(() => {
    const { limit, askedAt } = useStore.getState();
    if (!limit?.enabled) return;
    const every = limit.extra_reply === "ready" ? POLL_WHILE_READY_MS : POLL_MS;
    const due = !document.hidden || Date.now() >= limit.resets_at;
    if (due && Date.now() - askedAt >= every) void refreshTokenLimit();
  }, POLL_WHILE_READY_MS);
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
