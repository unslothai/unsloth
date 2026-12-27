// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { subscribeResidentStatusRefresh } from "@/features/hub/lib/resident-status-refresh";
import { useEffect } from "react";
import { create } from "zustand";
import type { TokenLimit } from "./limit";

const PATH = "/api/settings/token-limit";
const POLL_MS = 20_000;

export class TokenLimitError extends Error {
  readonly status: number;

  constructor(status: number) {
    super(`Token limit request failed with ${status}`);
    this.name = "TokenLimitError";
    this.status = status;
  }
}

const useStore = create<{ limit: TokenLimit | null }>(() => ({ limit: null }));

async function request(
  path = "",
  method = "GET",
  body?: Record<string, unknown>,
): Promise<TokenLimit> {
  const response = await authFetch(`${PATH}${path}`, {
    method,
    ...(body && {
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  });
  if (!response.ok) throw new TokenLimitError(response.status);
  const limit = (await response.json()) as TokenLimit;
  useStore.setState({ limit });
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

/** The account's limit, kept current while one is set. */
export function useTokenLimit(): TokenLimit | null {
  const limit = useStore((state) => state.limit);
  const enabled = limit?.enabled === true;
  const resetsAt = limit?.resets_at ?? 0;

  useEffect(() => {
    void refreshTokenLimit();
    return subscribeResidentStatusRefresh(() => void refreshTokenLimit());
  }, []);

  useEffect(() => {
    if (!enabled) return;
    const poll = window.setInterval(() => {
      if (!document.hidden || Date.now() >= resetsAt) void refreshTokenLimit();
    }, POLL_MS);
    return () => window.clearInterval(poll);
  }, [enabled, resetsAt]);

  return limit;
}
