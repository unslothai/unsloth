// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch, getAuthSessionEpoch } from "@/features/auth";
import {
  accountTransitionPending,
  BROWSER_ACCOUNT_FENCE_KEY,
  BROWSER_ACCOUNT_KEY,
  sameBrowserAccount,
} from "@/lib/account-transition";
import { readFastApiError } from "@/lib/format-fastapi-error";
import type { TranslateHistoryEntry } from "./translate-history";

const URL = "/api/settings/translate-history";

async function entries(
  request: Promise<Response>,
  fallback: string,
): Promise<unknown> {
  const res = await request;
  if (!res.ok) throw new Error(await readFastApiError(res, fallback));
  return ((await res.json()) as { entries?: unknown }).entries;
}

// A 401 replay after another tab signs in would carry this account's history to the next one;
// the epoch only sees this tab's sign-ins, the account markers see the other tabs'.
function send(method: string, path: string, body?: unknown) {
  const epoch = getAuthSessionEpoch();
  const account = localStorage.getItem(BROWSER_ACCOUNT_KEY);
  return authFetch(
    path,
    {
      method,
      ...(body === undefined
        ? {}
        : {
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
          }),
    },
    {
      beforeRetry: () => {
        if (
          getAuthSessionEpoch() !== epoch ||
          accountTransitionPending() ||
          localStorage.getItem(BROWSER_ACCOUNT_FENCE_KEY) ||
          !sameBrowserAccount(account)
        )
          throw new Error("The account changed.");
      },
    },
  );
}

export const loadTranslateHistory = () =>
  entries(send("GET", URL), "Failed to load the translation history");

export const addTranslateHistory = (
  entry: TranslateHistoryEntry,
  removes: string[],
) =>
  entries(
    send("POST", URL, { entry, removes }),
    "Failed to save the translation",
  );

export const importTranslateHistory = (history: TranslateHistoryEntry[]) =>
  entries(
    send("POST", `${URL}/import`, { entries: history }),
    "Failed to save the translation history",
  );

export const removeTranslateHistory = (id: string) =>
  entries(
    send("DELETE", `${URL}/${encodeURIComponent(id)}`),
    "Failed to delete the translation",
  );

export const clearTranslateHistory = () =>
  entries(send("DELETE", URL), "Failed to clear the translation history");
