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
import { DEFAULT_TRANSLATE_MODEL } from "./models";
import type { TranslateHistoryEntry } from "./translate-history";

const URL = "/api/settings/translate-history";

async function entries(
  request: Promise<Response>,
  fallback: string,
  key = "entries",
): Promise<unknown> {
  const res = await request;
  if (!res.ok) throw new Error(await readFastApiError(res, fallback));
  return ((await res.json()) as Record<string, unknown>)[key];
}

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

export const clearTranslateHistory = (ids: string[]) =>
  entries(
    send("DELETE", URL, { ids }),
    "Failed to clear the translation history",
  );

const PREFERENCES_URL = "/api/settings/client-preferences";

export async function loadTranslateModel() {
  const res = await send("GET", PREFERENCES_URL);
  if (!res.ok) throw new Error(await readFastApiError(res, "Failed to load preferences"));
  const { translate, restoreId } = await res.json();
  return translate ?? (restoreId ? { modelId: DEFAULT_TRANSLATE_MODEL } : null);
}

export const saveTranslateModel = async (translate: {
  modelId: string;
  customModel: unknown;
}) => {
  await entries(
    send("PUT", PREFERENCES_URL, { translate }),
    "Failed to save preferences",
    "translate",
  );
};
