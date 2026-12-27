// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";

export type ClientPreferences = {
  saved: boolean;
  updatedAt: number | null;
  interfaceScale: number | null;
  browser: Record<string, unknown> | null;
  chat: Record<string, unknown> | null;
  plusMenu: Record<string, unknown> | null;
  material: Record<string, unknown> | null;
  timeFormat: string | null;
  spellcheck: boolean | null;
  translate: Record<string, unknown> | null;
  globalSystemPrompt: Record<string, unknown> | null;
  characters: Record<string, unknown> | null;
};

export type ClientPreferencesChanges = Partial<
  Omit<ClientPreferences, "saved" | "updatedAt">
>;

export type ChatBackgroundRecord = {
  saved: boolean;
  updatedAt: number | null;
  adjustments: Record<string, unknown> | null;
  image: { sha256: string; type: string; size: number } | null;
};

async function json<T>(res: Response, fallback: string): Promise<T> {
  if (!res.ok) throw new Error(await readFastApiError(res, fallback));
  return (await res.json()) as T;
}

export async function loadClientPreferences(): Promise<ClientPreferences> {
  const prefs = await json<ClientPreferences>(
    await authFetch("/api/settings/client-preferences"),
    "Failed to load preferences",
  );
  // A migration PUT could overwrite a newer choice from another browser.
  if (prefs.chat?.thinkingVisibility === "auto" && prefs.chat.thinkingDefault == null) {
    prefs.chat.thinkingVisibility = "collapsed";
  }
  return prefs;
}

export async function saveClientPreferences(
  data: ClientPreferencesChanges,
): Promise<ClientPreferences> {
  const { chat } = data;
  if (chat?.thinkingVisibility != null) {
    data = { ...data, chat: { ...chat, thinkingDefault: 1 } };
  }
  return json(
    await authFetch("/api/settings/client-preferences", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    }),
    "Failed to save preferences",
  );
}

export async function loadChatBackground(): Promise<ChatBackgroundRecord> {
  return json(
    await authFetch("/api/settings/chat-background"),
    "Failed to load the background",
  );
}

export async function loadChatBackgroundImage(): Promise<Blob> {
  const res = await authFetch("/api/settings/chat-background/image");
  if (!res.ok) {
    throw new Error(await readFastApiError(res, "Failed to load the background"));
  }
  return res.blob();
}

export async function saveChatBackgroundImage(
  blob: Blob,
): Promise<ChatBackgroundRecord> {
  return json(
    await authFetch("/api/settings/chat-background/image", {
      method: "PUT",
      headers: { "Content-Type": blob.type || "application/octet-stream" },
      body: blob,
    }),
    "Failed to save the background",
  );
}

export async function saveChatBackgroundAdjustments(
  adjustments: Record<string, unknown>,
): Promise<ChatBackgroundRecord> {
  return json(
    await authFetch("/api/settings/chat-background", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ adjustments }),
    }),
    "Failed to save the background",
  );
}

export async function clearChatBackground(): Promise<ChatBackgroundRecord> {
  return json(
    await authFetch("/api/settings/chat-background", { method: "DELETE" }),
    "Failed to remove the background",
  );
}
