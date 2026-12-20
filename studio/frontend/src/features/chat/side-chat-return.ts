// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createContext } from "react";
import { useSelectionQuotes } from "./quotes/selection-quotes-store";

/** The browser store `chat` a side chat belongs to; empty outside a side chat. */
export const SideChatOriginContext = createContext<() => string>(() => "");

type MainChat = { chat: () => string; composerKey: () => string };

let mainChat: MainChat | null = null;

/** Set by the main chat's bridge while it is on screen. */
export function setMainChat(next: MainChat | null): void {
  mainChat = next;
}

/**
 * Adds a side chat reply to the main chat's next message, as a quote chip in its composer.
 * False when the side chat's own chat is no longer the one shown: never into another chat.
 */
export function sendToMainChat(origin: string, text: string): boolean {
  const body = text.trim();
  if (!mainChat || !body || !origin || mainChat.chat() !== origin) return false;
  const key = mainChat.composerKey();
  if (!key) return false;
  useSelectionQuotes.getState().add(key, body, null);
  return true;
}
