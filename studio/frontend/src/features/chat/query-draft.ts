// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createContext } from "react";
import { createNavigationNonce } from "../../lib/navigation-nonce.ts";
import {
  LIBRARY_DRAFT_ID_PREFIX,
  QUERY_DRAFT_ID_PREFIX,
  composerDraftKey,
  composerPasteDraftKey,
  writeComposerDraft,
} from "./utils/composer-draft.ts";

export const NewChatNonceContext = createContext<string | null>(null);

const temporaryQueries = new Map<string, string>();

// Never sends: any page can link to a local Studio.
export function seedQueryDraft(text: string, temporary: boolean): string {
  const nonce = QUERY_DRAFT_ID_PREFIX + createNavigationNonce();
  if (temporary) temporaryQueries.set(composerDraftKey(nonce), text);
  else writeComposerDraft(composerDraftKey(nonce), text);
  return nonce;
}

let serverForNewChat: string | null = null;

// Kept out of the URL: a link from another page must not switch an app on.
export function sendServerToNewChat(id: string): void {
  serverForNewChat = id;
}

export function takeServerForNewChat(): string | null {
  const id = serverForNewChat;
  serverForNewChat = null;
  return id;
}

const RESUME_KEY = "chat-query-resume";

export function rememberQueryDraftToResume(nonce: string): void {
  try {
    window.sessionStorage.setItem(RESUME_KEY, nonce);
  } catch {
    // Only the reopen is lost.
  }
}

export function takeQueryDraftToResume(): string | null {
  try {
    const nonce = window.sessionStorage.getItem(RESUME_KEY);
    window.sessionStorage.removeItem(RESUME_KEY);
    if (!nonce) return null;
    // Its files are not in session storage.
    if (nonce.startsWith(LIBRARY_DRAFT_ID_PREFIX)) return nonce;
    const saved = [composerDraftKey(nonce), composerPasteDraftKey(nonce)];
    return saved.some((key) => window.sessionStorage.getItem(key) !== null) ? nonce : null;
  } catch {
    return null;
  }
}

export function temporaryQueryDraft(draftKey: string): string {
  return temporaryQueries.get(draftKey) ?? "";
}

export function clearTemporaryQueryDraft(draftKey: string | null): void {
  if (draftKey) temporaryQueries.delete(draftKey);
}
