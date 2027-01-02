// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A chat keeps the ask_user listing it started with: a tool list that changes makes the server read the whole chat again.

// Saved, so a reload does not forget it. Purged on account switch.
export const ASK_USER_LISTING_KEY = "unsloth_chat_ask_user_listing";

const MAX_LATCHED_THREADS = 256;

export interface AskUserListing {
  listed: boolean;
  // Listed for this chat, but the setting is off now: the server shows no question.
  off: boolean;
}

function readListings(): Map<string, boolean> {
  try {
    const saved: unknown = JSON.parse(globalThis.localStorage?.getItem(ASK_USER_LISTING_KEY) ?? "[]");
    if (!Array.isArray(saved)) return new Map();
    return new Map(
      saved.filter(
        (entry): entry is [string, boolean] =>
          Array.isArray(entry) && typeof entry[0] === "string" && typeof entry[1] === "boolean",
      ),
    );
  } catch {
    return new Map();
  }
}

// The chat used last goes last, so the cap drops the one unused for longest.
function saveListing(listings: Map<string, boolean>, threadId: string, listed: boolean): void {
  listings.delete(threadId);
  listings.set(threadId, listed);
  try {
    globalThis.localStorage?.setItem(
      ASK_USER_LISTING_KEY,
      JSON.stringify([...listings].slice(-MAX_LATCHED_THREADS)),
    );
  } catch {
    // ignore
  }
}

export function askUserListing(
  threadId: string | null | undefined,
  wanted: boolean,
  startsChat: boolean,
  remember = true,
): AskUserListing {
  if (!threadId) return { listed: wanted, off: false };
  const listings = readListings();
  const listed = (startsChat ? undefined : listings.get(threadId)) ?? wanted;
  if (remember) saveListing(listings, threadId, listed);
  return { listed, off: listed && !wanted };
}

export function startsChat(messages: readonly { role?: string }[]): boolean {
  return !messages.some((message) => message.role === "assistant");
}
