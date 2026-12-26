// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// The Linux app leaves a note when its page froze or its process ended: which chat was open. Any
// page in it may be the cause, also one whose start mark was cleared long before. So all of them
// get their mark back before a page can start, and wait for a click.

import { isTauri } from "@/lib/api-base";
import { defaultParseSearch } from "@tanstack/react-router";
import { listChatThreads } from "../api/chat-api";
import { readLivePages, saveLivePage } from "../api/live-pages-api";
import { validateChatSearch } from "../chat-search";

/** No page starts before this is done, so a server that never answers may not hold it up. */
const ANSWER_LIMIT_MS = 5000;

function inTime<T>(answer: Promise<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("no answer in time")), ANSWER_LIMIT_MS);
    void answer.then(resolve, reject).finally(() => clearTimeout(timer));
  });
}

async function command(name: "frozen_chat_read" | "frozen_chat_clear"): Promise<string | null> {
  try {
    const { invoke } = await import("@tauri-apps/api/core");
    return await invoke<string | null>(name);
  } catch {
    // An older app doesn't have it.
    return null;
  }
}

/** The address as the router reads it: an id that looks like a number is in quotes. */
async function chatsOf(address: string): Promise<string[]> {
  const search = defaultParseSearch(address.slice(address.indexOf("?")));
  const { thread, compare } = validateChatSearch(search);
  if (!compare) return thread ? [thread] : [];
  return (await listChatThreads({ pairId: compare, includeArchived: true })).map(({ id }) => id);
}

async function markPages(chatId: string): Promise<void> {
  const pages = await readLivePages(chatId);
  // The chat is gone, and its pages with it.
  if (!pages) return;
  const answers = await Promise.all(
    pages.map(({ messageId, pageKey }) => saveLivePage(chatId, messageId, pageKey, { startMark: true })),
  );
  if (answers.includes("noAnswer")) throw new Error("a start mark wasn't saved");
}

/**
 * Runs before the rows of any chat are read. Where a mark couldn't be saved, `hold` lets the pages
 * of that chat wait in this window. Without an id it means every chat.
 */
export async function markFrozenChat(hold: (chatId?: string) => void): Promise<void> {
  if (!isTauri || !/linux/i.test(navigator.userAgent)) return;
  const address = await command("frozen_chat_read");
  if (!address) return;
  let marked = true;
  const failed = (chatId?: string) => {
    marked = false;
    hold(chatId);
  };
  try {
    const chats = await inTime(chatsOf(address));
    await Promise.all(chats.map((chatId) => inTime(markPages(chatId)).catch(() => failed(chatId))));
  } catch {
    // Nobody knows which chats the comparison has.
    failed();
  }
  // Otherwise the note stays, and the next window tries again.
  if (marked) await command("frozen_chat_clear");
}
