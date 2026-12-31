// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useMemo, useState } from "react";
import { searchChatMessages } from "../api/chat-api";
import {
  type SearchableChat,
  type UnloadedChatMatches,
  answersSearch,
  chatsLeftToSearch,
  serverTerms,
} from "../utils/chat-search-tabs";

const TYPING_PAUSE_MS = 150;
const RETRY_MS = 3000;
// Then every chat is read again: one may have changed on another device.
const NARROW_MS = 30_000;

export async function searchUntilAnswered(terms: string[], signal: AbortSignal, threadIds?: string[]) {
  for (let pause = TYPING_PAUSE_MS; ; pause = RETRY_MS) {
    await new Promise((resolve) => setTimeout(resolve, pause));
    if (signal.aborted) return null;
    try {
      return await searchChatMessages(terms, signal, threadIds);
    } catch {
      if (signal.aborted) return null;
    }
  }
}

const EMPTY: UnloadedChatMatches = { terms: [], byTerm: [] };

export function useUnloadedChatMatches(
  search: string,
  chats: SearchableChat[],
): { answer: UnloadedChatMatches; loading: boolean } {
  const unloaded = useMemo(() => chats.filter((chat) => chat.unloadedThreadIds?.length), [chats]);
  const [result, setResult] = useState<{
    unloaded: SearchableChat[];
    answer: UnloadedChatMatches;
    readAt: number;
  }>();
  const asked = unloaded.length ? serverTerms(search).join(" ") : "";
  const last = result?.unloaded === unloaded ? result : undefined;
  const answer = last?.answer ?? EMPTY;

  // biome-ignore lint/correctness/useExhaustiveDependencies: an answer does not ask again
  useEffect(() => {
    if (!asked) {
      setResult(undefined);
      return;
    }
    const terms = asked.split(" ");
    let left = unloaded;
    let readAt = Date.now();
    if (last && readAt - last.readAt < NARROW_MS) {
      left = chatsLeftToSearch(unloaded, asked, last.answer);
      if (left !== unloaded) readAt = last.readAt;
    }
    const threadIds = left.flatMap((chat) => chat.unloadedThreadIds ?? []);
    const controller = new AbortController();
    const found = threadIds.length
      ? searchUntilAnswered(terms, controller.signal, threadIds)
      : Promise.resolve(terms.map(() => ({ userThreadIds: [], otherThreadIds: [] })));
    void found.then((matches) => {
      if (matches === null || controller.signal.aborted) return;
      const byTerm = matches.map(({ userThreadIds, otherThreadIds }) => ({
        user: new Set(userThreadIds),
        other: new Set(otherThreadIds),
      }));
      setResult({ unloaded, answer: { terms, byTerm }, readAt });
    });
    return () => controller.abort();
  }, [asked, unloaded]);

  return { answer, loading: asked !== "" && !answersSearch(answer, asked) };
}
