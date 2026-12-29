// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";
import { searchChatMessages } from "../api/chat-api";
import {
  type UnloadedChatMatches,
  answersSearch,
  serverTerms,
} from "../utils/chat-search-tabs";

const TYPING_PAUSE_MS = 150;
const RETRY_MS = 3000;

export async function searchUntilAnswered(terms: string[], signal: AbortSignal) {
  for (let pause = TYPING_PAUSE_MS; ; pause = RETRY_MS) {
    await new Promise((resolve) => setTimeout(resolve, pause));
    if (signal.aborted) return null;
    try {
      return await searchChatMessages(terms, signal);
    } catch {
      // No answer is not "no results": ask again.
    }
  }
}

export function useUnloadedChatMatches(
  search: string,
  enabled: boolean,
): { answer: UnloadedChatMatches; loading: boolean } {
  const [answer, setAnswer] = useState<UnloadedChatMatches>({
    terms: [],
    byTerm: [],
  });
  const asked = enabled ? serverTerms(search).join(" ") : "";

  useEffect(() => {
    if (!asked) return;
    const terms = asked.split(" ");
    const controller = new AbortController();
    void searchUntilAnswered(terms, controller.signal).then((matches) => {
      if (matches === null || controller.signal.aborted) return;
      const byTerm = matches.map(({ userThreadIds, otherThreadIds }) => ({
        user: new Set(userThreadIds),
        other: new Set(otherThreadIds),
      }));
      setAnswer({ terms, byTerm });
    });
    return () => controller.abort();
  }, [asked]);

  return { answer, loading: asked !== "" && !answersSearch(answer, asked) };
}
