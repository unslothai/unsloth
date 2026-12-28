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
    const timer = setTimeout(() => {
      searchChatMessages(terms, controller.signal)
        .catch(() => [])
        .then((matches) => {
          if (controller.signal.aborted) return;
          const byTerm = matches.map(({ userThreadIds, otherThreadIds }) => ({
            user: new Set(userThreadIds),
            other: new Set(otherThreadIds),
          }));
          setAnswer({ terms, byTerm });
        });
    }, TYPING_PAUSE_MS);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [asked]);

  return { answer, loading: asked !== "" && !answersSearch(answer, asked) };
}
