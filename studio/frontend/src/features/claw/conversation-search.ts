// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { useCallback, useEffect, useRef, useState } from "react";
import { CLAW_API } from "./api";
import type { ClawConversation } from "./types";

export const SEARCH_MAX = 200;
const DEBOUNCE_MS = 250;

interface Found {
  query: string;
  items: ClawConversation[];
  next: string | null;
  failed: boolean;
}

async function searchClawConversations(
  query: string,
  cursor: string | null,
  signal: AbortSignal,
): Promise<{ items: ClawConversation[]; next_cursor: string | null }> {
  const params = new URLSearchParams({ query });
  if (cursor) params.set("cursor", cursor);
  const response = await authFetch(`${CLAW_API}/conversations?${params}`, { signal });
  if (!response.ok) throw new Error(await readFastApiError(response));
  return response.json();
}

/** Null while there is nothing to search for. The last results stay until the next ones arrive. */
export function useConversationSearch(text: string): {
  items: ClawConversation[] | null;
  failed: boolean;
  more: (() => void) | null;
  reload: () => void;
} | null {
  const query = text.trim().slice(0, SEARCH_MAX);
  const [found, setFound] = useState<Found | null>(null);
  const asked = useRef<AbortController | null>(null);
  const ask = useCallback((wanted: string, cursor: string | null) => {
    asked.current?.abort();
    const request = new AbortController();
    asked.current = request;
    searchClawConversations(wanted, cursor, request.signal).then(
      (page) => {
        if (request.signal.aborted) return;
        setFound((before) => ({
          query: wanted,
          items: cursor && before ? [...before.items, ...page.items] : page.items,
          next: page.next_cursor,
          failed: false,
        }));
      },
      () => {
        if (request.signal.aborted) return;
        setFound((before) => ({
          query: wanted,
          items: cursor && before ? before.items : [],
          next: null,
          failed: true,
        }));
      },
    );
  }, []);
  useEffect(() => {
    const timer = window.setTimeout(() => (query ? ask(query, null) : setFound(null)), query ? DEBOUNCE_MS : 0);
    return () => {
      window.clearTimeout(timer);
      asked.current?.abort();
    };
  }, [query, ask]);
  if (!query) return null;
  const next = found?.query === query ? found.next : null;
  return {
    items: found?.items ?? null,
    failed: found?.failed ?? false,
    more: next ? () => ask(query, next) : null,
    reload: () => ask(query, null),
  };
}
