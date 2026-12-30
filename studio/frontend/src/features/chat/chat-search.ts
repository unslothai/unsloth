// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type ChatSearch = {
  thread?: string;
  compare?: string;
  new?: string;
  project?: string;
  live?: boolean;
  q?: string;
};

// A blank `q` is no query.
export function queryParam(search: Record<string, unknown>): string | undefined {
  const { q } = search;
  return typeof q === "string" && q.trim() ? q : undefined;
}

export function validateChatSearch(
  search: Record<string, unknown>,
): ChatSearch {
  return {
    thread: typeof search.thread === "string" ? search.thread : undefined,
    compare: typeof search.compare === "string" ? search.compare : undefined,
    new: typeof search.new === "string" ? search.new : undefined,
    project: typeof search.project === "string" ? search.project : undefined,
    live: search.live === true ? true : undefined,
    q: queryParam(search),
  };
}
