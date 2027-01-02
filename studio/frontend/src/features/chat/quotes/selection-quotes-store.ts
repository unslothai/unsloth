// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

import { composerDraftClosed, isTemporaryDraft, readQuoteDraft, saveQuoteDraft } from "../utils/composer-draft.ts";
import { isThreadIncognito } from "../utils/incognito-threads.ts";
import type { QuoteParts } from "./quote-prompt";

export type SelectionQuote = QuoteParts & { id: string };

type QuoteEditor = { threadKey: string; id: string };

type SelectionQuotesState = {
  // Thread list item id: stable when a new chat is first saved.
  byThread: Record<string, SelectionQuote[]>;
  editing: QuoteEditor | null;
  add: (threadKey: string, text: string, range: Range | null) => string;
  setComment: (threadKey: string, id: string, comment: string) => void;
  remove: (threadKey: string, id: string) => void;
  clear: (threadKey: string) => void;
  openEditor: (editor: QuoteEditor | null) => void;
};

// DOM ranges stay out of the store; length detects a React re-render.
const liveRanges = new Map<string, { range: Range; length: number }>();

export function liveQuoteRange(id: string): Range | null {
  const entry = liveRanges.get(id);
  if (!entry) {
    return null;
  }
  const { range, length } = entry;
  if (range.collapsed || !range.startContainer.isConnected) {
    return null;
  }
  return range.toString().length === length ? range : null;
}

export const EMPTY_QUOTES: readonly SelectionQuote[] = Object.freeze([]);

let nextId = 0;

export const useSelectionQuotes = create<SelectionQuotesState>((set) => ({
  byThread: {},
  editing: null,
  add: (threadKey, text, range) => {
    nextId += 1;
    const id = `quote-${Date.now().toString(36)}-${nextId}`;
    if (range) {
      liveRanges.set(id, { range, length: range.toString().length });
    }
    set((state) => ({
      byThread: {
        ...state.byThread,
        [threadKey]: [
          ...(state.byThread[threadKey] ?? []),
          { id, text, comment: "" },
        ],
      },
    }));
    return id;
  },
  setComment: (threadKey, id, comment) =>
    set((state) => ({
      byThread: {
        ...state.byThread,
        [threadKey]: (state.byThread[threadKey] ?? []).map((quote) =>
          quote.id === id ? { ...quote, comment: comment.trim() } : quote,
        ),
      },
    })),
  remove: (threadKey, id) => {
    liveRanges.delete(id);
    set((state) => ({
      byThread: {
        ...state.byThread,
        [threadKey]: (state.byThread[threadKey] ?? []).filter(
          (quote) => quote.id !== id,
        ),
      },
      editing: state.editing?.id === id ? null : state.editing,
    }));
  },
  clear: (threadKey) =>
    set((state) => {
      for (const quote of state.byThread[threadKey] ?? []) {
        liveRanges.delete(quote.id);
      }
      const { [threadKey]: _cleared, ...rest } = state.byThread;
      return {
        byThread: rest,
        editing: state.editing?.threadKey === threadKey ? null : state.editing,
      };
    }),
  openEditor: (editing) => set({ editing }),
}));

// Persist only the editable quote records. DOM ranges belong to the old page.
export function bindQuoteDraft(threadId: string, key: string): () => void {
  if (isTemporaryDraft(threadId) || isThreadIncognito(threadId) || composerDraftClosed(threadId)) return () => {};
  const { byThread } = useSelectionQuotes.getState();
  if (byThread[key]?.length) {
    // A temporary chat's quotes were never stored, so store them once it is saved.
    saveQuoteDraft(threadId, JSON.stringify(byThread[key]));
  } else if (!byThread[key]) {
    const saved = readQuoteDraft(threadId);
    if (saved) {
      try {
        const quotes: unknown = JSON.parse(saved);
        if (Array.isArray(quotes) && quotes.every((q) =>
          typeof q?.id === "string" && typeof q.text === "string" && typeof q.comment === "string"
        )) {
          useSelectionQuotes.setState({ byThread: { ...byThread, [key]: quotes } });
        }
      } catch {
        // An unreadable draft must not prevent opening this chat.
      }
    }
  }
  return useSelectionQuotes.subscribe(({ byThread }, previous) => {
    const quotes = byThread[key];
    if (quotes === previous.byThread[key]) return;
    saveQuoteDraft(threadId, quotes?.length ? JSON.stringify(quotes) : null);
  });
}
