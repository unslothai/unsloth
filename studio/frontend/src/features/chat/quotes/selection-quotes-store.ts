// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

import type { QuoteParts } from "./quote-prompt";

export type SelectionQuote = QuoteParts & { id: string };

// fresh: opened by Add to chat, so the comment bar shows instead of the edit card.
type QuoteEditor = { threadKey: string; id: string; fresh?: boolean };

type SelectionQuotesState = {
  // Keyed by the thread list item id, which stays put when a new chat is first saved.
  byThread: Record<string, SelectionQuote[]>;
  // The quote whose comment card is open, from Add to chat, a highlight badge or the list.
  editing: QuoteEditor | null;
  add: (threadKey: string, text: string, range: Range | null) => string;
  setComment: (threadKey: string, id: string, comment: string) => void;
  remove: (threadKey: string, id: string) => void;
  clear: (threadKey: string) => void;
  openEditor: (editor: QuoteEditor | null) => void;
};

// Ranges are DOM objects, so they stay out of the store. The length spots a range React re-rendered under.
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
