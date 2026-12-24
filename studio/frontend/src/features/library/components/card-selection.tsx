// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type ReactNode,
  createContext,
  useContext,
  useLayoutEffect,
  useState,
  useSyncExternalStore,
} from "react";

export interface CardSelection {
  selection: ReadonlySet<string>;
  /** `range` (a shift click) takes every entry between the last click and this one. */
  toggle: (key: string, range?: boolean) => void;
}

function createCardSelection(current: CardSelection) {
  const listeners = new Set<() => void>();
  return {
    read: () => current,
    write: (next: CardSelection) => {
      current = next;
      for (const listener of [...listeners]) listener();
    },
    subscribe: (listener: () => void) => {
      listeners.add(listener);
      return () => void listeners.delete(listener);
    },
  };
}

const CardSelectionContext = createContext<ReturnType<typeof createCardSelection> | null>(null);

/** Each card listens for its own state, so a click in a long list redraws that card and not every one. */
export function CardSelectionProvider({ value, children }: { value: CardSelection; children?: ReactNode }) {
  const [store] = useState(() => createCardSelection(value));
  useLayoutEffect(() => store.write(value), [store, value]);
  return <CardSelectionContext.Provider value={store}>{children}</CardSelectionContext.Provider>;
}

const subscribeNever = () => () => undefined;

/** null outside a CardSelectionProvider. */
export function useCardSelection(
  key: string,
): { selected: boolean; selecting: boolean; toggle: (range?: boolean) => void } | null {
  const store = useContext(CardSelectionContext);
  const subscribe = store?.subscribe ?? subscribeNever;
  const selected = useSyncExternalStore(subscribe, () => store?.read().selection.has(key) ?? false);
  const selecting = useSyncExternalStore(subscribe, () => (store?.read().selection.size ?? 0) > 0);
  return store && { selected, selecting, toggle: (range) => store.read().toggle(key, range) };
}
