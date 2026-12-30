// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type ReactNode,
  type RefObject,
  startTransition,
  useEffect,
  useLayoutEffect,
  useState,
} from "react";
import { flushSync } from "react-dom";
import { BuiltPortions, portionOf, withRows } from "./built-portions";

/** The first and last row in sight, or null. */
function rowsInSight(list: HTMLElement): [number, number] | null {
  const box = list.getBoundingClientRect();
  let seen: [number, number] | null = null;
  for (const row of list.querySelectorAll<HTMLElement>("[data-row-index]")) {
    const { top, bottom } = row.getBoundingClientRect();
    if (top > box.bottom) {
      break;
    }
    const index = Number(row.dataset.rowIndex);
    // Kept while above the view: a long open quant list can fill it alone.
    if (bottom < box.top || seen === null) {
      seen = [index, index];
    } else {
      seen[1] = index;
    }
  }
  return seen;
}

/**
 * Lists every row at once, but builds the menus and tooltips, most of a long list's cost, in
 * portions: those in sight, around them and around the chosen row before the first paint, the
 * others right after. Scrolling builds what it reaches before that frame is painted.
 */
export function ButtonsInPortions({
  list,
  listKey,
  rows,
  chosenIndex,
  children,
}: {
  list: RefObject<HTMLElement | null>;
  listKey: string;
  rows: number;
  chosenIndex: number;
  children: ReactNode;
}) {
  const start = () => {
    const top = withRows(new Set(), 0, 0, rows);
    return {
      listKey,
      built: chosenIndex < 0 ? top : withRows(top, chosenIndex, chosenIndex, rows),
    };
  };
  const [state, setState] = useState(start);
  if (state.listKey !== listKey) {
    setState(start());
  }
  const { built } = state;
  const all = portionOf(rows - 1) + 1;
  let missing = 0;
  while (missing < all && built.has(missing)) {
    missing++;
  }
  const complete = missing >= all;

  useLayoutEffect(() => {
    const element = list.current;
    if (complete || !element) {
      return;
    }
    const reach = () => {
      const seen = rowsInSight(element);
      // Asked only for something new: this runs after every commit, and a portion may be pending.
      if (!seen || withRows(built, seen[0], seen[1], rows) === built) {
        return;
      }
      setState((now) => {
        const next = withRows(now.built, seen[0], seen[1], rows);
        return next === now.built ? now : { ...now, built: next };
      });
    };
    reach();
    const onScroll = () => flushSync(reach);
    element.addEventListener("scroll", onScroll, { passive: true });
    return () => element.removeEventListener("scroll", onScroll);
  });

  useEffect(() => {
    if (complete) {
      return;
    }
    startTransition(() =>
      setState((now) =>
        now.listKey === listKey && !now.built.has(missing)
          ? { ...now, built: new Set(now.built).add(missing) }
          : now,
      ),
    );
  }, [complete, listKey, missing]);

  return (
    <BuiltPortions.Provider value={built}>{children}</BuiltPortions.Provider>
  );
}
