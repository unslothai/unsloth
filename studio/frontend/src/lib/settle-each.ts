// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const AT_ONCE = 12;

/** Runs at most AT_ONCE requests at a time, in order: a browser drops requests past about a thousand. */
export function takeTurns(atOnce = AT_ONCE): <T>(request: () => Promise<T>) => Promise<T> {
  let running = 0;
  const waiting: (() => void)[] = [];
  return async (request) => {
    if (running < atOnce) running += 1;
    else await new Promise<void>((start) => waiting.push(start));
    try {
      return await request();
    } finally {
      // The next one takes over this place.
      const next = waiting.shift();
      if (next) next();
      else running -= 1;
    }
  };
}

export function settleEach<T>(
  items: readonly T[],
  request: (item: T) => Promise<unknown>,
  atOnce?: number,
): Promise<PromiseSettledResult<unknown>[]> {
  const turn = takeTurns(atOnce);
  return Promise.allSettled(items.map((item) => turn(() => request(item))));
}
