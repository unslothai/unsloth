// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const AT_ONCE = 12;

/** Promise.allSettled for one request per item, a few at a time: a browser drops requests past about a thousand. */
export async function settleEach<T>(
  items: readonly T[],
  request: (item: T) => Promise<unknown>,
): Promise<PromiseSettledResult<unknown>[]> {
  const results: PromiseSettledResult<unknown>[] = new Array(items.length);
  let next = 0;
  await Promise.all(
    Array.from({ length: Math.min(AT_ONCE, items.length) }, async () => {
      while (next < items.length) {
        const at = next++;
        [results[at]] = await Promise.allSettled([request(items[at])]);
      }
    }),
  );
  return results;
}
