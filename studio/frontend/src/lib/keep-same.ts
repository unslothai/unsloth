// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** For `setState((prev) => keepSame(prev, next))` after a reread of JSON data: an answer that changed
 *  nothing keeps the old value, and with it everything drawn from it. */
export function keepSame<T>(prev: T, next: T): T {
  return JSON.stringify(prev) === JSON.stringify(next) ? prev : next;
}
