// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const UNPAINTED_REOPEN_MS = 500;

/** Caps output assistant-ui drops after Stop aborts. */
export const MAX_HELD_CHARS = 256;

export type StreamPublishGate = ((streamed: number) => boolean) & {
  heldUntilReopen(): Promise<void> | null;
  published(): void;
  hold(): void;
  dispose(): void;
};

export function createStreamPublishGate(): StreamPublishGate {
  let open = true;
  let publishedAt = 0;
  let held = false;
  let cancelCycle: (() => void) | null = null;
  let reopenWaiter: Promise<void> | null = null;
  let wakeWaiter: (() => void) | null = null;
  const canPublish = (streamed: number) => {
    if (!open && streamed - publishedAt < MAX_HELD_CHARS) {
      held = true;
      return false;
    }
    held = false;
    publishedAt = streamed;
    if (open) {
      open = false;
      // Per cycle, so a previous race's loser cannot reopen this one.
      let reopened = false;
      const handles: {
        frame?: number;
        timer?: ReturnType<typeof setTimeout>;
      } = {};
      const settle = () => {
        if (reopened) {
          return false;
        }
        reopened = true;
        if (handles.frame !== undefined) {
          cancelAnimationFrame(handles.frame);
        }
        if (handles.timer !== undefined) {
          clearTimeout(handles.timer);
        }
        open = true;
        cancelCycle = null;
        return true;
      };
      const reopen = () => {
        if (!settle()) {
          return;
        }
        const wake = wakeWaiter;
        reopenWaiter = null;
        wakeWaiter = null;
        wake?.();
      };
      cancelCycle = settle;
      handles.frame = requestAnimationFrame(reopen);
      handles.timer = setTimeout(reopen, UNPAINTED_REOPEN_MS);
    }
    return true;
  };
  return Object.assign(canPublish, {
    heldUntilReopen(): Promise<void> | null {
      if (!held) {
        return null;
      }
      if (open) {
        return Promise.resolve();
      }
      reopenWaiter ??= new Promise<void>((resolve) => {
        wakeWaiter = resolve;
      });
      return reopenWaiter;
    },
    published() {
      held = false;
    },
    hold() {
      held = true;
    },
    dispose() {
      cancelCycle?.();
      reopenWaiter = null;
      wakeWaiter = null;
      held = false;
    },
  });
}

export const TRAILING_PUBLISH: unique symbol = Symbol("trailing publish");

export async function* withTrailingPublish<T>(
  source: AsyncIterable<T>,
  gate: StreamPublishGate,
): AsyncGenerator<T | typeof TRAILING_PUBLISH, void, undefined> {
  const iterator = source[Symbol.asyncIterator]();
  let pending: Promise<IteratorResult<T>> | null = null;
  let exhausted = false;
  try {
    while (true) {
      pending ??= iterator.next();
      const reopened = gate.heldUntilReopen();
      const next = reopened
        ? await Promise.race([
            pending,
            reopened.then((): typeof TRAILING_PUBLISH => TRAILING_PUBLISH),
          ])
        : await pending;
      if (next === TRAILING_PUBLISH) {
        yield TRAILING_PUBLISH;
        continue;
      }
      pending = null;
      if (next.done) {
        exhausted = true;
        return;
      }
      yield next.value;
    }
  } catch (error) {
    exhausted = true;
    throw error;
  } finally {
    gate.dispose();
    if (!exhausted) {
      if (pending) {
        // return() would queue behind the pending read and block exit.
        const inFlight = pending;
        void inFlight
          .then(
            () => iterator.return?.(),
            () => undefined,
          )
          .catch(() => undefined);
      } else {
        await iterator.return?.();
      }
    }
  }
}
