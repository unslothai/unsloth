// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const CHECK_MS = 20_000;

type Listener = (active: boolean) => void;
const listeners = new Set<Listener>();
let known = false;

/** The Train panel polls only while shown; the watch below follows the run it reports. */
export function noteDiffusionTraining(active: boolean): void {
  if (active === known) return;
  known = active;
  for (const listener of listeners) listener(active);
}

export function watchDiffusionTraining(
  publish: Listener,
  read: () => Promise<boolean>,
  everyMs = CHECK_MS,
): () => void {
  let timer: ReturnType<typeof setTimeout> | undefined;
  let stopped = false;
  const check = async () => {
    timer = undefined;
    // No answer says nothing about the run: ask again.
    const active = await read().catch(() => null);
    if (stopped) return;
    if (active !== null) noteDiffusionTraining(active);
    follow(known || active === null);
  };
  const follow = (again: boolean) => {
    clearTimeout(timer);
    timer = again ? setTimeout(() => void check(), everyMs) : undefined;
  };
  const listener: Listener = (active) => {
    publish(active);
    follow(active);
  };
  listeners.add(listener);
  publish(known);
  void check();
  return () => {
    stopped = true;
    clearTimeout(timer);
    listeners.delete(listener);
  };
}
