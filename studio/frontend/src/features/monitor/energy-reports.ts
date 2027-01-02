// SPDX-License-Identifier: AGPL-3.0-only

// Keep a single request in flight. Data changes queue the newest input,
// while redundant timer ticks never extend the queue. A new ledger, date
// or filter owns a new reader and aborts the old one.
export function reportReader<T>(
  read: (input: T, signal: AbortSignal) => Promise<void>,
  periodic = false,
) {
  const controller = new AbortController();
  const { signal } = controller;
  let latest: T | undefined;
  let pending = false;
  let running = false;
  let hidden = document.hidden;
  async function update(input: T) {
    latest = input;
    pending = true;
    if (running) {
      return;
    }
    running = true;
    try {
      while (pending && !signal.aborted && !document.hidden) {
        pending = false;
        await read(latest, signal);
      }
    } finally {
      running = false;
    }
  }
  function refresh() {
    if (!running && latest !== undefined && !document.hidden) {
      update(latest);
    }
  }
  function visibility() {
    if (hidden && !document.hidden && latest !== undefined) {
      update(latest);
    }
    hidden = document.hidden;
  }
  document.addEventListener("visibilitychange", visibility);
  const timer = periodic ? window.setInterval(refresh, 30_000) : undefined;
  function dispose() {
    controller.abort();
    if (timer !== undefined) {
      window.clearInterval(timer);
    }
    document.removeEventListener("visibilitychange", visibility);
  }
  return { update, dispose };
}
