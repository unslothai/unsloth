// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { localOriginOf } from "../browser/address.ts";

/** Parts of one translation sent to a connection at the same time. */
const OVERLAP = 3;
/** Rate limits count by the minute, so a longer wait does not help. */
const PACE_CAP_MS = 60_000;

// One reply at a time, or one context window shared by all of them.
const ONE_AT_A_TIME = new Set([
  "claude_agent",
  "lemonade",
  "llama_cpp",
  "ollama",
  "unsloth_studio",
]);
const BATCHING_SERVERS = new Set(["vllm", "sglang"]);

/** How many parts a connection gets at once. A custom server on this network is often a llama.cpp one. */
export function translateOverlap(provider: {
  providerType: string;
  baseUrl: string;
}): number {
  const { providerType, baseUrl } = provider;
  if (BATCHING_SERVERS.has(providerType)) return OVERLAP;
  if (ONE_AT_A_TIME.has(providerType)) return 1;
  const url = baseUrl.trim();
  const ownServer =
    url !== "" && (!/^https:/i.test(url) || localOriginOf(url) !== null);
  return ownServer ? 1 : OVERLAP;
}

export type PartRequest = {
  signal: AbortSignal;
  onText: (text: string) => void;
};

/** Sends one request of a part; the part may send several, one after another. */
export type SendRequest = (
  send: (request: PartRequest) => Promise<string>,
) => Promise<string>;

export type OverlapOptions = {
  /** The connection's model, so a run knows of the run just before it. */
  key: string;
  limit: number;
};

/** The provider's status and Retry-After when it turned a request away for load, else null. */
function turnedAway(
  error: unknown,
): { rateLimited: boolean; retryAfterMs: number } | null {
  const { providerStatus: status, retryAfter } = (error ?? {}) as {
    providerStatus?: unknown;
    retryAfter?: unknown;
  };
  if (status !== 429 && status !== 503 && status !== 529) return null;
  const seconds = Number(retryAfter);
  return {
    rateLimited: status === 429,
    retryAfterMs:
      seconds > 0 && seconds * 1000 <= PACE_CAP_MS ? seconds * 1000 : 0,
  };
}

function pause(ms: number, signal: AbortSignal): Promise<void> {
  if (ms <= 0) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal.reason);
    };
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

// When the last overlapped run would have ended one request at a time: until then its
// requests can still count against the next run's rate limit.
let lastRun = { key: "", until: 0 };

type Part<T> = {
  controller: AbortController;
  text: string | null;
  onText: ((text: string) => void) | null;
  result: Promise<T>;
};

/**
 * Runs `parts` of a translation a few at a time and hands them out in order: call the returned
 * function for part 0, 1, 2... in turn, and `onText` sees that part's text so far.
 *
 * The first part goes out alone until its text starts, so it is never slower and a connection that
 * does not work still costs one request. A part starts only within `limit` of the one being shown,
 * and none after a failure. A request the provider turns away for load goes again once, alone,
 * no earlier than one at a time would have sent it, and the rest of the run stays at one at a time.
 */
export function runParts<T>(options: {
  parts: number;
  signal: AbortSignal;
  overlap?: OverlapOptions;
  start: (part: number, request: SendRequest) => Promise<T>;
}): (part: number, onText?: (text: string) => void) => Promise<T> {
  const { parts, signal, start } = options;
  const { key, limit } = options.overlap ?? { key: "", limit: 1 };
  const running = new Map<number, Part<T>>();
  let shown = 0;
  let launched = 0;
  let failed = false;
  let opened = false;
  let alone = limit <= 1;

  let active = 0;
  const waiting: Array<{ part: number; enter: () => void }> = [];
  const began =
    lastRun.key === key ? Math.max(Date.now(), lastRun.until) : Date.now();
  let spent = 0;

  const admit = () => {
    waiting.sort((a, b) => a.part - b.part);
    while (waiting.length > 0 && active < (alone ? 1 : limit)) {
      active += 1;
      waiting.shift()?.enter();
    }
  };

  // The parts after a failed one would never be shown.
  const fail = (part: number) => {
    failed = true;
    for (const [other, { controller }] of running)
      if (other > part) controller.abort();
  };

  const request = async (
    part: number,
    own: Part<T>,
    send: (request: PartRequest) => Promise<string>,
  ): Promise<string> => {
    let heard = false;
    const { signal: partSignal } = own.controller;
    const passed: PartRequest = {
      signal: partSignal,
      onText: (text) => {
        heard = true;
        own.text = text;
        own.onText?.(text);
        if (!opened) {
          opened = true;
          launch();
        }
      },
    };
    if (limit <= 1) return send(passed);
    for (let wait: ReturnType<typeof turnedAway> = null; ; ) {
      await new Promise<void>((enter) => {
        waiting.push({ part, enter });
        admit();
      });
      const crowded =
        (opened && !alone) ||
        (lastRun.key === key && Date.now() < lastRun.until);
      let sentAt = Date.now();
      try {
        partSignal.throwIfAborted();
        if (wait) {
          const pace = wait.rateLimited
            ? Math.min(began + spent - sentAt, PACE_CAP_MS)
            : 0;
          await pause(Math.max(pace, wait.retryAfterMs), partSignal);
          sentAt = Date.now();
        }
        return await send(passed);
      } catch (error) {
        const refusal = turnedAway(error);
        if (wait || heard || !crowded || !refusal || partSignal.aborted) {
          // Before the next one waiting is let in.
          fail(part);
          throw error;
        }
        alone = true;
        wait = refusal;
      } finally {
        const now = Date.now();
        spent += now - sentAt;
        if (opened) {
          const until = Math.min(began + spent, now + PACE_CAP_MS);
          lastRun = { key, until };
        }
        active -= 1;
        // After a refused part has queued again, so it keeps its place.
        queueMicrotask(admit);
      }
    }
  };

  const launch = () => {
    const ahead = opened && !alone ? limit : 1;
    while (!failed && launched < Math.min(parts, shown + ahead)) {
      const part = launched++;
      const own: Part<T> = {
        controller: new AbortController(),
        text: null,
        onText: null,
        result: undefined as never,
      };
      running.set(part, own);
      own.result = start(part, (send) => request(part, own, send));
      // Its turn may come later, and the error belongs there.
      own.result.catch(() => fail(part));
    }
  };

  signal.addEventListener(
    "abort",
    () => {
      failed = true;
      for (const { controller } of running.values())
        controller.abort(signal.reason);
    },
    { once: true },
  );

  return async (part, onText) => {
    signal.throwIfAborted();
    shown = part;
    opened ||= part > 0;
    launch();
    const own = running.get(part);
    if (!own) throw new Error(`Part ${part + 1} was not started`);
    if (onText) {
      if (own.text !== null) onText(own.text);
      own.onText = onText;
    }
    try {
      return await own.result;
    } finally {
      running.delete(part);
    }
  };
}
