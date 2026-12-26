// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { localOriginOf } from "../browser/address.ts";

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

/** A custom server on this network is often a llama.cpp one. */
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

export type SendRequest = (
  send: (request: PartRequest) => Promise<string>,
) => Promise<string>;

export type OverlapOptions = {
  key: string;
  limit: number;
};

function turnedAway(
  error: unknown,
): { rateLimited: boolean; retryAfterMs: number } | null {
  const { providerStatus: status, retryAfter } = (error ?? {}) as {
    providerStatus?: unknown;
    retryAfter?: unknown;
  };
  if (status !== 429 && status !== 503 && status !== 529) return null;
  // Seconds, or a date as some CDNs send it.
  const seconds = Number(retryAfter);
  const ms = Number.isNaN(seconds)
    ? Date.parse(String(retryAfter)) - Date.now()
    : seconds * 1000;
  return {
    rateLimited: status === 429,
    retryAfterMs: ms > 0 && ms <= PACE_CAP_MS ? ms : 0,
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

// Overlapped requests count for the next run until one at a time would have ended.
let lastRun = { key: "", until: 0 };

type Part<T> = {
  controller: AbortController;
  text: string | null;
  onText: ((text: string) => void) | null;
  result: Promise<T>;
};

/** Runs parts a few at a time, in order; the first goes alone until its text starts, so a broken connection costs one request. */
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
          fail(part);
          throw error;
        }
        // Again once, alone; a 429 waits until one at a time would have sent it.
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
        // After the refused part queues again, so it keeps its place.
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
      // Only stops later parts; the error is thrown on this part's own turn.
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
