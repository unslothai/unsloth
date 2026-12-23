// SPDX-License-Identifier: AGPL-3.0-only
// Experimental extension of Unsloth Studio's existing read-aloud pipeline.
import { splitIntoSentences } from "./speech-text.ts";
import { planTtsChunk } from "./tts-chunk-plan.ts";

export function settledSpeechSentences(text: string, final = false): string[] {
  const parts = splitIntoSentences(text);
  // A trailing fragment can still become an abbreviation or a decimal;
  // retain it until another sentence is underway or the run completes.
  const tail = parts.at(-1) ?? "";
  const settled = final
    ? parts
    : parts.slice(0, Math.max(0, parts.length - (tail.length >= 2 ? 1 : 2)));
  return settled.filter((part) => /[\p{L}\p{N}]/u.test(part));
}

export interface EarlyReadFeed {
  readonly signal: AbortSignal;
  readonly accepted: boolean;
  readonly finished: boolean;
  accept(): void;
  push(text: string, final?: boolean): void;
  take(): Promise<string | null>;
  cancel(): void;
}

// The input is the cumulative, already-cleaned answer, not arbitrary token deltas.
// Never replay a changed prefix: cancel instead of reading duplicated/stale text.
export function createEarlyReadFeed(): EarlyReadFeed {
  const controller = new AbortController();
  const published: string[] = [];
  let taken = 0;
  let accepted = false;
  let final = false;
  let wake: (() => void) | undefined;
  const notify = () => {
    const resolve = wake;
    wake = undefined;
    resolve?.();
  };
  const cancel = () => {
    controller.abort();
    notify();
  };
  return {
    signal: controller.signal,
    get accepted() {
      return accepted;
    },
    get finished() {
      return controller.signal.aborted || (final && taken === published.length);
    },
    accept() {
      accepted = true;
    },
    push(text, complete = false) {
      if (controller.signal.aborted || final) return;
      const settled = settledSpeechSentences(text, complete);
      if (
        settled.length < published.length ||
        published.some((sentence, i) => sentence !== settled[i])
      ) {
        cancel();
        return;
      }
      published.push(...settled.slice(published.length));
      final = complete;
      notify();
    },
    async take() {
      while (!controller.signal.aborted) {
        const pending = published.slice(taken);
        if (pending.length) {
          // No wait for batching: if more sentences are already available, reuse
          // the normal read-aloud budget and its first-sentence-fast policy.
          const count = planTtsChunk({
            pending,
            first: taken === 0,
            final: true,
            playing: false,
            waitedMs: 0,
          });
          taken += count;
          return pending.slice(0, count).join(" ");
        }
        if (final) return null;
        await new Promise<void>((resolve) => {
          wake = resolve;
        });
      }
      return null;
    },
    cancel,
  };
}

// A synchronous, one-call handoff to the existing assistant-ui speech adapter.
// Ordinary manual and completed-message reading see no feed.
let pendingFeed: EarlyReadFeed | undefined;
export function withEarlyReadFeed(
  feed: EarlyReadFeed,
  speak: () => void,
): void {
  const previous = pendingFeed;
  pendingFeed = feed;
  try {
    speak();
  } finally {
    pendingFeed = previous;
  }
}
export function currentEarlyReadFeed(): EarlyReadFeed | undefined {
  return pendingFeed;
}

interface EarlyAudioOperations {
  generate(text: string, signal: AbortSignal): Promise<string>;
  play(url: string, signal: AbortSignal): Promise<void>;
  release(url: string): void;
  markRunning(): void;
  end(reason: "finished" | "error" | "cancelled", error?: unknown): void;
}

// One synthesis in flight ahead of playback, as in the completed-reply reader.
// Always release both a playing clip and late results after cancellation.
export function runEarlyReadAudio(
  feed: EarlyReadFeed,
  ops: EarlyAudioOperations,
): { cancel(): void } {
  const { signal } = feed;
  let ended = false;
  const end = (reason: "finished" | "error" | "cancelled", error?: unknown) => {
    if (ended) return;
    ended = true;
    signal.removeEventListener("abort", onAbort);
    ops.end(reason, error);
  };
  const onAbort = () => end("cancelled");
  signal.addEventListener("abort", onAbort, { once: true });
  const next = async (): Promise<string | null> => {
    const text = await feed.take();
    if (text === null || signal.aborted) return null;
    const url = await ops.generate(text, signal);
    if (signal.aborted) {
      ops.release(url);
      return null;
    }
    return url;
  };
  void (async () => {
    let pending: Promise<string | null> | undefined;
    try {
      pending = next();
      let first = true;
      while (!signal.aborted) {
        const url = await pending;
        pending = undefined;
        if (url === null) break;
        try {
          if (signal.aborted) break;
          pending = next();
          // A prefetch can fail before the prior clip ends.
          void pending.catch(() => {});
          if (first) {
            first = false;
            ops.markRunning();
          }
          if (!signal.aborted) await ops.play(url, signal);
        } finally {
          ops.release(url);
        }
      }
      if (!signal.aborted) end("finished");
    } catch (error) {
      if (!signal.aborted) {
        end("error", error);
        feed.cancel();
      }
    } finally {
      if (pending)
        void pending.then(
          (url) => {
            if (url !== null) ops.release(url);
          },
          () => {},
        );
    }
  })();
  if (signal.aborted) end("cancelled");
  return { cancel: feed.cancel };
}
