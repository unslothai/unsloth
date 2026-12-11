// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readSseJsonEvents } from "@/lib/sse-json-events";
import type { RemoteHistoryRevision } from "../utils/remote-history-sync";

/**
 * Liveness is a read deadline, not a data-frame deadline: every chunk the server sends
 * (its 15 s keepalive comment included) resets it, so an idle chat stays connected while
 * a truly dead socket ends in "closed" and the caller reconnects with backoff.
 */
const WATCH_STALL_TIMEOUT_MS = 45_000;

/**
 * The read deadline above only starts once headers arrive. A proxy that accepts the
 * connection and then buffers or parks it would leave the request pending forever, so the
 * connect phase gets the same deadline; an abandoned fetch is aborted and reconnects.
 */
const WATCH_CONNECT_TIMEOUT_MS = WATCH_STALL_TIMEOUT_MS;

/**
 * "unsupported" when retrying the identical request can never succeed: the server
 * predates the route (404/405) or deterministically rejects this request's shape
 * (400/422). Transient failures — 429 (the stream cap), 5xx, transport — stay
 * "closed", so the caller reconnects with backoff.
 */
export type ChatWatchResult = "closed" | "unsupported";

export type ChatWatchOptions = {
  threadIds: string[];
  after: number;
  signal: AbortSignal;
  onFrame: (frame: RemoteHistoryRevision) => void;
};

/** POST, not GET: Quick Tunnels buffer a GET event stream until it closes, so no frame would arrive. */
export async function watchChatRevisions(
  opts: ChatWatchOptions,
): Promise<ChatWatchResult> {
  const query = new URLSearchParams();
  for (const threadId of opts.threadIds) query.append("threadId", threadId);
  query.set("after", String(Math.max(0, Math.floor(opts.after))));

  // Both reasons end the watch: the caller detaching, or headers that never arrive.
  // Linked by hand rather than with AbortSignal.any, which Safari only got in 17.4.
  const controller = new AbortController();
  const abort = () => controller.abort();
  if (opts.signal.aborted) abort();
  else opts.signal.addEventListener("abort", abort, { once: true });
  // A caller that already detached has nothing to time out.
  const connectTimeout = opts.signal.aborted
    ? undefined
    : setTimeout(abort, WATCH_CONNECT_TIMEOUT_MS);

  try {
    let response: Response;
    try {
      response = await authFetch(`/api/chat/watch?${query.toString()}`, {
        method: "POST",
        headers: { accept: "text/event-stream" },
        signal: controller.signal,
      });
    } catch {
      // A transport failure, an abort, or the connect deadline ends the watch;
      // the caller reconnects.
      return "closed";
    } finally {
      // Headers arrived or the fetch failed: the connect deadline is over either way.
      if (connectTimeout !== undefined) clearTimeout(connectTimeout);
    }

    if (!response.ok) {
      // A non-ok body is never read; cancel it for every status, not only 404/405.
      await response.body?.cancel().catch(() => undefined);
      return response.status === 404 ||
        response.status === 405 ||
        response.status === 400 ||
        response.status === 422
        ? "unsupported"
        : "closed";
    }
    if (response.body === null) return "closed";

    const iterator = readSseJsonEvents<RemoteHistoryRevision>(
      response.body,
      WATCH_STALL_TIMEOUT_MS,
    )[Symbol.asyncIterator]();
    try {
      while (true) {
        let step: IteratorResult<RemoteHistoryRevision>;
        try {
          step = await iterator.next();
        } catch {
          // Aborts and mid-stream failures both end the watch without an error.
          return "closed";
        }
        if (step.done) break;
        if (opts.signal.aborted) break;
        // Outside the guarded read: a throw here is a caller bug and must surface.
        opts.onFrame(step.value);
      }
    } finally {
      // A rejecting return must not mask the result the read already produced.
      await iterator.return?.(undefined).catch(() => undefined);
    }
    return "closed";
  } finally {
    // The link lives through the whole watch, so a mid-stream detach aborts the body it
    // is reading; release it here once the watch has settled.
    opts.signal.removeEventListener("abort", abort);
  }
}
