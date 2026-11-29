// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { apiUrl } from "@/lib/api-base";
import { readSseJsonEvents } from "@/lib/sse-json-events";
import type { RemoteHistoryRevision } from "../utils/remote-history-sync";

/** "unsupported" only when the server predates the route, so the caller stops retrying. */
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
  query.set("after", String(opts.after));

  let response: Response;
  try {
    response = await authFetch(apiUrl(`/api/chat/watch?${query.toString()}`), {
      method: "POST",
      headers: {
        accept: "text/event-stream",
        "content-type": "application/json",
      },
      body: "{}",
      signal: opts.signal,
    });
  } catch (error) {
    if (opts.signal.aborted) return "closed";
    throw error;
  }

  if (response.status === 404 || response.status === 405) return "unsupported";
  if (!response.ok || response.body === null) return "closed";

  try {
    for await (const frame of readSseJsonEvents<RemoteHistoryRevision>(
      response.body,
    )) {
      if (opts.signal.aborted) break;
      opts.onFrame(frame);
    }
  } catch (error) {
    // An aborted read rejects, or errors the stream; that is the normal way this loop ends.
    if (!opts.signal.aborted) throw error;
  }
  return "closed";
}
