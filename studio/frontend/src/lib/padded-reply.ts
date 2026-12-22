// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Asks the server to start a long run's reply early and pad it with spaces (`_padded_for_page`). A connection that
 *  stays silent can be reset, and Chromium then sends the POST again by itself, which starts the run again. */
export const PADDED_REPLY_HEADER = { "X-Unsloth-Padded-Reply": "1" } as const;

const DEFERRED_ERROR = '{"_deferred_error"';

/** The reply as an unpadded route would have sent it: a failure after the reply started gets its status and headers
 *  back. Rejects with a TypeError, like a failed fetch, when the connection drops before the end. */
export async function readPaddedReply(response: Response): Promise<Response> {
  if (!response.ok) return response;
  const received = await response.text().catch((err: unknown) => {
    if (err instanceof Error && err.name === "AbortError") throw err;
    return "";
  });
  const text = received.trimStart();
  // Cut off, or ended cleanly after the padding by a proxy that gave up.
  if (!text)
    throw new TypeError("The connection closed before the reply arrived.");
  if (!text.startsWith(DEFERRED_ERROR)) return new Response(text, response);
  const { status_code, detail, headers } = JSON.parse(text)._deferred_error;
  return new Response(JSON.stringify({ detail }), {
    status: status_code,
    headers: { ...headers, "Content-Type": "application/json" },
  });
}
