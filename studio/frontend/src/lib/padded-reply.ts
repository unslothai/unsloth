// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Asks for an early, space-padded reply (see `_padded_for_page`), so Chromium does not resend a silent POST. */
export const PADDED_REPLY_HEADER = { "X-Unsloth-Padded-Reply": "1" } as const;

const DEFERRED_ERROR = '{"_deferred_error"';

/** Unwraps a failure sent after the padding (`_deferred_error`); a dropped connection throws a TypeError, as a failed fetch does. */
export async function readPaddedReply(response: Response): Promise<Response> {
  if (!response.ok) return response;
  const received = await response.text().catch((err: unknown) => {
    if (err instanceof Error && err.name === "AbortError") throw err;
    return "";
  });
  const text = received.trimStart();
  if (!text)
    throw new TypeError("The connection closed before the reply arrived.");
  if (!text.startsWith(DEFERRED_ERROR)) return new Response(text, response);
  const { status_code, detail, headers } = JSON.parse(text)._deferred_error;
  return new Response(JSON.stringify({ detail }), {
    status: status_code,
    headers: { ...headers, "Content-Type": "application/json" },
  });
}
