// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Returns null and stops the transfer if the declared or actual body exceeds the limit. */
export async function readLimitedBlob(
  response: Response,
  maxBytes = Infinity,
): Promise<Blob | null> {
  if (maxBytes === Infinity) {
    return response.blob();
  }
  if (Number(response.headers.get("content-length")) > maxBytes) {
    response.body?.cancel().catch(() => undefined);
    return null;
  }
  const type = response.headers.get("content-type") ?? "";
  if (!response.body) {
    return new Blob([], { type });
  }
  const reader = response.body.getReader();
  const chunks: Uint8Array<ArrayBuffer>[] = [];
  let size = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) {
        return new Blob(chunks, { type });
      }
      size += value.byteLength;
      if (size > maxBytes) {
        reader.cancel().catch(() => undefined);
        return null;
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }
}
