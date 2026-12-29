// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const READ_RETRY_MS = 3000;

function mayAnswerLater(error: unknown): boolean {
  const { unslothTransportFailure, status } = (error ?? {}) as {
    unslothTransportFailure?: unknown;
    status?: unknown;
  };
  return unslothTransportFailure === true || (typeof status === "number" && status >= 500);
}

/** Reads again after a lost connection or a server error; any other failure is final. */
export async function readUntilAnswered<T>(
  read: () => Promise<T>,
  wanted: () => boolean,
  onRetry: (error: unknown) => void,
): Promise<T> {
  for (;;) {
    try {
      return await read();
    } catch (error) {
      if (!mayAnswerLater(error) || !wanted()) throw error;
      onRetry(error);
      await new Promise((resolve) => setTimeout(resolve, READ_RETRY_MS));
      if (!wanted()) throw error;
    }
  }
}
