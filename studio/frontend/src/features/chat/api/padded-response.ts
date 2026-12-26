// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Mirrors require_completed_padded_body in unsloth_cli/_inference.py.
export function assertCompletedPaddedBody(body: unknown, label: string): void {
  const complete =
    typeof body === "object" &&
    body !== null &&
    !Array.isArray(body) &&
    Object.keys(body).length > 0;
  if (complete) {
    return;
  }
  throw Object.assign(
    new Error(
      `${label} did not report completion: the connection closed before the server's reply arrived. Check the model's status before retrying.`,
    ),
    { unslothTransportFailure: true },
  );
}
