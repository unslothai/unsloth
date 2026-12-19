// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/**
 * Whether any of these sandbox sessions holds a file, probed in order.
 * A failed probe counts as holding: hiding the delete-files choice on a
 * guess could leave files behind with no way to ask for them to go.
 */
export async function anySandboxHasFiles(
  sessions: readonly string[],
  probe: (sessionId: string) => Promise<boolean>,
): Promise<boolean> {
  for (const sessionId of sessions) {
    try {
      if (await probe(sessionId)) return true;
    } catch {
      return true;
    }
  }
  return false;
}

export async function probeDeleteFiles(
  latest: { current: number },
  result: Promise<boolean> | null,
  setHasFiles: (value: boolean | null) => void,
): Promise<void> {
  const id = ++latest.current;
  setHasFiles(null);
  if (!result) return;
  const hasFiles = await result.catch(() => true);
  if (id === latest.current) setHasFiles(hasFiles);
}
