// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** A slash command for the claw (answered without the model, at this window), not a message. A
 * message with files is a message, whatever its text starts with, as on Telegram. */
export function isClawCommand(text: string, fileCount: number): boolean {
  return fileCount === 0 && /^\/[a-z]/i.test(text.trim());
}
