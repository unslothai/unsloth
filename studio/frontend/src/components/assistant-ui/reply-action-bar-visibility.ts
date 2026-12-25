// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

type ReplyBarState = {
  thread: { isRunning: boolean };
  message: { isLast: boolean; status?: { type: string } };
};

/** Only the reply being generated hides its bar; finished replies keep theirs, whose buttons disable themselves mid-run. */
export const isReplyStreaming = ({ thread, message }: ReplyBarState): boolean =>
  thread.isRunning && (message.isLast || message.status?.type === "running");
