// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { composerTargets } from "./composer-targets.ts";

export interface RecordingProgress {
  percent: number;
  minutesLeft: number | null;
}

export function recordingProgress(
  update: { processed_seconds?: number; duration?: number },
  elapsedMs: number,
): RecordingProgress | null {
  const { processed_seconds: processed, duration } = update;
  if (processed === undefined || !duration || !(processed >= 0)) return null;
  const share = Math.min(1, processed / duration);
  return {
    percent: Math.min(99, Math.floor(share * 100)),
    minutesLeft:
      share > 0
        ? Math.max(1, Math.ceil((elapsedMs * (1 - share)) / share / 60_000))
        : null,
  };
}

export function transcriptFileName(recordingName: string): string {
  return `${recordingName.replace(/\.[^.]+$/, "") || "recording"} transcript.txt`;
}

type OpenRecording = (file: File) => void;
const targets = composerTargets<{ owner: string; open: OpenRecording }>();

export function setRecordingTranscriptTarget(
  threadId: string,
  owner: string,
  open: OpenRecording,
): () => void {
  return targets.set(threadId, { owner, open });
}

export function recordingTranscriptTarget(threadId: string): OpenRecording | null {
  const added = targets.get(threadId);
  if (!added) return null;
  return (file) => {
    // The next draft can reuse this one's thread id.
    const current = targets.get(threadId);
    if (current?.owner === added.owner) current.open(file);
  };
}
