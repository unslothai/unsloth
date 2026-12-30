// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
const targets = new Map<string, OpenRecording>();

export function setRecordingTranscriptTarget(open: OpenRecording, threadId: string): () => void {
  // A toast can outlive a draft, even when the next draft reuses its local id.
  const target = (file: File) => {
    if (targets.get(threadId) === target) open(file);
  };
  targets.set(threadId, target);
  return () => {
    if (targets.get(threadId) === target) targets.delete(threadId);
  };
}

export function recordingTranscriptTarget(threadId: string): OpenRecording | null {
  return targets.get(threadId) ?? null;
}
