// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface RecordingProgress {
  percent: number;
  minutesLeft: number | null;
}

/** Share done and time left, from the audio seconds an engine reports; null when it reports none. */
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
let openRecording: OpenRecording | null = null;

/** The open composer registers here so the attachment adapter can hand it a refused recording. */
export function setRecordingTranscriptTarget(open: OpenRecording): () => void {
  openRecording = open;
  return () => {
    if (openRecording === open) openRecording = null;
  };
}

export function recordingTranscriptTarget(): OpenRecording | null {
  return openRecording;
}
