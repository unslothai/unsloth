// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { uploadAudioInput } from "./api";
import {
  fetchSttCapabilities,
  transcribeSourceWithProgress,
} from "./transcribe-api";
import { toTxt } from "./transcript-export";
import { detailsFrom } from "./transcript-model";
import type { TranscriptProgress } from "./transcript-stream";

/** Transcribes a file of any length the server takes, naming speakers when the model can. */
export async function transcribeRecording(
  file: File,
  options: {
    model: string;
    engine: string;
    device: string;
    language: string;
    signal: AbortSignal;
  },
  onProgress: (progress: TranscriptProgress) => void,
): Promise<string> {
  const [input, capabilities] = await Promise.all([
    uploadAudioInput(file, file.name, { signal: options.signal }),
    fetchSttCapabilities(options.model, options.engine, options.signal).catch(
      () => null,
    ),
  ]);
  const result = await transcribeSourceWithProgress(
    { input_id: input.id },
    file.name,
    {
      ...options,
      timestamps: false,
      speakers: capabilities?.speakers === true,
    },
    onProgress,
  );
  return toTxt({
    title: file.name,
    text: result.text,
    model: result.model,
    details: detailsFrom(result),
    names: {},
  }).trim();
}
