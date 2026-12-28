// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";
import { create } from "zustand";

import { listGgufVariants } from "@/features/chat/api/chat-api";
import { AUDIO_CPP_REPO } from "../audio-cpp-catalog";
import { pickLabel } from "../page-models";
import type { SimpleJob } from "../simple/jobs";
import type { AudioWorkflowId } from "../workflows";

export interface Starter {
  id: string;
  title: string;
  note: string;
  name: string;
}

const starter = (model: string, title: string, note: string): Starter => ({
  id: model.includes("/") ? model : `${AUDIO_CPP_REPO}/${model}`,
  title,
  note,
  name: pickLabel(model.split("/").at(-1) ?? model),
});
const MING = "audio-cpp/Ming-3.0-TTS-0.5B-GGUF";
const ACE_MUSIC = "audio-cpp/ACE-Music-V1-Flash-GGUF";
const VOICE_ISOLATOR = "Etherll/voice-isolator-GGUF";

export const STARTERS: Record<AudioWorkflowId, readonly Starter[]> = {
  speak: [
    starter(
      "PocketTTS-GGUF",
      "Speaks and copies voices",
      "26 voices, a good first choice",
    ),
    starter(MING, "The most natural", "Four English voices, copies others"),
    starter("Kokoro-82M-GGUF", "Voices in nine languages", "Pick one and type"),
    starter(
      "VoxCPM2-GGUF",
      "Thirty languages",
      "Copies voices too, more to download",
    ),
  ],
  clone: [
    starter("PocketTTS-GGUF", "A quick copy", "A good first choice"),
    starter(MING, "The most natural copy", "In seven languages"),
    starter("VoxCPM2-GGUF", "The closest copy", "In thirty languages, the most to download"),
  ],
  edit: [
    starter(
      "DotTTS-Edit-GGUF",
      "Changes just the words",
      "A good first choice",
    ),
    starter(
      "Vevo2-GGUF",
      "Changes words and delivery",
      "Speaks the whole sentence again",
    ),
  ],
  convert: [
    starter("Chatterbox-GGUF", "Any voice to any voice", "A good first choice"),
    starter("SeedVC-MLX-GGUF", "Keeps the tune", "For singing too"),
    starter("Vevo2-GGUF", "Voice and accent", "More to download"),
  ],
  music: [
    starter(
      "Stable-Audio-3-Small-Music-GGUF",
      "Tunes without words",
      "A good first choice",
    ),
    starter(
      "Stable-Audio-3-Small-SFX-GGUF",
      "Sound effects",
      "Rain, doors, crowds",
    ),
    starter("ACE-Step1.5-GGUF", "Songs with singing", "Changes songs too, the most to download"),
    starter(ACE_MUSIC, "Newer songs with singing", "Still experimental"),
  ],
  separate: [
    starter(
      "HTDemucs-GGUF",
      "Voice, drums, bass and the rest",
      "A good first choice",
    ),
    starter("HTDemucs-6stems-GGUF", "Guitar and piano too", "Six parts"),
    starter(VOICE_ISOLATOR, "Just the voice", "Takes the noise away"),
  ],
  transcribe: [
    starter("Cohere-Transcribe-2-GGUF", "Fewest mistakes", "In 14 languages, a good first choice"),
    starter("Qwen3-ASR-0.6B-GGUF", "Thirty languages", "Small and quick"),
    starter("MOSS-Transcribe-Diarize-GGUF", "Knows who is speaking", "For talks and meetings"),
  ],
};

export const JOB_STARTERS: Record<SimpleJob, readonly Starter[]> = {
  sounds: [
    starter(
      "Stable-Audio-3-Small-SFX-GGUF",
      "Any sound you can describe",
      "A good first choice",
    ),
    starter(
      "Stable-Audio-3-Medium-GGUF",
      "Sounds and music",
      "Richer, more to download",
    ),
  ],
  clean: [
    starter(VOICE_ISOLATOR, "Just the voice", "A good first choice"),
    starter("Sidon-GGUF", "Repairs a bad recording", "Echo, hiss and dropouts"),
    starter("Apollo-GGUF", "Repairs music", "For squashed MP3 files"),
  ],
  design: [
    starter(
      "Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF",
      "Any voice you can describe",
      "A good first choice",
    ),
    starter("VoxCPM2-GGUF", "Copies voices too", "In 30 languages"),
    starter("Maya1-GGUF", "Laughs, sighs and whispers", "The most to download"),
  ],
};

const sizes = new Map<string, { bytes: number; here: boolean }>();
const asked = new Set<string>();
const useReadings = create<{ n: number }>(() => ({ n: 0 }));

export function readStarterSizesAgain() {
  sizes.clear();
  asked.clear();
  useReadings.setState(({ n }) => ({ n: n + 1 }));
}

export const starterSizeKnown = (id: string) => sizes.has(id) || asked.has(id);

/** The exact download of the variant that would be fetched; the catalog's own figure can be of another. */
export function useStarterSizes(starters: readonly Starter[], wanted: boolean) {
  const [, redraw] = useState(0);
  const reading = useReadings(({ n }) => n);
  const key = starters.map(({ id }) => id).join();
  // biome-ignore lint/correctness/useExhaustiveDependencies: the ids say it all
  useEffect(() => {
    if (!wanted) return;
    const request = new AbortController();
    const answered = (id: string) => {
      asked.add(id);
      if (!request.signal.aborted) redraw((n) => n + 1);
    };
    for (const { id } of starters) {
      if (sizes.has(id)) continue;
      void listGgufVariants(id, undefined, { signal: request.signal }).then(
        ({ variants, default_variant }) => {
          const first =
            variants.find(({ quant }) => quant === default_variant) ??
            variants[0];
          const bytes = first?.download_size_bytes ?? first?.size_bytes;
          if (bytes)
            sizes.set(id, {
              bytes,
              here: variants.some(({ downloaded }) => downloaded),
            });
          answered(id);
        },
        () => request.signal.aborted || answered(id),
      );
    }
    return () => request.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, wanted, reading]);
  return sizes;
}

export const sizeText = (bytes: number) =>
  bytes >= 1e9
    ? `${(bytes / 1e9).toFixed(bytes >= 1e10 ? 0 : 1).replace(/\.0$/, "")} GB`
    : `${Math.round(bytes / 1e6)} MB`;
