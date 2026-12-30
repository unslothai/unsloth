// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";
import { create } from "zustand";

import { listGgufVariants } from "@/features/chat/api/chat-api";
import { AUDIO_CPP_REPO, listingForTool } from "../audio-cpp-catalog";
import { pickLabel } from "../page-models";
import type { AudioTool } from "../model-tools";
import type { SimpleJob } from "../simple/jobs";
import type { AudioWorkflowId } from "../workflows";

export interface Starter {
  id: string;
  title: string;
  name: string;
}

const starter = (model: string, title: string): Starter => ({
  id: model.includes("/") ? model : `${AUDIO_CPP_REPO}/${model}`,
  title,
  name: pickLabel(model.split("/").at(-1) ?? model),
});
const MING = "audio-cpp/Ming-3.0-TTS-0.5B-GGUF";
const ACE_MUSIC = "audio-cpp/ACE-Music-V1-Flash-GGUF";
const VOICE_ISOLATOR = "Etherll/voice-isolator-GGUF";

export const STARTERS: Record<AudioWorkflowId, readonly Starter[]> = {
  speak: [
    starter("PocketTTS-GGUF", "Speaks and copies voices"),
    starter(MING, "The most natural"),
    starter("Kokoro-82M-GGUF", "Voices in nine languages"),
    starter("VoxCPM2-GGUF", "Thirty languages"),
  ],
  clone: [
    starter("PocketTTS-GGUF", "A quick copy"),
    starter(MING, "The most natural copy"),
    starter("VoxCPM2-GGUF", "The closest copy"),
  ],
  edit: [
    starter("DotTTS-Edit-GGUF", "Changes just the words"),
    starter("Vevo2-GGUF", "Changes words and delivery"),
  ],
  convert: [
    starter("Chatterbox-GGUF", "Any voice to any voice"),
    starter("SeedVC-MLX-GGUF", "Keeps the tune"),
    starter("Vevo2-GGUF", "Voice and accent"),
  ],
  music: [
    starter("Stable-Audio-3-Small-Music-GGUF", "Tunes without words"),
    starter("Stable-Audio-3-Small-SFX-GGUF", "Sound effects"),
    starter("ACE-Step1.5-GGUF", "Songs with singing"),
    starter(ACE_MUSIC, "Newer songs with singing"),
  ],
  separate: [
    starter("HTDemucs-GGUF", "Voice, drums, bass and the rest"),
    starter("HTDemucs-6stems-GGUF", "Guitar and piano too"),
    starter(VOICE_ISOLATOR, "Just the voice"),
  ],
  transcribe: [
    starter("Cohere-Transcribe-2-GGUF", "Fewest mistakes"),
    starter("Qwen3-ASR-0.6B-GGUF", "Thirty languages"),
    starter("MOSS-Transcribe-Diarize-GGUF", "Knows who is speaking"),
  ],
};

export const JOB_STARTERS: Record<SimpleJob, readonly Starter[]> = {
  sounds: [
    starter("Stable-Audio-3-Small-SFX-GGUF", "Any sound you can describe"),
    starter("Stable-Audio-3-Medium-GGUF", "Sounds and music"),
  ],
  clean: [
    starter(VOICE_ISOLATOR, "Just the voice"),
    starter("Sidon-GGUF", "Repairs a bad recording"),
    starter("Apollo-GGUF", "Repairs music"),
  ],
  design: [
    starter("Qwen3-TTS-12Hz-1.7B-VoiceDesign-GGUF", "Any voice you can describe"),
    starter("VoxCPM2-GGUF", "Copies voices too"),
    starter("Maya1-GGUF", "Laughs, sighs and whispers"),
  ],
};

type Listing = Awaited<ReturnType<typeof listGgufVariants>>;
const listings = new Map<string, Listing | null>();
const useReadings = create<{ n: number }>(() => ({ n: 0 }));

export function readStarterSizesAgain() {
  listings.clear();
  useReadings.setState(({ n }) => ({ n: n + 1 }));
}

export const starterSizeKnown = (id: string) => listings.has(id);

const sizeIn = (listing: Listing, tool: AudioTool) => {
  const { variants, default_variant } = listingForTool(listing, tool);
  const first = variants.find(({ quant }) => quant === default_variant) ?? variants[0];
  const bytes = first?.download_size_bytes ?? first?.size_bytes;
  return bytes ? { bytes, here: variants.some(({ downloaded }) => downloaded) } : null;
};

export function useStarterSizes(
  starters: readonly Pick<Starter, "id">[],
  tool: AudioTool,
  wanted: boolean,
) {
  const [, redraw] = useState(0);
  const reading = useReadings(({ n }) => n);
  const key = starters.map(({ id }) => id).join();
  // biome-ignore lint/correctness/useExhaustiveDependencies: the ids say it all
  useEffect(() => {
    if (!wanted) return;
    const request = new AbortController();
    const answered = (id: string, listing: Listing | null) => {
      listings.set(id, listing);
      if (!request.signal.aborted) redraw((n) => n + 1);
    };
    for (const { id } of starters) {
      if (listings.get(id)) continue;
      void listGgufVariants(id, undefined, { signal: request.signal }).then(
        (listing) => answered(id, listing),
        () => request.signal.aborted || answered(id, null),
      );
    }
    return () => request.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, wanted, reading]);
  return (id: string) => {
    const listing = listings.get(id);
    return listing ? sizeIn(listing, tool) : null;
  };
}

export const sizeText = (bytes: number) =>
  bytes >= 1e9
    ? `${(bytes / 1e9).toFixed(bytes >= 1e10 ? 0 : 1).replace(/\.0$/, "")} GB`
    : `${Math.round(bytes / 1e6)} MB`;
