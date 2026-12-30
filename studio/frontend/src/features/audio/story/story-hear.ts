// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createContext, useState } from "react";

import { type Track, playTrack, toggleTrack, usePlayback } from "@/features/library/audio-playback";
import { toast } from "@/lib/toast";
import type { VoiceCard } from "../records/voice-cards";
import { hearKey, hearLine } from "./story-run";
import type { Saying } from "./story-words";

export const StoryPane = createContext<HTMLElement | null>(null);

export function useHear(model: string | null, voiceOption: string | null, sayings: readonly Saying[], onNoModel: () => void) {
  const playback = usePlayback();
  const [waiting, setWaiting] = useState<string | null>(null);
  const keyOf = (voice: VoiceCard, text: string) => hearKey(voice, text, model, sayings);
  return {
    waiting: (voice: VoiceCard, text: string) => waiting === keyOf(voice, text),
    playing: (voice: VoiceCard, text: string) => playback.playing && playback.track?.id === `story:${keyOf(voice, text)}`,
    toggle: async (voice: VoiceCard, text: string) => {
      if (model === null) return onNoModel();
      const key = keyOf(voice, text);
      const track: Track = {
        id: `story:${key}`,
        name: voice.name,
        url: () => hearLine(voice, text, key, voiceOption),
      };
      if (playback.track?.id === track.id) return toggleTrack(track);
      setWaiting(key);
      try {
        await track.url();
        await playTrack(track);
      } catch (error) {
        toast.error(`Could not play ${voice.name}`, {
          description: error instanceof Error ? error.message : undefined,
        });
      } finally {
        setWaiting((now) => (now === key ? null : now));
      }
    },
  };
}
export type Hear = ReturnType<typeof useHear>;
