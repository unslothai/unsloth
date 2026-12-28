// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useState } from "react";

import {
  type Track,
  getPlayback,
  playTrack,
  toggleTrack,
  usePlayback,
} from "@/features/library/audio-playback";
import { toast } from "@/lib/toast";
import {
  type AudioVoice,
  deleteAudioClip,
  fetchAudioBlob,
  generateAudio,
  runAudio,
} from "../api";
import { genderOf } from "./voice-gender";

export interface VoiceCard {
  id: string;
  name: string;
  line: string;
  tags: readonly string[];
  saved: AudioVoice | null;
  option: string | null;
}

export function readyMade(id: string, label: string): VoiceCard {
  const match = /^(.*?)\s*\((.*)\)$/.exec(label);
  const about = match?.[2].split(",").map((part) => part.trim()) ?? [];
  const tags = about.map(
    (part) => part.charAt(0).toUpperCase() + part.slice(1),
  );
  return {
    id: `made:${id}`,
    name: match?.[1] ?? label,
    line: tags.join(", ") || "Ready-made",
    tags,
    saved: null,
    option: id,
  };
}

export const savedCard = (voice: AudioVoice): VoiceCard => ({
  id: voice.id,
  name: voice.name,
  line:
    voice.description ||
    [genderOf(voice.tags), voice.language].filter(Boolean).join(", ") ||
    "Your voice",
  tags: [...(voice.tags ?? []), ...(voice.language ? [voice.language] : [])],
  saved: voice,
  option: null,
});

const heard = new Map<string, string>();
const bare = (url: string) => fetchAudioBlob(url);

export interface VoiceSpeaker {
  model: string | null;
  voiceOption: string | null;
  clones: boolean;
}

async function hearVoice(
  voice: VoiceCard,
  line: string,
  host: VoiceSpeaker,
): Promise<string> {
  const key = [host.model, voice.id, line].join("\u0000");
  const had = heard.get(key);
  if (had) return had;
  let blob: Blob;
  if (voice.saved && !line) blob = await bare(voice.saved.url);
  else if (voice.saved) {
    if (!host.clones)
      throw new Error(
        "The loaded model can't copy a voice. Leave the line empty to hear the original.",
      );
    const made = await runAudio({
      part: true,
      workflow: "clone",
      text: line,
      inputs: {
        reference: { voice_id: voice.saved.id },
        reference_text: voice.saved.transcript,
      },
      options: {},
    });
    const clip = made.clips[0];
    if (!clip) throw new Error("The model sent no sound.");
    blob = await fetchAudioBlob(clip.url);
    void deleteAudioClip(clip.id).catch(() => undefined);
  } else {
    const made = await generateAudio(
      line || `Hello, I'm ${voice.name}. This is how I sound.`,
      {
        // Kept out of the history even if the tab closes first.
        part: true,
        audio_options:
          host.voiceOption && voice.option
            ? { [host.voiceOption]: voice.option }
            : {},
      },
    );
    const bytes = Uint8Array.from(atob(made.audio.data), (char) =>
      char.charCodeAt(0),
    );
    blob = new Blob([bytes], { type: `audio/${made.audio.format || "wav"}` });
    if (made.clip_id) void deleteAudioClip(made.clip_id).catch(() => undefined);
  }
  const url = URL.createObjectURL(blob);
  heard.set(key, url);
  return url;
}

/** Counts the presses: only the last voice asked for is played. */
let asked = 0;

export function useVoicePlay(host: VoiceSpeaker, line: string) {
  const playback = usePlayback();
  const [waiting, setWaiting] = useState<string | null>(null);
  const trackOf = (voice: VoiceCard): Track => ({
    id: `voice:${voice.id}:${line}`,
    name: voice.name,
    url: () => hearVoice(voice, line, host),
  });
  return {
    waiting,
    playing: (voice: VoiceCard) =>
      playback.playing && playback.track?.id === `voice:${voice.id}:${line}`,
    loaded: (voice: VoiceCard) =>
      playback.track?.id === `voice:${voice.id}:${line}` && !playback.ended,
    toggle: async (voice: VoiceCard) => {
      const track = trackOf(voice);
      if (playback.track?.id === track.id) {
        asked += 1;
        setWaiting(null);
        return toggleTrack(track);
      }
      if (waiting === voice.id) return;
      const mine = ++asked;
      const before = getPlayback().track;
      setWaiting(voice.id);
      try {
        const url = await track.url();
        const now = getPlayback().track;
        // Something else was started while it was made.
        if (mine !== asked || (now && now !== before)) return;
        await playTrack({ ...track, url: async () => url });
      } catch (error) {
        if (mine !== asked) return;
        toast.error(`Could not play ${voice.name}`, {
          description: error instanceof Error ? error.message : undefined,
        });
      } finally {
        setWaiting((now) => (now === voice.id ? null : now));
      }
    },
  };
}
