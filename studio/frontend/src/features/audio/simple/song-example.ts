// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type Track,
  setQuiet,
} from "@/features/library/audio-playback";
import { SONG_PARTS } from "../examples";
import { useTrackPlay } from "../records/record-page";
import { useBlobSound } from "../records/record-sound";

export const SONG: Track = {
  id: "example:song",
  name: "Our demo song",
  url: async () => SONG_PARTS[0].src,
  first: SONG_PARTS[0].id,
  layers: SONG_PARTS.slice(1).map(({ id, src }) => ({
    id,
    url: async () => src,
  })),
};

export function useSongExample() {
  const sounds = [
    useBlobSound(SONG_PARTS[0].src),
    useBlobSound(SONG_PARTS[1].src),
    useBlobSound(SONG_PARTS[2].src),
    useBlobSound(SONG_PARTS[3].src),
  ];
  const play = useTrackPlay(SONG, sounds[0]?.seconds ?? null);
  return {
    ...play,
    togglePart: (id: string) => {
      const next = new Set(play.quiet);
      if (!next.delete(id)) next.add(id);
      setQuiet(next);
    },
    sound: sounds[0],
    parts: SONG_PARTS.map(({ id }, i) => ({
      id,
      sound: sounds[i],
      muted: play.quiet?.has(id) ?? false,
    })),
  };
}
