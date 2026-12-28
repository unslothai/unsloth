// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";

import {
  type AudioGalleryClip,
  type AudioGalleryCursor,
  audioGalleryCursor,
  listAudioGallery,
} from "../api";

const PAGE = 100;

export async function findClip(
  id: string,
  live: () => boolean,
): Promise<AudioGalleryClip | null> {
  let before: AudioGalleryCursor | null = null;
  while (live()) {
    const page = await listAudioGallery(0, PAGE, before);
    const found = page.audio.find((clip) => clip.id === id);
    before = audioGalleryCursor(page);
    if (found || !page.has_more || !before) return found ?? null;
  }
  return null;
}

const NO_CLIPS: readonly AudioGalleryClip[] = [];

export function useClip(
  id: string | null,
  clips: readonly AudioGalleryClip[] = NO_CLIPS,
): AudioGalleryClip | null {
  const loaded = clips.find((clip) => clip.id === id) ?? null;
  const [found, setFound] = useState<AudioGalleryClip | null>(null);
  const missing = loaded === null;
  useEffect(() => {
    if (!(missing && id)) return;
    let live = true;
    findClip(id, () => live).then(
      (clip) => live && setFound(clip),
      () => undefined,
    );
    return () => {
      live = false;
    };
  }, [id, missing]);
  return loaded ?? (found?.id === id ? found : null);
}
