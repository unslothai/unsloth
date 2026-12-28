// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";

import { type AudioGalleryClip, getAudioClip } from "../api";

const NO_CLIPS: readonly AudioGalleryClip[] = [];

/** The clip behind a library item: from `clips`, or in full from the server when they lack it or its lines. */
export function useClip(
  itemId: string | null,
  clips: readonly AudioGalleryClip[] = NO_CLIPS,
): AudioGalleryClip | null {
  const id = itemId?.startsWith("audio:")
    ? itemId.slice("audio:".length)
    : null;
  const listed = clips.find((clip) => clip.id === id) ?? null;
  const [found, setFound] = useState<AudioGalleryClip | null>(null);
  const whole = listed !== null && listed.settings?.lines !== null;
  useEffect(() => {
    if (whole || !id) return;
    let live = true;
    getAudioClip(id).then(
      (clip) => live && setFound(clip),
      () => undefined,
    );
    return () => {
      live = false;
    };
  }, [id, whole]);
  return !whole && found?.id === id ? found : listed;
}
