// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Mirrors _STEM_ORDER in studio/backend/routes/inference.py. */
export const STEM_ORDER: readonly string[] = [
  "vocals",
  "drums",
  "bass",
  "guitar",
  "piano",
  "other",
  "instrumental",
];

const STEM_LABELS: Record<string, string> = {
  vocals: "Vocals",
  drums: "Drums",
  bass: "Bass",
  guitar: "Guitar",
  piano: "Piano",
  other: "Other",
  instrumental: "Instrumental",
};

export function stemLabel(id: string): string {
  const known = STEM_LABELS[id];
  if (known) return known;
  const words = id.replace(/[_-]+/g, " ").trim();
  return words ? words[0].toUpperCase() + words.slice(1) : "Stem";
}

export function orderStems<T extends string>(ids: readonly T[]): T[] {
  const rank = (id: string) => {
    const index = STEM_ORDER.indexOf(id);
    return index === -1 ? STEM_ORDER.length : index;
  };
  return ids
    .map((id, index) => ({ id, index }))
    .sort((a, b) => rank(a.id) - rank(b.id) || a.index - b.index)
    .map(({ id }) => id);
}

interface SongPart {
  role?: string | null;
  group_id?: string | null;
  workflow?: string | null;
}

/** A split song is listed as whichever part was saved last; what is done with it is done with its voice. */
export const voicePart = <T extends SongPart>(
  clip: T,
  clips: readonly T[],
): T =>
  (clip.group_id &&
    clip.workflow === "separate" &&
    clips.find(
      ({ group_id, role }) => group_id === clip.group_id && role === "vocals",
    )) ||
  clip;
