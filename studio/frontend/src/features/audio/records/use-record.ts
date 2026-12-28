// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useMemo } from "react";

import type { LibraryItem } from "@/features/library/api";
import { SPOKEN_ROLES, runSiblings } from "@/features/library/audio-items";
import { fileKind } from "@/features/library/file-kind";
import { fileExtension, streamsPreview } from "@/features/library/file-name";
import {
  type Track,
  libraryTrack,
  toggleTrack,
  usePlayback,
} from "@/features/library/audio-playback";
import { audioVoiceLabel } from "../audio-options";
import { formatSeconds } from "../components/waveform-peaks";
import { stemLabel } from "../separation-stems";
import { isDesigned } from "../simple/jobs";
import { clipTitle, isLyrics } from "./record-name";
import { useItemSounds } from "./record-sound";

const KINDS: Record<string, string> = {
  speak: "Speech",
  clone: "Copied voice",
  edit: "Edited speech",
  convert: "New voice",
  music: "Song",
  separate: "Sounds",
};
const ROLES: Record<string, string> = {
  ...SPOKEN_ROLES,
  effect: "With an effect",
};

export const voiceNamed = (voice: string) =>
  baseName(
    /^[a-z]{2}_[a-z0-9_]+$/.test(voice)
      ? audioVoiceLabel(voice, "kokoro_tts").replace(/ \(.*\)$/, "")
      : audioVoiceLabel(voice),
  );
const baseName = (name: string) => name.replace(/\.[a-z0-9]{2,4}$/i, "");

export const itemTitle = (item: LibraryItem, most?: number) =>
  fileKind(item) === "audio" && streamsPreview(item.id, "audio")
    ? recordTitle(item, most)
    : item.name;

export function recordTitle(
  item: LibraryItem,
  most?: number,
): string {
  const own = item.fileName ?? item.name;
  // "Interview 12.05" has no ending to take off.
  if (item.name !== own)
    return fileExtension(item.name) === fileExtension(own) ? baseName(item.name) : item.name;
  // A story's file is named after its title; its prompt is the whole text.
  if (ROLES[item.audio?.role ?? ""] && item.audio?.role !== "effect")
    return baseName(own);
  const prompt = item.media?.prompt ?? "";
  if (isDesigned(item)) return clipTitle(item.audio?.style ?? "", false, most) || baseName(own);
  if (item.audio?.workflow === "separate" || item.audio?.workflow === "convert")
    return baseName(prompt) || baseName(own);
  return (
    clipTitle(
      prompt,
      item.audio?.workflow === "music" && isLyrics(prompt),
      most,
    ) ||
    baseName(own)
  );
}

export function recordKind(
  item: LibraryItem,
  members: readonly LibraryItem[],
): string {
  const audio = item.audio;
  if (!audio) return "Recording";
  if (audio.workflow === "separate" && members.length > 1)
    return `Split into ${members.length} parts`;
  if (audio.workflow === "separate" && audio.role) return stemLabel(audio.role);
  if (audio.role && ROLES[audio.role]) return ROLES[audio.role];
  if (audio.workflow === "music" && audio.mode === "sfx") return "Sound effect";
  if (isDesigned(item)) return "Described voice";
  if (
    (audio.workflow === "clone" || audio.workflow === "speak") &&
    audio.voiceName
  )
    return `As ${voiceNamed(audio.voiceName)}`;
  return KINDS[audio.workflow] ?? "Sound";
}

export function recordLine(
  item: LibraryItem,
  members: readonly LibraryItem[],
): string {
  const seconds = item.audio?.durationS ?? item.media?.durationS;
  const takes = item.audio?.workflow !== "separate" && members.length > 1;
  return [
    recordKind(item, members),
    takes ? `${members.length} takes` : seconds ? formatSeconds(seconds) : null,
  ]
    .filter(Boolean)
    .join(" · ");
}

export const isSplit = (members: readonly LibraryItem[]) =>
  members.length > 1 && members[0].audio?.workflow === "separate";

export function recordTrack(
  item: LibraryItem,
  members: readonly LibraryItem[],
): Track {
  const name = recordTitle(item);
  if (!isSplit(members)) return { ...libraryTrack(item), name };
  const [first, ...rest] = members;
  return {
    ...libraryTrack(first),
    id: `split:${first.audio?.groupId ?? first.id}`,
    name,
    layers: rest.map((part) => ({ id: part.id, url: libraryTrack(part).url })),
    first: first.id,
  };
}

export function useRecord(item: LibraryItem, items: readonly LibraryItem[]) {
  const members = useMemo(() => {
    const run = runSiblings(items, item).filter(({ archived }) => !archived);
    return run.length > 1 ? run : [item];
  }, [items, item]);
  const split = isSplit(members);
  const sounds = useItemSounds(split ? members : [item]);
  const track = useMemo(() => recordTrack(item, members), [item, members]);
  const playback = usePlayback();
  const mine = playback.track?.id === track.id;
  const loaded = mine && !playback.ended;
  const length =
    sounds[0]?.seconds ??
    item.audio?.durationS ??
    item.media?.durationS ??
    (mine ? playback.duration : null);
  return {
    sound: sounds[0] ?? null,
    members,
    split,
    title: recordTitle(item),
    line: recordLine(item, members),
    length,
    track,
    loaded,
    playing: loaded && playback.playing,
    toggle: () => void toggleTrack(track),
  };
}
