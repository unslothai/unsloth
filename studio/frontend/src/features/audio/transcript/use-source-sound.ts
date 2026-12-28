// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type Track,
  getPlayback,
  playTrack,
  playbackSeconds,
  resumePlayback,
  seekTo,
  stopLibraryAudio,
  toggleTrack,
  usePlayback,
} from "@/features/library/audio-playback";
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AudioApiError,
  fetchAudioBlobWithin,
  fetchAudioPeaks,
  fetchAudioSignedUrl,
} from "../api";
import { type AudioSourceSelection, sourceFileUrl } from "../audio-run-request";
import { DECODE_MAX_BYTES } from "../components/waveform-decode";
import { type RecordSound, soundOfBlob } from "../records/record-sound";
import { soundFromPeaks } from "../records/sound-shape";
import { transcriptTitle } from "./transcript-document";

const DECODE_MAX_SECONDS = 10 * 60;

type SourceId = Pick<AudioSourceSelection, "kind" | "id" | "name">;

const trackIdOf = ({ kind, id }: Pick<SourceId, "kind" | "id">) =>
  `transcript:${kind}:${id}`;

export function stopSourceSound(
  source: Pick<SourceId, "kind" | "id"> | null | undefined,
) {
  if (source && getPlayback().track?.id === trackIdOf(source))
    stopLibraryAudio();
}

const known = new Map<string, RecordSound>();
const KEPT = 40;

async function readSound(
  fileUrl: string,
  seconds: number | null,
  signal: AbortSignal,
): Promise<RecordSound> {
  // A long one would take gigabytes to decode here, so the server sends its outline.
  if (seconds !== null && seconds <= DECODE_MAX_SECONDS) {
    const blob = await fetchAudioBlobWithin(fileUrl, DECODE_MAX_BYTES, signal);
    const sound = blob && (await soundOfBlob(blob).catch(() => null));
    if (sound) return sound;
  }
  return soundFromPeaks(await fetchAudioPeaks(fileUrl, signal), seconds);
}

export function useSourceSound(
  source: SourceId | null,
  seconds: number | null,
) {
  const kind = source?.kind;
  const id = source?.id;
  const name = source?.name ?? "";
  const key = kind && id ? `${kind}:${id}` : null;
  const [read, setRead] = useState<{
    key: string;
    sound: RecordSound | null;
    missing: boolean;
  } | null>(null);
  useEffect(() => {
    if (!(kind && id && key)) return;
    const had = known.get(key);
    if (had) return setRead({ key, sound: had, missing: false });
    const controller = new AbortController();
    readSound(sourceFileUrl({ kind, id }), seconds, controller.signal).then(
      (sound) => {
        known.set(key, sound);
        if (known.size > KEPT)
          known.delete(known.keys().next().value as string);
        if (!controller.signal.aborted) setRead({ key, sound, missing: false });
      },
      (error: unknown) => {
        if (controller.signal.aborted) return;
        setRead({
          key,
          sound: null,
          missing: error instanceof AudioApiError && error.status === 404,
        });
      },
    );
    return () => controller.abort();
  }, [kind, id, key, seconds]);

  const track = useMemo<Track | null>(
    () =>
      kind && id
        ? {
            id: trackIdOf({ kind, id }),
            name: transcriptTitle(name),
            url: () => fetchAudioSignedUrl(sourceFileUrl({ kind, id })),
            seconds,
          }
        : null,
    [kind, id, name, seconds],
  );
  const playback = usePlayback();
  const loaded =
    track !== null && playback.track?.id === track.id && !playback.ended;
  const playing = loaded && playback.playing;
  const mine = read?.key === key ? read : null;
  const length = mine?.sound?.seconds ?? seconds;

  const toggle = useCallback(() => {
    if (track) void toggleTrack(track);
  }, [track]);
  const jump = useCallback(
    (to: number) => {
      if (!track) return;
      if (loaded) {
        seekTo(to);
        resumePlayback();
      } else void playTrack(track, to);
    },
    [track, loaded],
  );

  return {
    sound: mine?.sound ?? null,
    missing: source === null || mine?.missing === true,
    length,
    loaded,
    playing,
    at: loaded && length ? Math.min(1, playbackSeconds() / length) : null,
    toggle: mine?.missing ? null : track && toggle,
    jump,
  };
}
