// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  fetchAudioBlobWithin,
  fetchAudioPeaks,
  fetchAudioSignedUrl,
} from "./api";
import type { AudioPlaybackLinks } from "./audio-playback-links";
import { type AudioSourceSelection, sourceFileUrl } from "./audio-run-request";
import {
  DECODE_MAX_BYTES,
  type DecodedAudio,
  decodePeaks,
} from "./components/waveform-decode";

type SourceId = Pick<AudioSourceSelection, "kind" | "id">;

/** A stored recording to play: its own copy up to 60 MB, else a signed link that streams it. */
export async function openSourceAudio(
  source: SourceId,
  links: AudioPlaybackLinks,
  signal: AbortSignal,
): Promise<{ url: string; decode: () => Promise<DecodedAudio> }> {
  const fileUrl = sourceFileUrl(source);
  const blob = await fetchAudioBlobWithin(fileUrl, DECODE_MAX_BYTES, signal);
  if (!blob) links.set(fileUrl, await fetchAudioSignedUrl(fileUrl, signal));
  return {
    url: blob ? URL.createObjectURL(blob) : (links.get(fileUrl) as string),
    decode: () => decodePeaks(blob, () => fetchAudioPeaks(fileUrl, signal)),
  };
}

/** The next link once `failedUrl` stops playing; null for a local copy or a link just renewed. */
export function renewSourceLink(
  source: SourceId,
  links: AudioPlaybackLinks,
  failedUrl: string,
): Promise<string> | null {
  const fileUrl = sourceFileUrl(source);
  if (!links.retry(fileUrl, failedUrl)) return null;
  return fetchAudioSignedUrl(fileUrl).then((url) => {
    links.set(fileUrl, url);
    return url;
  });
}
