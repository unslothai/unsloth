// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const PLAYER_TAG = /\n{0,2}<audio-player\s+src="(?:data:audio\/[^"]*|\[audio\])"\s*\/>/g;
const AUDIO_DATA_URI = /data:audio\/[a-z0-9.+-]+;base64,[A-Za-z0-9+/=]+/g;

export function audioPlayerTag(wavBase64: string): string {
  return `<audio-player src="data:audio/wav;base64,${wavBase64}" />`;
}

export function stripAudioPlayerTags(text: string): string {
  return text.includes("<audio-player") ? text.replace(PLAYER_TAG, "") : text;
}

// A reply that was only a clip keeps a placeholder, so its turn is not dropped from the history.
export function replayTextWithoutClips(text: string): string {
  const prose = stripAudioPlayerTags(text);
  return prose.trim() || !text.trim() ? prose.replace(AUDIO_DATA_URI, "[audio]") : "[audio]";
}
