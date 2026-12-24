// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { numberedCitations } from "@/components/assistant-ui/citation-utils";
import { findCodeBlockRegions } from "@/lib/latex";
import { useCharacterPreferences } from "@/features/characters/preferences-store";
import type { Character } from "@/features/characters/types";
import { spokenReply } from "@/features/characters/voice";
import { requestReplySpeech } from "../adapters/studio-speech-synthesis-adapter";
import { answerTextFromParts, stripSearchImageTokens } from "../search-images/search-images";
import type { OpenAIChatCompletionsRequest } from "../types/api";
import { audioPlayerTag } from "../utils/audio-player-tag";
import { markdownToSpeechText } from "../utils/speech-text";

// The backend runs no tools on a direct spoken reply and refuses one with an image, a video, extra clips or stop strings.
// Where chat does not hear clips (Transformers), a clip sent any other way is transcribed, not answered.
export function canSpeakReplyDirectly(
  request: OpenAIChatCompletionsRequest,
  chatAudio: boolean | undefined,
): boolean {
  return !(
    request.image_base64 ||
    request.video_base64 ||
    (chatAudio && (request.enable_tools || request.stop?.length || request.extra_audio_base64?.length))
  );
}

function withoutCodeBlocks(text: string): string {
  let kept = "";
  let at = 0;
  for (const [start, end] of findCodeBlockRegions(text)) {
    const [, ticks, line] = /^(`*)([^\r\n]*)/.exec(text.slice(start, end)) ?? [];
    if (ticks && (ticks.length < 3 || line?.includes("`"))) continue;
    kept += text.slice(at, start);
    at = end;
  }
  return kept + text.slice(at);
}

function replySpeechText(
  content: ReadonlyArray<{ type: string; text?: unknown }>,
  speaker: Character | undefined,
): string {
  const answer = withoutCodeBlocks(stripSearchImageTokens(answerTextFromParts(content)));
  return markdownToSpeechText(
    speaker ? spokenReply(answer, speaker, useCharacterPreferences.getState().narration) : answer,
    numberedCitations(content).map((citation) => citation.number as number),
  );
}

export async function readReplyAloud(
  content: ReadonlyArray<{ type: string; text?: unknown }>,
  speaker: Character | undefined,
  model: string,
  signal: AbortSignal,
): Promise<string | null> {
  try {
    const text = replySpeechText(content, speaker);
    if (!/[\p{L}\p{N}]/u.test(text)) return null;
    return audioPlayerTag(await requestReplySpeech(text, model, signal));
  } catch {
    return null;
  }
}
