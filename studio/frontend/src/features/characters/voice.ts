// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { stripAudioPlayerTags } from "../chat/utils/audio-player-tag.ts";
import { roleplayMetaOf } from "./meta.ts";
import type { NarrationMode } from "./preferences-store";
import { stripSpeakerPrefix } from "./prompt/build.ts";
import type { Character } from "./types";

type SpeechMessage = {
  role: string;
  content: readonly { type: string; text?: string }[];
  metadata?: unknown;
};

// Straight and curly double quotes; single quotes stay, they are apostrophes far more often.
const QUOTED = /"([^"\n]+)"|“([^”\n]+)”/g;
const ACTION = /\*\*?[^*\n]+\*\*?/g;

/** What read aloud says of a reply, by the Settings → Characters narration choice. */
export function narrationText(text: string, mode: NarrationMode): string {
  if (mode === "all") return text;
  const withoutActions = text.replace(ACTION, " ").replace(/[ \t]{2,}/g, " ").trim();
  if (mode === "skipActions") return withoutActions;
  const spoken = [...withoutActions.matchAll(QUOTED)].map((match) => (match[1] ?? match[2]).trim()).filter(Boolean);
  // A reply with no quoted line would otherwise play nothing at all.
  return spoken.length ? spoken.join(" ") : withoutActions;
}

/** The text assistant-ui hands the speech adapter for a message. */
export function speechTextOf(message: SpeechMessage): string {
  return message.content
    .filter((part) => part.type === "text")
    .map((part) => part.text ?? "")
    .join("\n\n");
}

/** The character who said the reply whose speech text is `text`, newest match first. */
export function speakerOfSpokenText(
  messages: readonly SpeechMessage[],
  text: string,
  cast: readonly Character[],
  characters: Readonly<Record<string, Character>>,
): Character | null {
  for (let i = messages.length - 1; i >= 0; i--) {
    const message = messages[i];
    if (message.role !== "assistant" || speechTextOf(message) !== text) continue;
    const meta = roleplayMetaOf(message);
    if (meta?.kind === "reply") return characters[meta.speakerId] ?? null;
    const previous = i > 0 ? roleplayMetaOf(messages[i - 1]) : null;
    if (previous?.kind === "turn") return characters[previous.speakerId] ?? null;
    return cast.length === 1 ? cast[0] : null;
  }
  return null;
}

/** The text to speak for that speaker: its name prefix dropped, then the narration filter. */
export function spokenReply(text: string, speaker: Character | null, mode: NarrationMode): string {
  const said = stripAudioPlayerTags(text);
  return narrationText(speaker ? stripSpeakerPrefix(said, speaker.name) : said, mode);
}
