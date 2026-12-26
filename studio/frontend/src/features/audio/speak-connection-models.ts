// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const SELF_HOSTED_TYPES = new Set(["custom", "vllm", "llama_cpp", "lemonade", "unsloth_studio"]);
const SPEECH_MODEL_ID =
  /kokoro|tts|speech|orpheus|piper|chatterbox|parler|zonos|cosyvoice|(?:^|[\W_])(?:f5|csm|dia|bark|melo|sesame)(?:[\W_\d]|$)/i;
const TRANSCRIBE_MODEL_ID =
  /whisper|transcri|parakeet|(?:^|[\W_])(?:asr|stt)(?:[\W_]|$)/i;

export interface ConnectionSpeechModel {
  id: string;
  max_speed: number;
  shutdown_date?: string | null;
}

// Shutdown dates: https://developers.openai.com/api/docs/deprecations
export const OPENAI_FALLBACK_SPEECH_MODELS: readonly ConnectionSpeechModel[] = [
  { id: "gpt-realtime-2.1-mini", max_speed: 1.5 },
  { id: "gpt-4o-mini-tts", max_speed: 4, shutdown_date: "2027-01-06" },
  { id: "tts-1", max_speed: 4, shutdown_date: "2027-01-06" },
  { id: "tts-1-hd", max_speed: 4, shutdown_date: "2027-01-06" },
];

const OPENAI_ABOUT: Readonly<Record<string, string>> = {
  "gpt-realtime-2.1-mini": "The newest. Follows your style notes.",
  "gpt-4o-mini-tts": "Follows your style notes.",
  "tts-1": "Quick, for drafts.",
  "tts-1-hd": "Clearer sound, but slower.",
};

export function speechModelAbout({ id, shutdown_date }: ConnectionSpeechModel): string | undefined {
  const ends = shutdown_date
    ? `Ends ${new Date(shutdown_date).toLocaleDateString(undefined, { dateStyle: "medium", timeZone: "UTC" })}.`
    : undefined;
  return [OPENAI_ABOUT[id], ends].filter(Boolean).join(" ") || undefined;
}

export function speechModelOrder(id: string): number | undefined {
  const at = OPENAI_FALLBACK_SPEECH_MODELS.findIndex((model) => model.id === id);
  return at < 0 ? undefined : at;
}

export const DEFAULT_VOICE = "alloy";

/** The voice to begin with: a server with its own voices, such as Kokoro's, may not have the default. */
export const firstVoice = (voices: readonly { id: string }[]): string =>
  voices.some(({ id }) => id === DEFAULT_VOICE) ? DEFAULT_VOICE : (voices[0]?.id ?? DEFAULT_VOICE);

interface SpeechProvider {
  providerType: string;
  baseUrl?: string;
  models: readonly string[];
  sharedByOwner?: boolean;
}

export function isDirectOpenAISpeechProvider(connection: SpeechProvider): boolean {
  if (connection.providerType !== "openai") return false;
  if (!connection.baseUrl) return true;
  try {
    const url = new URL(connection.baseUrl);
    return url.origin === "https://api.openai.com";
  } catch {
    return false;
  }
}

export function connectionSpeechModels(
  connection: SpeechProvider,
  openAIModels: readonly ConnectionSpeechModel[] = OPENAI_FALLBACK_SPEECH_MODELS,
  now = Date.now(),
): ConnectionSpeechModel[] {
  if (isDirectOpenAISpeechProvider(connection)) {
    return openAIModels.filter((model) =>
      (!model.shutdown_date || now < Date.parse(model.shutdown_date)) &&
      (!connection.sharedByOwner || connection.models.includes(model.id)),
    );
  }
  // Azure uses deployment names.
  return connection.providerType === "openai" ||
    SELF_HOSTED_TYPES.has(connection.providerType)
    ? connection.models
        .filter((id) => SPEECH_MODEL_ID.test(id) && !TRANSCRIBE_MODEL_ID.test(id))
        .map((id) => ({ id, max_speed: 4 }))
    : [];
}
