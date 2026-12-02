// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const SELF_HOSTED_TYPES = new Set(["custom", "vllm", "llama_cpp", "lemonade"]);
const SPEECH_MODEL_ID =
  /kokoro|tts|speech|orpheus|piper|chatterbox|parler|zonos|cosyvoice|(?:^|[\W_])(?:f5|csm|dia|bark|melo|sesame)(?:[\W_\d]|$)/i;
// A self-hosted server such as speaches lists its speech-to-text models beside its voices.
const TRANSCRIBE_MODEL_ID =
  /whisper|transcri|parakeet|(?:^|[\W_])(?:asr|stt)(?:[\W_]|$)/i;

export interface ConnectionSpeechModel {
  id: string;
  max_speed: number;
  shutdown_date?: string | null;
}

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
  openAIModels: readonly ConnectionSpeechModel[] = [],
  now = Date.now(),
): ConnectionSpeechModel[] {
  if (isDirectOpenAISpeechProvider(connection)) {
    // The catalog may be cached in this tab when a model reaches its shutdown date.
    return openAIModels.filter((model) =>
      (!model.shutdown_date || now < Date.parse(model.shutdown_date)) &&
      (!connection.sharedByOwner || connection.models.includes(model.id)),
    );
  }
  // Azure and other OpenAI-typed endpoints name models by deployment.
  return connection.providerType === "openai" ||
    SELF_HOSTED_TYPES.has(connection.providerType)
    ? connection.models
        .filter((id) => SPEECH_MODEL_ID.test(id) && !TRANSCRIBE_MODEL_ID.test(id))
        .map((id) => ({ id, max_speed: 4 }))
    : [];
}
