// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// No app imports: node tests.

import {
  AUDIO_CPP_DICTATION_MODELS,
  AUDIO_CPP_MODELS,
  AUDIO_CPP_STT_KEYS,
  type AudioCppSttKey,
  audioCppDisplayName,
  audioCppModelFor,
  audioCppWorkflowsFor,
  isAudioCppFolderId,
} from "../../audio/audio-cpp-catalog.ts";
import { formatBytes } from "../../hub/lib/format.ts";

/** Mirrored by the backend sidecars; recommended first. */
export const STT_MODELS = [
  "qwen3-asr-0.6b",
  "qwen3-asr-1.7b",
  "tiny",
  "base",
  "small",
  "large-v3-turbo",
  "large-v3",
  ...AUDIO_CPP_STT_KEYS,
] as const;

export const RECOMMENDED_STT_MODELS: ReadonlySet<SttModel> = new Set([
  "qwen3-asr-0.6b",
  "qwen3-asr-1.7b",
]);

export const MTMD_STT_MODELS: ReadonlySet<SttModel> = new Set([
  "qwen3-asr-0.6b",
  "qwen3-asr-1.7b",
]);
export const AUDIO_CPP_STT_MODELS: ReadonlySet<SttModel> = new Set(
  AUDIO_CPP_STT_KEYS,
);
const KEYED_FOLDERS = new Set(
  AUDIO_CPP_DICTATION_MODELS.map((model) => model.id.toLowerCase()),
);
export const AUDIO_CPP_STT_FOLDER_IDS: readonly string[] =
  AUDIO_CPP_MODELS.filter(
    (model) =>
      audioCppWorkflowsFor(model).includes("transcribe") &&
      !KEYED_FOLDERS.has(model.id.toLowerCase()),
  ).map((model) => model.id);
export const STT_PICKER_MODELS: readonly SttModel[] = [
  ...STT_MODELS,
  ...AUDIO_CPP_STT_FOLDER_IDS,
];
export const STT_MODEL_LANGUAGES: ReadonlyMap<SttModel, readonly string[]> =
  new Map(
    [
      ...AUDIO_CPP_DICTATION_MODELS.map((model) => [model.key, model.id]),
      ...AUDIO_CPP_STT_FOLDER_IDS.map((id) => [id, id]),
    ].flatMap(([model, id]) => {
      const languages = audioCppModelFor(id)?.languages;
      return languages ? [[model, languages] as const] : [];
    }),
  );
export const ENGLISH_ONLY_STT_MODELS: ReadonlySet<SttModel> = new Set(
  [...STT_MODEL_LANGUAGES]
    .filter(([, languages]) => languages.length === 1 && languages[0] === "en")
    .map(([model]) => model),
);
export type DefaultSttModel = (typeof STT_MODELS)[number];
export type SttModel = string;
export const STT_MODEL_REPOS: Record<DefaultSttModel, string> = {
  tiny: "unsloth/whisper-tiny",
  base: "unsloth/whisper-base",
  small: "unsloth/whisper-small",
  "large-v3-turbo": "unsloth/whisper-large-v3-turbo",
  "large-v3": "unsloth/whisper-large-v3",
  "qwen3-asr-0.6b": "unslothai/Qwen3-ASR-0.6B-GGUF",
  "qwen3-asr-1.7b": "unslothai/Qwen3-ASR-1.7B-GGUF",
  ...(Object.fromEntries(
    AUDIO_CPP_DICTATION_MODELS.map((model) => [model.key, model.id]),
  ) as Record<AudioCppSttKey, string>),
};
export function sttPickerModels(
  downloadedAudioCpp: readonly string[],
): readonly SttModel[] {
  const listed = new Set(
    STT_PICKER_MODELS.flatMap((model) => [
      model.toLowerCase(),
      (STT_MODEL_REPOS[model as DefaultSttModel] ?? model).toLowerCase(),
    ]),
  );
  const extra = downloadedAudioCpp.filter((id) => {
    const key = id.toLowerCase();
    if (listed.has(key)) return false;
    listed.add(key);
    return true;
  });
  return [...STT_PICKER_MODELS, ...extra];
}

export const DEFAULT_STT_MODEL: DefaultSttModel = "qwen3-asr-0.6b";
const LEGACY_DEFAULT_STT_MODEL = "small";

/** A stored v0 "small" is usually the default. */
export function migrateVoiceSettings(
  persisted: unknown,
  fromVersion: number,
): Record<string, unknown> | undefined {
  const saved = persisted as Record<string, unknown> | undefined;
  if (fromVersion < 1 && saved?.sttModel === LEGACY_DEFAULT_STT_MODEL) {
    return { ...saved, sttModel: DEFAULT_STT_MODEL };
  }
  return saved;
}

export const STT_MODEL_NAMES: Record<DefaultSttModel, string> = {
  tiny: "Whisper Tiny",
  base: "Whisper Base",
  small: "Whisper Small",
  "large-v3-turbo": "Whisper Large v3 Turbo",
  "large-v3": "Whisper Large v3",
  "qwen3-asr-0.6b": "Qwen3-ASR 0.6B",
  "qwen3-asr-1.7b": "Qwen3-ASR 1.7B",
  ...(Object.fromEntries(
    AUDIO_CPP_DICTATION_MODELS.map((model) => [
      model.key,
      "variant" in model
        ? `${audioCppDisplayName(model.id)} (${model.variant})`
        : audioCppDisplayName(model.id),
    ]),
  ) as Record<AudioCppSttKey, string>),
};
// Whisper sizes are f16 GGML; mtmd sizes include the mmproj.
const STT_MODEL_BYTES: Record<DefaultSttModel, number> = {
  tiny: 78e6,
  base: 148e6,
  small: 488e6,
  "large-v3-turbo": 1.6e9,
  "large-v3": 3.1e9,
  "qwen3-asr-0.6b": 1e9,
  "qwen3-asr-1.7b": 2.5e9,
  ...(Object.fromEntries(
    AUDIO_CPP_DICTATION_MODELS.map((model) => [model.key, model.sizeBytes]),
  ) as Record<AudioCppSttKey, number>),
};

export function sttModelName(model: SttModel): string {
  return (
    STT_MODEL_NAMES[model as DefaultSttModel] ??
    (isAudioCppFolderId(model) ? audioCppDisplayName(model) : model)
  );
}

// TinyASR ships one model per language pack; its pinned variant names the allowed languages.
export function tinyasrPackLanguages(model: string): string[] | null {
  const variant = model.includes(":") ? model.slice(model.indexOf(":") + 1) : "";
  const pack = /^tinyasr-([a-z]+(?:-[a-z]+)*)-(?:q4_0|q8_0|f16|f32)$/i.exec(variant)?.[1];
  return pack ? pack.split("-") : null;
}

const TINYASR_LOCALES: Record<string, string> = {
  hi: "hi-IN", mr: "mr-IN", ur: "ur-PK", en: "en-US", ru: "ru-RU",
  uk: "uk-UA", es: "es-ES", fr: "fr-FR", de: "de-DE", it: "it-IT",
  pt: "pt-BR", fa: "fa-IR", ar: "ar-SA", pl: "pl-PL", cs: "cs-CZ",
  sk: "sk-SK", tr: "tr-TR", az: "az-AZ", id: "id-ID", ms: "ms-MY",
  km: "km-KH", uz: "uz-UZ",
};

// TinyASR cannot detect language; Auto, Romanized and unsupported codes all
// fall back to a language the loaded pack actually accepts.
export function tinyasrPackLanguage(
  pack: readonly string[],
  requested = "",
): string {
  const current = requested
    .trim()
    .replaceAll("_", "-")
    .toLowerCase()
    .split("-", 1)[0];
  if (current && pack.includes(current)) return requested;
  const first = pack[0] ?? "en";
  return TINYASR_LOCALES[first] ?? `${first}-${first.toUpperCase()}`;
}

export function sttModelVariant(
  model: SttModel,
  variant: string,
): string | null {
  return variant && (isAudioCppFolderId(model) || /-gguf$/i.test(model))
    ? variant
    : null;
}

export function withSttVariant(model: SttModel, variant: string): string {
  const quant = sttModelVariant(model, variant);
  return quant ? `${model}:${quant}` : model;
}

export function sttShownVariant(
  pinned: string | null,
  loaded: string | null,
  listing: {
    default_variant: string | null;
    variants: readonly { quant: string; downloaded?: boolean }[];
  } | null,
): string | null {
  if (pinned) return pinned;
  if (!listing) return loaded;
  if (loaded) {
    if (listing.variants.some((variant) => variant.quant === loaded)) {
      return loaded;
    }
    const scoped = listing.variants.filter(
      (variant) => variant.downloaded && variant.quant.endsWith(`/${loaded}`),
    );
    if (scoped.length === 1) return scoped[0].quant;
  }
  return (
    listing.variants.find((variant) => variant.downloaded)?.quant ??
    listing.default_variant
  );
}

/** Only an exact quant match marks it missing; offline listings key files differently. */
export function sttListedQuantDownloaded(
  listing: { variants: readonly { quant: string; downloaded?: boolean }[] },
  pinned: string,
): boolean {
  return (
    listing.variants.find((variant) => variant.quant === pinned)?.downloaded !==
    false
  );
}

export function sttModelBytes(model: SttModel): number | undefined {
  return STT_MODEL_BYTES[model as DefaultSttModel];
}

export function sttModelSize(model: SttModel): string {
  const bytes = sttModelBytes(model);
  return bytes ? formatBytes(bytes) : "";
}
