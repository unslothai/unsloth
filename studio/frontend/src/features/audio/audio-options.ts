// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** What a model can call its ready-made voice, the name that Studio shows first. */
export const VOICE_OPTION_NAMES = ["voice", "voice_id", "speaker"] as const;

export type AudioOptionType = "bool" | "int" | "float" | "string" | "enum";
export type AudioOptionValue = boolean | number | string;
export type AudioOptionValues = Record<string, AudioOptionValue>;

export interface AudioVoiceFacts {
  id: string;
  name: string;
  gender?: string | null;
  language?: string | null;
}

export interface AudioOptionSpec {
  name: string;
  type: AudioOptionType;
  description?: string | null;
  default?: AudioOptionValue | null;
  min?: number | null;
  max?: number | null;
  values?: readonly string[] | null;
  voices?: readonly AudioVoiceFacts[] | null;
  required?: boolean | null;
}

const OPTION_TYPES: ReadonlySet<string> = new Set([
  "bool",
  "int",
  "float",
  "string",
  "enum",
]);

const finite = (value: unknown): number | null =>
  typeof value === "number" && Number.isFinite(value) ? value : null;

const isVoiceFacts = (value: unknown): value is AudioVoiceFacts => {
  const { id, name } = (value ?? {}) as Partial<AudioVoiceFacts>;
  return typeof id === "string" && typeof name === "string" && name !== "";
};

export function parseAudioOptions(raw: unknown): AudioOptionSpec[] {
  if (!Array.isArray(raw)) return [];
  const specs: AudioOptionSpec[] = [];
  const seen = new Set<string>();
  for (const entry of raw) {
    if (!entry || typeof entry !== "object") continue;
    const item = entry as Record<string, unknown>;
    const name = typeof item.name === "string" ? item.name.trim() : "";
    const type = typeof item.type === "string" ? item.type : "";
    if (!name || !OPTION_TYPES.has(type) || seen.has(name)) continue;
    const values = Array.isArray(item.values)
      ? item.values.filter((value): value is string => typeof value === "string")
      : null;
    if (type === "enum" && !values?.length) continue;
    seen.add(name);
    const spec: AudioOptionSpec = {
      name,
      type: type as AudioOptionType,
      description: typeof item.description === "string" ? item.description : null,
      min: finite(item.min),
      max: finite(item.max),
      values,
      required: item.required === true,
    };
    if (Array.isArray(item.voices)) spec.voices = item.voices.filter(isVoiceFacts);
    spec.default = coerceAudioOptionValue(spec, item.default) ?? null;
    specs.push(spec);
  }
  return specs;
}

/** A workflow's own option list wins over the primary `audio_options`. */
export function audioOptionSpecsFor(
  status:
    | {
        audio_options?: unknown;
        audio_options_by_workflow?: Record<string, unknown> | null;
      }
    | null
    | undefined,
  workflow: string,
): AudioOptionSpec[] {
  return parseAudioOptions(
    status?.audio_options_by_workflow?.[workflow] ?? status?.audio_options,
  );
}

const EVERYDAY_OPTIONS: ReadonlySet<string> = new Set([
  "speed",
  "speaking_rate",
  "variation",
  "emotion",
  "exaggeration",
  "bpm",
  "keyscale",
  "timesignature",
  "duration",
  "duration_sec",
  "temperature",
  "num_inference_steps",
  "guidance_scale",
  "negative_prompt",
  "seed",
]);

export function splitAudioOptions(specs: readonly AudioOptionSpec[]): {
  everyday: AudioOptionSpec[];
  advanced: AudioOptionSpec[];
} {
  const first = (spec: AudioOptionSpec) =>
    spec.required === true ||
    EVERYDAY_OPTIONS.has(spec.name.split(".").pop() ?? spec.name);
  if (!specs.some(first)) return { everyday: [...specs], advanced: [] };
  return {
    everyday: specs.filter(first),
    advanced: specs.filter((spec) => !first(spec)),
  };
}

/** Without a default a slider rests at the minimum and looks set, so such an option gets a number box. */
export function audioOptionUsesSlider(spec: AudioOptionSpec): boolean {
  return (
    (spec.type === "int" || spec.type === "float") &&
    spec.min != null &&
    spec.max != null &&
    spec.max > spec.min &&
    spec.default != null
  );
}

export function coerceAudioOptionValue(
  spec: AudioOptionSpec,
  value: unknown,
): AudioOptionValue | undefined {
  switch (spec.type) {
    case "bool":
      return typeof value === "boolean" ? value : undefined;
    case "int":
    case "float": {
      const number =
        typeof value === "string" && value.trim() !== "" ? Number(value) : value;
      if (typeof number !== "number" || !Number.isFinite(number)) return undefined;
      let clamped = number;
      if (spec.min != null) clamped = Math.max(spec.min, clamped);
      if (spec.max != null) clamped = Math.min(spec.max, clamped);
      return spec.type === "int" ? Math.round(clamped) : clamped;
    }
    case "enum":
      return typeof value === "string" && spec.values?.includes(value) ? value : undefined;
    case "string":
      return typeof value === "string" ? value : undefined;
  }
}

export function audioOptionDisplayValue(
  spec: AudioOptionSpec,
  values: AudioOptionValues,
): AudioOptionValue | undefined {
  const stored = coerceAudioOptionValue(spec, values[spec.name]);
  if (stored !== undefined) return stored;
  return spec.default ?? undefined;
}

/** The server fills unset options with the shown defaults. */
export function audioOptionsForRequest(
  specs: readonly AudioOptionSpec[],
  values: AudioOptionValues,
): AudioOptionValues {
  const request: AudioOptionValues = {};
  for (const spec of specs) {
    const value = coerceAudioOptionValue(spec, values[spec.name]);
    if (value === undefined) continue;
    if (spec.type === "string" && value === "") continue;
    request[spec.name] = value;
  }
  return request;
}

export function missingRequiredAudioOptions(
  specs: readonly AudioOptionSpec[],
  values: AudioOptionValues,
): AudioOptionSpec[] {
  return specs.filter((spec) => {
    if (!spec.required) return false;
    const value = audioOptionDisplayValue(spec, values);
    return value === undefined || value === "";
  });
}

const SAID_SIMPLY: Record<string, string> = {
  num_inference_steps: "Steps",
  guidance_scale: "Guidance",
  negative_prompt: "Keep out",
};

export function audioOptionLabel(name: string): string {
  const leaf = name.split(".").pop() ?? name;
  if (SAID_SIMPLY[leaf]) return SAID_SIMPLY[leaf];
  const words = leaf.replace(/[_-]+/g, " ").trim();
  return words ? words[0].toUpperCase() + words.slice(1) : name;
}

export function ignoredOptionsWarning(
  names: readonly string[],
  modelLabel: string,
): string | null {
  const labels = names.map(audioOptionLabel);
  if (labels.length === 0) return null;
  const list =
    labels.length === 1
      ? labels[0]
      : `${labels.slice(0, -1).join(", ")} or ${labels[labels.length - 1]}`;
  return `${modelLabel} doesn't take ${list}, so ${labels.length === 1 ? "it wasn't" : "they weren't"} sent.`;
}

// Kokoro voice id prefixes are language and gender (hexgrad/Kokoro-82M VOICES.md).
const KOKORO_LANGUAGES: Record<string, string> = {
  a: "American English",
  b: "British English",
  e: "Spanish",
  f: "French",
  h: "Hindi",
  i: "Italian",
  j: "Japanese",
  p: "Brazilian Portuguese",
  z: "Mandarin Chinese",
};

const POCKET_WOMEN = new Set(
  "alba anna azelma caro_davy cosette eponine estelle eve fantine jane lola mary vera".split(" "),
);
const POCKET_MEN = new Set(
  "bill_boerst charles george giovanni javert jean juergen marius michael paul peter_yearsley rafael stuart_bell".split(
    " ",
  ),
);

const MING_VOICES: Record<string, string> = {
  Emma: "female",
  Charlotte: "female",
  James: "male",
  George: "male",
};

function titleWords(text: string): string {
  return text
    .split(/[_\s-]+/)
    .filter(Boolean)
    .map((word) => word[0].toUpperCase() + word.slice(1))
    .join(" ");
}

export function audioVoiceLabel(voice: string, family?: string | null): string {
  if (family === "kokoro_tts") {
    const match = /^([a-z])([fm])_([a-z0-9_]+)$/.exec(voice);
    const language = match ? KOKORO_LANGUAGES[match[1]] : undefined;
    if (match && language) {
      return `${titleWords(match[3])} (${language}, ${match[2] === "f" ? "female" : "male"})`;
    }
  }
  if (family === "ming3_tts") {
    const [from, who] = voice.split("_");
    if (who && MING_VOICES[who])
      return `${who} (${from === "UK" ? "British" : "American"}, ${MING_VOICES[who]})`;
  }
  const name = /^[a-z0-9]+(?:[_-][a-z0-9]+)*$/.test(voice) ? titleWords(voice) : voice;
  if (family === "pocket_tts" && (POCKET_WOMEN.has(voice) || POCKET_MEN.has(voice)))
    return `${name} (${POCKET_WOMEN.has(voice) ? "female" : "male"})`;
  return name;
}

export function optionVoiceLabel(
  spec: AudioOptionSpec | undefined,
  voice: string,
  family?: string | null,
): string {
  const facts = spec?.voices?.find(({ id }) => id === voice);
  if (!facts) return audioVoiceLabel(voice, family);
  const about = [facts.language, facts.gender].filter(Boolean).join(", ");
  return about ? `${facts.name} (${about})` : facts.name;
}

export function audioOptionFloatStep(min: number, max: number): number {
  const span = max - min;
  if (!(span > 0)) return 0.01;
  const raw = span / 100;
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const normalized = raw / magnitude;
  const nice = normalized <= 1 ? 1 : normalized <= 2 ? 2 : normalized <= 5 ? 5 : 10;
  return nice * magnitude;
}

export const AUDIO_OPTIONS_STORAGE_KEY = "unsloth_audio_model_options";

type StoredAudioOptions = Record<string, AudioOptionValues>;

const storageKey = (modelId: string) => modelId.trim().replace(/\/+$/, "").toLowerCase();

function readAll(): StoredAudioOptions {
  try {
    const raw = globalThis.localStorage?.getItem(AUDIO_OPTIONS_STORAGE_KEY);
    const parsed: unknown = raw ? JSON.parse(raw) : null;
    return parsed && typeof parsed === "object" && !Array.isArray(parsed)
      ? (parsed as StoredAudioOptions)
      : {};
  } catch {
    return {};
  }
}

/** Saved values are unvalidated, schema can change; read via helpers above. */
export function readAudioOptionValues(modelId: string | null | undefined): AudioOptionValues {
  if (!modelId?.trim()) return {};
  const entry = readAll()[storageKey(modelId)];
  if (!entry || typeof entry !== "object" || Array.isArray(entry)) return {};
  const values: AudioOptionValues = {};
  for (const [name, value] of Object.entries(entry)) {
    if (["boolean", "number", "string"].includes(typeof value)) {
      values[name] = value as AudioOptionValue;
    }
  }
  return values;
}

export function saveAudioOptionValues(
  modelId: string | null | undefined,
  values: AudioOptionValues,
): void {
  if (!modelId?.trim()) return;
  try {
    const all = readAll();
    const key = storageKey(modelId);
    if (Object.keys(values).length === 0) delete all[key];
    else all[key] = values;
    globalThis.localStorage?.setItem(AUDIO_OPTIONS_STORAGE_KEY, JSON.stringify(all));
  } catch {
    // Storage is best effort.
  }
}
