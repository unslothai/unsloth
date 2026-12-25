// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type OpenAIModel = {
  id: string;
  loaded?: boolean;
  // Ids stay bare for OpenAI compat; append `:quant` to pin one.
  quant?: string;
  // Served by a linked instance; an alias of such a model has no "@" in its id.
  linked?: boolean;
};

type ApiOpenAIModelList = {
  data?: {
    id?: unknown;
    loaded?: unknown;
    quant?: unknown;
    task?: unknown;
    audio_workflows?: unknown;
    audio_voices?: unknown;
    audio_family?: unknown;
    linked_instance?: unknown;
  }[];
};

const CHAT_TASKS = new Set(["text-generation"]);

export function aliasModelSuggestions(
  models: OpenAIModel[],
  aliasNames: ReadonlySet<string>,
): { id: string; loaded: boolean }[] {
  const seen = new Set<string>();
  const out: { id: string; loaded: boolean }[] = [];
  for (const model of [...models].sort(
    (a, b) => Number(b.loaded === true) - Number(a.loaded === true),
  )) {
    const id =
      model.quant &&
      !model.id.toLowerCase().endsWith(`:${model.quant.toLowerCase()}`)
        ? `${model.id}:${model.quant}`
        : model.id;
    const key = id.toLowerCase();
    if (seen.has(key) || aliasNames.has(key) || aliasNames.has(model.id.toLowerCase())) {
      continue;
    }
    seen.add(key);
    out.push({ id, loaded: model.loaded === true });
  }
  return out;
}

export type AudioApiTask =
  | "text-to-speech"
  | "automatic-speech-recognition"
  | "audio-to-audio";

export type AudioApiModel = {
  id: string;
  loaded: boolean;
  // text-to-speech also covers music models, which /v1/audio/speech serves too.
  task: AudioApiTask;
  workflows?: string[];
  voices?: string[];
  family?: string;
};

const AUDIO_TASKS = new Set<string>([
  "text-to-speech",
  "automatic-speech-recognition",
  "audio-to-audio",
]);

export function chatModelsFromCatalog(body: unknown): OpenAIModel[] {
  const data = (body as ApiOpenAIModelList | null)?.data;
  if (!Array.isArray(data)) {
    return [];
  }
  return data.flatMap((entry) =>
    typeof entry?.id === "string" &&
    entry.id &&
    (typeof entry.task !== "string" || CHAT_TASKS.has(entry.task))
      ? [
          {
            id: entry.id,
            loaded: entry.loaded === true,
            quant: typeof entry.quant === "string" ? entry.quant : undefined,
            ...(entry.linked_instance ? { linked: true } : {}),
          },
        ]
      : [],
  );
}

export function audioModelsFromCatalog(body: unknown): AudioApiModel[] {
  const data = (body as ApiOpenAIModelList | null)?.data;
  if (!Array.isArray(data)) {
    return [];
  }
  const audio: AudioApiModel[] = [];
  const chatSpeakers: AudioApiModel[] = [];
  for (const entry of data) {
    if (typeof entry?.id !== "string" || !entry.id) continue;
    const chatSpeaker =
      entry.loaded === true &&
      (entry.task == null || entry.task === "text-generation") &&
      Array.isArray(entry.audio_workflows) &&
      entry.audio_workflows.includes("speak");
    const task = chatSpeaker ? "text-to-speech" : entry.task;
    if (typeof task !== "string" || !AUDIO_TASKS.has(task)) continue;
    const model: AudioApiModel = {
      id: entry.id,
      loaded: entry.loaded === true,
      task: task as AudioApiTask,
    };
    if (Array.isArray(entry.audio_workflows)) {
      model.workflows = entry.audio_workflows.filter(
        (item): item is string => typeof item === "string",
      );
    }
    if (Array.isArray(entry.audio_voices)) {
      model.voices = entry.audio_voices.filter(
        (item): item is string => typeof item === "string" && item !== "",
      );
    }
    if (typeof entry.audio_family === "string" && entry.audio_family) {
      model.family = entry.audio_family;
    }
    (chatSpeaker ? chatSpeakers : audio).push(model);
  }
  return [...audio, ...chatSpeakers];
}

/** Quant pins mirror GGUF_QUANT_RE in studio/backend/utils/gguf_names.py. */
export function speechModelKey(model: string | null | undefined): string {
  return (model ?? "")
    .trim()
    .replace(/\/+$/, "")
    .replace(/:(?:ud-)?(?:(?:(?:mx|nv)fp|[ip]?t?q)\d[\w-]*|bf16|f16|f32)$/i, "")
    .toLowerCase();
}

export function builtinVoiceFor(
  voices: Readonly<Record<string, string>> | undefined,
  model: string | null | undefined,
): string {
  return voices?.[speechModelKey(model)] ?? "";
}

export function builtinVoiceTarget(
  models: readonly AudioApiModel[],
  lastModel: string,
): { model: string | null; voices: string[]; family: string | null } {
  const speaking = loadedSpeechModelId([...models], false);
  const info = models.find((model) => model.id === speaking);
  return {
    model: speaking ?? (lastModel || null),
    voices: info?.voices ?? [],
    family: info?.family ?? null,
  };
}

export function studioVoiceValue(savedVoiceId: string, builtinVoice: string): string {
  if (savedVoiceId) return `saved:${savedVoiceId}`;
  return builtinVoice ? `builtin:${builtinVoice}` : "model";
}

export function applyStudioVoicePick(
  value: string,
  target: { model: string | null; family: string | null },
  store: {
    setTtsStudioVoiceId: (value: string) => void;
    setTtsStudioBuiltinVoice: (model: string, voice: string, family?: string | null) => void;
  },
): void {
  if (value.startsWith("saved:")) {
    store.setTtsStudioVoiceId(value.slice("saved:".length));
    return;
  }
  store.setTtsStudioVoiceId("");
  if (!target.model) return;
  const voice = value.startsWith("builtin:") ? value.slice("builtin:".length) : "";
  store.setTtsStudioBuiltinVoice(target.model, voice, target.family);
}

/** A loaded TTS model that can "speak"; a saved voice prefers one that can "clone", which the
 *  server runs as a clone. */
export function loadedSpeechModelId(
  models: AudioApiModel[],
  wantsClone = false,
): string | null {
  const loaded = models.filter((m) => m.loaded && m.task === "text-to-speech");
  const cloner = wantsClone
    ? loaded.find((m) => m.workflows?.includes("clone"))
    : undefined;
  const speaker = loaded.find((m) => m.workflows?.includes("speak"));
  return (cloner ?? speaker)?.id ?? null;
}

const AUDIO_CATALOG_RETRY_MS = 15000;
const AUDIO_CATALOG_IDLE_MS = 60000;

// Polls because downloads, loads and idle unloads move no store state; slower once one is resident.
export function watchAudioModels(
  list: () => Promise<AudioApiModel[]>,
  onModels: (models: AudioApiModel[]) => void,
): () => void {
  let stopped = false;
  let timer: ReturnType<typeof setTimeout> | null = null;
  const update = () => {
    list()
      .then(
        (models) => {
          if (!stopped) onModels(models);
          return models.some((m) => m.loaded);
        },
        () => false,
      )
      .then((resident) => {
        if (stopped) return;
        timer = setTimeout(
          update,
          resident ? AUDIO_CATALOG_IDLE_MS : AUDIO_CATALOG_RETRY_MS,
        );
      });
  };
  update();
  return () => {
    stopped = true;
    if (timer !== null) clearTimeout(timer);
  };
}
