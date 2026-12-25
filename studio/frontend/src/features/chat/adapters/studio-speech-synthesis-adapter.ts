// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { takeReadSelection } from "../voice/read-aloud-selection";
import { TTS_MAX_TOKENS } from "@/features/audio/audio-workspace-constants";
import { authFetch } from "@/features/auth";
import { useVoiceSettingsStore } from "@/features/settings/stores/voice-settings-store";
import { formatApiErrorBody } from "@/lib/format-fastapi-error";
import { PADDED_REPLY_HEADER, readPaddedReply } from "@/lib/padded-reply";
import { toast } from "@/lib/toast";
import type { SpeechSynthesisAdapter } from "@assistant-ui/react";
import {
  audioModelsFromCatalog,
  builtinVoiceFor,
  loadedSpeechModelId,
} from "../../settings/api/openai-model-catalog";
import { encryptProviderApiKey } from "../api/providers-api";
import { getExternalProviderApiKey } from "../external-providers";
import { stripSearchImageTokens } from "../search-images/search-images";
import { useExternalProvidersStore } from "../stores/external-providers-store";
import { markdownToSpeechText } from "../utils/speech-text";
import { splitIntoSentences } from "../voice/speech-text";
import { canProbeLinuxVoice, linuxVoiceAvailable, speakLinuxVoice } from "../voice/linux-system-voice";
import { ensureSpeechModel, SpeechModelNotLoadedError } from "../voice/speech-model-loader";
import { type SpeechVoiceOverride, routeSpeech, speechIsAutomatic } from "../voice/speech-routing";
import { planTtsChunk } from "../voice/tts-chunk-plan";
import { currentEarlyReadFeed, runEarlyReadAudio } from "../voice/early-read-aloud";

/** "default" resolves to the platform's default voice; undefined lets the browser pick. */
export function findTtsVoice(
  voiceURI: string,
  lang?: string,
): SpeechSynthesisVoice | undefined {
  if (typeof window === "undefined" || !window.speechSynthesis) {
    return undefined;
  }
  if (!voiceURI) return undefined;
  const voices = window.speechSynthesis.getVoices();
  if (voiceURI === "default") return defaultDeviceVoice(voices, lang);
  return voices.find((voice) => voice.voiceURI === voiceURI);
}

// macOS novelty and legacy Eloquence voices that sound robotic and flood the picker.
const LOW_QUALITY_VOICE_NAMES = new Set([
  "albert",
  "bad news",
  "bahh",
  "bells",
  "boing",
  "bubbles",
  "cellos",
  "deranged",
  "eddy",
  "flo",
  "fred",
  "good news",
  "grandma",
  "grandpa",
  "hysterical",
  "jester",
  "junior",
  "kathy",
  "organ",
  "princess",
  "ralph",
  "reed",
  "rocko",
  "sandy",
  "shelley",
  "superstar",
  "trinoids",
  "whisper",
  "wobble",
  "zarvox",
]);

function voiceBaseName(voice: SpeechSynthesisVoice): string {
  const name = voice.name.split("(")[0]?.trim().toLowerCase() ?? "";
  return name;
}

// Tie-breaker when the name has no quality hint, so basic voices are not just alphabetical.
const PREFERRED_VOICE_NAMES = [
  "samantha",
  "alex",
  "ava",
  "allison",
  "susan",
  "tom",
  "daniel",
  "serena",
  "karen",
  "moira",
  "tessa",
  "fiona",
];

function voiceQualityScore(voice: SpeechSynthesisVoice): number {
  const name = voice.name.toLowerCase();
  let score = 0;
  if (name.includes("premium")) score += 100;
  if (name.includes("siri")) score += 90;
  if (name.includes("enhanced")) score += 80;
  if (name.includes("natural") || name.includes("neural")) score += 70;
  if (name.includes("google")) score += 40;
  if (name.includes("microsoft")) score += 30;
  return score;
}

function voiceLocaleScore(voice: SpeechSynthesisVoice): number {
  const navLang =
    typeof navigator !== "undefined" && navigator.language
      ? navigator.language.toLowerCase()
      : "en-us";
  const lang = voice.lang.toLowerCase().replace("_", "-");
  if (lang === navLang) return 2;
  if (langBase(lang) === langBase(navLang)) return 1;
  return 0;
}

function voicePreferredRank(voice: SpeechSynthesisVoice): number {
  const index = PREFERRED_VOICE_NAMES.indexOf(voiceBaseName(voice));
  return index === -1 ? 0 : PREFERRED_VOICE_NAMES.length - index;
}

function langBase(tag: string): string {
  return tag.toLowerCase().split(/[-_]/)[0] ?? "";
}

const MAX_CURATED_VOICES = 20;

export function curateSystemVoices(
  voices: SpeechSynthesisVoice[],
  selectedVoiceURI?: string,
  dictationLanguage = useVoiceSettingsStore.getState().dictationLanguage,
): SpeechSynthesisVoice[] {
  const wantedLangs = new Set<string>(["en"]);
  if (typeof navigator !== "undefined" && navigator.language) {
    wantedLangs.add(langBase(navigator.language));
  }
  if (dictationLanguage && dictationLanguage !== "auto") {
    wantedLangs.add(langBase(dictationLanguage));
  }

  // WebKit and Linux report empty or duplicate voiceURIs, which break Radix Select.
  const seenVoiceURIs = new Set<string>();
  const kept = voices.filter((voice) => {
    if (!voice.voiceURI || seenVoiceURIs.has(voice.voiceURI)) return false;
    seenVoiceURIs.add(voice.voiceURI);
    if (LOW_QUALITY_VOICE_NAMES.has(voiceBaseName(voice))) return false;
    return wantedLangs.has(langBase(voice.lang));
  });

  kept.sort((a, b) => {
    const quality = voiceQualityScore(b) - voiceQualityScore(a);
    if (quality !== 0) return quality;
    const locale = voiceLocaleScore(b) - voiceLocaleScore(a);
    if (locale !== 0) return locale;
    const preferred = voicePreferredRank(b) - voicePreferredRank(a);
    if (preferred !== 0) return preferred;
    const byDefault = Number(b.default) - Number(a.default);
    if (byDefault !== 0) return byDefault;
    return a.name.localeCompare(b.name);
  });

  // macOS lists some voices twice (compact + enhanced) under one name; keep one per name/language.
  const keyOf = (voice: SpeechSynthesisVoice) =>
    `${voiceBaseName(voice)}|${voice.lang.toLowerCase()}`;
  const winners = new Map<string, string>();
  for (const voice of kept) {
    const key = keyOf(voice);
    if (!winners.has(key)) winners.set(key, voice.voiceURI);
    if (voice.voiceURI === selectedVoiceURI) winners.set(key, voice.voiceURI);
  }
  const deduped = kept.filter(
    (voice) => winners.get(keyOf(voice)) === voice.voiceURI,
  );

  const curated = deduped.slice(0, MAX_CURATED_VOICES);
  if (
    selectedVoiceURI &&
    selectedVoiceURI !== "default" &&
    !curated.some((voice) => voice.voiceURI === selectedVoiceURI)
  ) {
    const selected = voices.find(
      (voice) => voice.voiceURI === selectedVoiceURI,
    );
    if (selected) curated.push(selected);
  }
  return curated;
}

/** The macOS browser default is often a robotic legacy voice; use the top curated one. */
function defaultTtsVoice(): SpeechSynthesisVoice | undefined {
  if (typeof window === "undefined" || !window.speechSynthesis) {
    return undefined;
  }
  const voices = window.speechSynthesis.getVoices();
  return (
    curateSystemVoices(voices)[0] ??
    voices.find((voice) => voice.default) ??
    voices[0]
  );
}

export function findVoiceForLanguage(
  lang: string,
  voices: readonly SpeechSynthesisVoice[] = typeof window !== "undefined" &&
  window.speechSynthesis
    ? window.speechSynthesis.getVoices()
    : [],
): SpeechSynthesisVoice | undefined {
  const wanted = lang.toLowerCase().replace("_", "-");
  const tagOf = (voice: SpeechSynthesisVoice) =>
    voice.lang.toLowerCase().replace("_", "-");
  const score = (voice: SpeechSynthesisVoice) =>
    (tagOf(voice) === wanted ? 1000 : 0) +
    voiceQualityScore(voice) +
    (LOW_QUALITY_VOICE_NAMES.has(voiceBaseName(voice)) ? -500 : 0);
  return voices
    .filter((voice) => langBase(tagOf(voice)) === langBase(wanted))
    .sort((a, b) => score(b) - score(a))[0];
}

// Chrome on Linux flags a voice of another language (Google Deutsch) as the default.
function defaultDeviceVoice(
  voices: readonly SpeechSynthesisVoice[],
  lang?: string,
): SpeechSynthesisVoice | undefined {
  const platform = voices.find((voice) => voice.default);
  const wanted = lang
    ? [lang]
    : navigator.languages?.length
      ? navigator.languages
      : [navigator.language];
  for (const tag of wanted) {
    if (platform && langBase(tag) === langBase(platform.lang)) return platform;
    const voice = findVoiceForLanguage(tag, voices);
    if (voice) return voice;
  }
  return platform;
}

export function createConfiguredUtterance(
  text: string,
  lang?: string,
  override?: SpeechVoiceOverride | null,
): SpeechSynthesisUtterance {
  const { ttsVoiceURI, ttsRate, ttsPitch, ttsVolume } =
    useVoiceSettingsStore.getState();
  const utterance = new SpeechSynthesisUtterance(text);
  const picked =
    (override?.systemVoiceURI ? findTtsVoice(override.systemVoiceURI, lang) : undefined) ??
    findTtsVoice(ttsVoiceURI, lang) ??
    defaultTtsVoice();
  // A voice reads another language's text with its own sounds, or not at all.
  const voice =
    lang && (!picked || langBase(picked.lang) !== langBase(lang))
      ? findVoiceForLanguage(lang)
      : picked;
  if (voice) {
    utterance.voice = voice;
    utterance.lang = voice.lang;
  } else if (lang) {
    // No voice of that language is listed (yet): the tag lets the browser choose one.
    utterance.lang = lang;
  }
  utterance.rate = override?.rate ?? ttsRate;
  utterance.pitch = override?.pitch ?? ttsPitch;
  utterance.volume = ttsVolume;
  return utterance;
}

/** Named because an unnamed request reaches the active (chat) model; null leaves it unnamed.
 *  Lists loaded models only: /v1/models rescans every downloaded model once its cache expires. */
async function resolveReadAloudModel(
  wantsClone: boolean,
  signal?: AbortSignal,
): Promise<string | null> {
  try {
    const res = await authFetch("/api/inference/loaded-models", { signal });
    if (!res.ok) return null;
    return loadedSpeechModelId(
      audioModelsFromCatalog(await res.json()),
      wantsClone,
    );
  } catch (error) {
    if (signal?.aborted) throw error;
    return null;
  }
}

function isLocalModelPath(path: string): boolean {
  return /^(?:[/~]|[A-Za-z]:[\\/]|\\\\)/.test(path);
}

async function soleLoadedSpeechModelId(signal?: AbortSignal): Promise<string | null> {
  try {
    const res = await authFetch("/api/inference/loaded-models", { signal });
    if (!res.ok) return null;
    const speakers = audioModelsFromCatalog(await res.json()).filter(
      (m) => m.loaded && m.task === "text-to-speech" && m.workflows?.includes("speak"),
    );
    return speakers.length === 1 ? speakers[0].id : null;
  } catch (error) {
    if (signal?.aborted) throw error;
    return null;
  }
}

const NO_SPEECH_MODEL =
  /speech model (is loaded|for read aloud is no longer loaded)/i;

function readAloudError(
  detail: string,
  model: string | null,
  voiceId: string,
  characterVoice = false,
): Error {
  if (/no model loaded|not an audio model/i.test(detail)) {
    return new Error(
      "No Unsloth speech model is loaded. Open Audio › Text to Speech and load one, then try again.",
    );
  }
  // The named model was unloaded after the listing (an image or video load, or idle unload).
  if (model && /downloaded but not loaded|is not loaded/i.test(detail)) {
    return new Error(
      "The Unsloth speech model for read aloud is no longer loaded. Load it again in Audio › Text to Speech.",
    );
  }
  // Only this 404 is about the voice; another one (a model hidden from the account) must not
  // drop the user's choice.
  if (voiceId && /saved voice no longer exists/i.test(detail)) {
    // A character's own voice is fixed in its editor; the Settings choice stays.
    if (characterVoice) {
      return new Error("This character's saved voice no longer exists. Pick another one in the character's Voice section.");
    }
    useVoiceSettingsStore.getState().setTtsStudioVoiceId("");
    return new Error(
      "The saved voice for read aloud no longer exists. Read aloud now uses the model's own voice, or the speaker picked for it in Settings → Voice.",
    );
  }
  if (voiceId && /can clone a voice/i.test(detail)) {
    return new Error(
      "The loaded model can't use saved voices. Load a voice-cloning model in Audio › Text to Speech, or choose Model's own voice in Settings → Voice.",
    );
  }
  return new Error(detail);
}

async function postSpeech(
  text: string,
  target: { model?: string; voice_id?: string; voice?: string },
  signal?: AbortSignal,
): Promise<Response> {
  const reply = await authFetch("/api/inference/audio/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json", ...PADDED_REPLY_HEADER },
    body: JSON.stringify({
      messages: [{ role: "user", content: text }],
      stream: false,
      // Read-aloud is not a Speak run; keep it out of Speak's history.
      persist: false,
      max_tokens: TTS_MAX_TOKENS,
      ...target,
    }),
    signal,
  });
  return readPaddedReply(reply);
}

async function speechClip(response: Response): Promise<string> {
  const data = (await response.json()) as {
    audio?: { data?: string };
    choices?: { finish_reason?: string }[];
  };
  if (!data.audio?.data) {
    throw new Error("The TTS model returned no audio.");
  }
  if (data.choices?.[0]?.finish_reason === "length") {
    toast.warning(
      "Read aloud stopped at the speech model's length limit before the end of the reply.",
    );
  }
  return data.audio.data;
}

export async function requestReplySpeech(
  text: string,
  model: string,
  signal: AbortSignal,
): Promise<string> {
  const voice = builtinVoiceFor(useVoiceSettingsStore.getState().ttsStudioBuiltinVoices, model);
  const response = await postSpeech(text, { model, ...(voice ? { voice } : {}) }, signal);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return speechClip(response);
}

export async function generateStudioTtsAudio(
  text: string,
  signal?: AbortSignal,
  voiceId?: string,
  speechModel?: { path: string; variant?: string; automatic: boolean },
  expectedLoadedModel?: string,
): Promise<string> {
  const ttsStudioVoiceId = voiceId || useVoiceSettingsStore.getState().ttsStudioVoiceId;
  const model = speechModel
    ? await ensureSpeechModel(speechModel.path, speechModel.variant, { automatic: speechModel.automatic, signal })
    : await resolveReadAloudModel(Boolean(ttsStudioVoiceId), signal);
  if (expectedLoadedModel && model !== expectedLoadedModel) {
    throw new Error("The speech model changed during early read aloud; load it again before the next reply.");
  }
  // Read after the load: a voice picked meanwhile applies.
  const settings = useVoiceSettingsStore.getState();
  if (model && !speechModel && model !== settings.ttsStudioLastModel) {
    settings.setTtsStudioLastModel(model);
  }
  let builtinVoice = "";
  if (!ttsStudioVoiceId && !(!voiceId && settings.ttsStudioVoiceId)) {
    const voices = settings.ttsStudioBuiltinVoices;
    builtinVoice = builtinVoiceFor(
      voices,
      speechModel ? speechModel.path : model || settings.ttsStudioLastModel,
    );
    // A character may name its model by a local load path; speakers are keyed by the public id,
    // which is only known for sure when one speech model is loaded.
    if (
      !builtinVoice &&
      speechModel &&
      isLocalModelPath(speechModel.path) &&
      Object.keys(voices).length > 0
    ) {
      builtinVoice = builtinVoiceFor(voices, await soleLoadedSpeechModelId(signal));
    }
  }
  const response = await postSpeech(
    text,
    {
      ...(model ? { model } : {}),
      ...(ttsStudioVoiceId ? { voice_id: ttsStudioVoiceId } : {}),
      ...(builtinVoice ? { voice: builtinVoice } : {}),
    },
    signal,
  );
  if (!response.ok) {
    // Some refusals nest the message ({detail: {error: {message}}}), so read it like other routes.
    const body: unknown = await response.json().catch(() => null);
    throw readAloudError(
      formatApiErrorBody(body) ?? `HTTP ${response.status}`,
      model,
      ttsStudioVoiceId,
      Boolean(voiceId),
    );
  }
  return `data:audio/wav;base64,${await speechClip(response)}`;
}

type CustomTtsOverride = Pick<SpeechVoiceOverride, "providerId" | "providerModel" | "providerInstructions">;

export function customTtsTarget(
  override: CustomTtsOverride | null | undefined,
  settings: { ttsProviderId: string; ttsProviderModel: string },
): { providerId: string; model: string } {
  const providerId = override?.providerId?.trim() || settings.ttsProviderId;
  const settingsModel =
    providerId === settings.ttsProviderId ? settings.ttsProviderModel : "";
  return {
    providerId,
    model: (override?.providerModel?.trim() || settingsModel).trim(),
  };
}

export async function generateCustomTtsAudio(
  text: string,
  signal?: AbortSignal,
  voiceName?: string,
  override?: CustomTtsOverride | null,
): Promise<string> {
  const providersState = useExternalProvidersStore.getState();
  if (!providersState.connectionsEnabled) {
    throw new Error(
      "Model providers are turned off. Turn on Enable model providers in Settings → Model providers to use a custom TTS endpoint.",
    );
  }
  const settings = useVoiceSettingsStore.getState();
  const { providerId: ttsProviderId, model } = customTtsTarget(override, settings);
  const ownConnection = ttsProviderId !== settings.ttsProviderId;
  // The Settings voice belongs to the Settings connection and model; another model may not take it.
  const inheritsVoice = !ownConnection && model === settings.ttsProviderModel.trim();
  const voice =
    voiceName?.trim() ||
    (inheritsVoice ? settings.ttsProviderVoice.trim() : "") ||
    "alloy";
  const instructions = override?.providerInstructions?.trim();
  if (!ttsProviderId || !model) {
    throw new Error(
      override?.providerId
        ? "This character's provider has no speech model. Pick one in the character's Voice section."
        : "Custom TTS is not configured. Pick a provider and model in Settings → Voice.",
    );
  }
  // A failed key migration leaves a legacy key; send it like chat and STT, or this is unauthenticated.
  const provider = providersState.providers.find(
    (candidate) => candidate.id === ttsProviderId,
  );
  if (!provider) {
    if (!ownConnection) useVoiceSettingsStore.getState().setTtsProviderId("");
    throw new Error(
      ownConnection
        ? "This character's provider no longer exists. Pick another in the character's Voice section."
        : "The custom TTS provider no longer exists. Pick another provider in Settings → Voice.",
    );
  }
  const legacyApiKey = provider.hasApiKey
    ? ""
    : getExternalProviderApiKey(ttsProviderId).trim();
  const encryptedApiKey = legacyApiKey
    ? await encryptProviderApiKey(legacyApiKey)
    : "";

  // Both encryption and auth refresh yield; re-check before each request so a policy change
  // cannot release text or a retained key.
  const assertConnectionSnapshot = () => {
    const currentProvidersState = useExternalProvidersStore.getState();
    if (!currentProvidersState.connectionsEnabled) {
      throw new Error(
        "Model providers are turned off. Turn on Enable model providers in Settings → Model providers to use a custom TTS endpoint.",
      );
    }
    const currentProvider = currentProvidersState.providers.find(
      (candidate) => candidate.id === ttsProviderId,
    );
    if (!currentProvider) {
      if (!ownConnection) useVoiceSettingsStore.getState().setTtsProviderId("");
      throw new Error(
        "The custom TTS provider no longer exists. Pick another provider in Settings → Voice.",
      );
    }
    if (
      currentProvider.baseUrl !== provider.baseUrl ||
      currentProvider.providerType !== provider.providerType ||
      currentProvider.backendProviderType !== provider.backendProviderType ||
      currentProvider.hasApiKey !== provider.hasApiKey ||
      currentProvider.updatedAt !== provider.updatedAt
    ) {
      throw new Error(
        "The custom TTS provider changed while the request was starting. Try again.",
      );
    }
  };
  assertConnectionSnapshot();
  const response = await authFetch(
    "/api/inference/audio/speech",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        input: text,
        provider_id: ttsProviderId,
        provider_base_url: provider.baseUrl,
        model,
        voice,
        ...(instructions ? { instructions } : {}),
        ...(encryptedApiKey ? { encrypted_api_key: encryptedApiKey } : {}),
      }),
      signal,
    },
    { beforeRetry: assertConnectionSnapshot },
  );
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(formatApiErrorBody(body) ?? `HTTP ${response.status}`);
  }
  const bytes = await response.arrayBuffer();
  const contentType =
    response.headers.get("content-type")?.split(";")[0]?.trim() || "audio/wav";
  return URL.createObjectURL(new Blob([bytes], { type: contentType }));
}

export function releaseTtsAudioUrl(url: string): void {
  if (url.startsWith("blob:")) URL.revokeObjectURL(url);
}

/** Read-aloud chunks: one sentence first for a fast start, then sentences merged to a budget. */
export function readAloudChunks(text: string): string[] {
  const pending = splitIntoSentences(text);
  const chunks: string[] = [];
  while (pending.length > 0) {
    const take = Math.max(
      1,
      planTtsChunk({
        pending,
        first: chunks.length === 0,
        final: true,
        playing: false,
        waitedMs: 0,
      }),
    );
    chunks.push(pending.splice(0, take).join(" "));
  }
  return chunks;
}

function speakWithBackendAudio(
  generate: (text: string, signal?: AbortSignal) => Promise<string>,
  text: string,
  handleEnd: (
    reason: "finished" | "error" | "cancelled",
    error?: unknown,
    unplayed?: string,
  ) => void,
  markRunning: () => void,
  rateOverride?: number,
): { cancel: () => void } {
  const { ttsVolume } = useVoiceSettingsStore.getState();
  const ttsRate = rateOverride ?? useVoiceSettingsStore.getState().ttsRate;
  const controller = new AbortController();
  const chunks = readAloudChunks(text);
  let audio: HTMLAudioElement | null = null;
  let audioUrl: string | null = null;
  let next: Promise<string> | null = null;
  let cancelled = false;

  const cleanup = () => {
    if (audio) {
      audio.pause();
      audio.removeAttribute("src");
      audio = null;
    }
    if (audioUrl) {
      releaseTtsAudioUrl(audioUrl);
      audioUrl = null;
    }
  };

  const synth = (index: number): Promise<string> => {
    const pending = generate(chunks[index] ?? "", controller.signal);
    // Awaited later; a chunk dropped by cancel must not reject unhandled.
    pending.catch(() => {});
    return pending;
  };

  const play = (url: string) =>
    new Promise<void>((resolve, reject) => {
      audioUrl = url;
      audio = new Audio(url);
      audio.playbackRate = ttsRate;
      audio.volume = ttsVolume;
      // Some browsers reset playbackRate on load, so reapply it on loadedmetadata.
      audio.addEventListener("loadedmetadata", () => {
        if (audio) audio.playbackRate = ttsRate;
      });
      audio.addEventListener("ended", () => {
        cleanup();
        resolve();
      });
      audio.addEventListener("error", () => {
        cleanup();
        reject(new Error("Audio playback failed."));
      });
      audio.play().catch(reject);
    });

  void (async () => {
    let i = 0;
    try {
      let pendingChunk = synth(0);
      next = pendingChunk;
      for (; i < chunks.length; i++) {
        const url = await pendingChunk;
        next = null;
        if (cancelled) {
          releaseTtsAudioUrl(url);
          return;
        }
        if (i + 1 < chunks.length) {
          pendingChunk = synth(i + 1);
          next = pendingChunk;
        }
        if (i === 0) markRunning();
        // A subscriber may cancel on the running notification.
        if (cancelled) {
          releaseTtsAudioUrl(url);
          return;
        }
        await play(url);
        if (cancelled) return;
      }
      handleEnd("finished");
    } catch (error) {
      if (cancelled || controller.signal.aborted) return;
      cleanup();
      controller.abort();
      next?.then(releaseTtsAudioUrl, () => {});
      handleEnd("error", error, chunks.slice(i).join(" "));
    }
  })();

  return {
    cancel: () => {
      cancelled = true;
      controller.abort();
      next?.then(releaseTtsAudioUrl, () => {});
      cleanup();
      handleEnd("cancelled");
    },
  };
}

// Browser playback for a live session. It keeps normal rate/volume and guarantees
// cancellation settles even if a paused Audio element never emits an ended event.
function playEarlyAudio(url: string, signal: AbortSignal): Promise<void> {
  const { ttsVolume, ttsRate } = useVoiceSettingsStore.getState();
  return new Promise<void>((resolve, reject) => {
    if (signal.aborted) { resolve(); return; }
    const audio = new Audio(url);
    audio.volume = ttsVolume;
    audio.playbackRate = ttsRate;
    let ended = false;
    const finish = (error?: unknown) => {
      if (ended) return;
      ended = true;
      signal.removeEventListener("abort", stop);
      audio.pause();
      audio.removeAttribute("src");
      if (error) reject(error); else resolve();
    };
    const stop = () => finish();
    signal.addEventListener("abort", stop, { once: true });
    audio.addEventListener("ended", () => finish(), { once: true });
    audio.addEventListener("error", () => finish(new Error("Audio playback failed.")), { once: true });
    audio.addEventListener("loadedmetadata", () => { audio.playbackRate = ttsRate; }, { once: true });
    try { void audio.play().catch(finish); } catch (error) { finish(error); }
  });
}

export class StudioSpeechSynthesisAdapter implements SpeechSynthesisAdapter {
  static systemVoicesSupported(): boolean {
    return (
      typeof window !== "undefined" &&
      "speechSynthesis" in window &&
      typeof window.SpeechSynthesisUtterance !== "undefined"
    );
  }

  // The studio engine needs only fetch and Audio, so WebViews without Web Speech still work.
  static isSupported(): boolean {
    return (
      StudioSpeechSynthesisAdapter.systemVoicesSupported() ||
      (typeof window !== "undefined" && typeof window.Audio !== "undefined")
    );
  }

  speak(
    spokenText: string,
    lang?: string,
    options?: { systemFallback?: boolean },
  ): SpeechSynthesisAdapter.Utterance {
    const routed = routeSpeech(spokenText);
    const voice = routed?.voice ?? null;
    // After routing: the reply picks the voice, the selection is what gets read.
    const selected = takeReadSelection();
    const text = markdownToSpeechText(
      stripSearchImageTokens(selected ?? (routed ? routed.text : spokenText)),
    );
    const subscribers = new Set<() => void>();

    const handleEnd = (
      reason: "finished" | "error" | "cancelled",
      error?: unknown,
    ) => {
      if (res.status.type === "ended") return;
      if (
        reason === "error" &&
        error !== "interrupted" &&
        error !== "canceled"
      ) {
        if (error instanceof SpeechModelNotLoadedError) toast.info(error.message);
        else
          toast.error(
            error instanceof Error ? error.message : "Read aloud failed.",
          );
      }
      res.status = { type: "ended", reason, error };
      for (const handler of subscribers) handler();
    };

    let cancelImpl: () => void;
    const ttsEngine = voice?.engine ?? useVoiceSettingsStore.getState().ttsEngine;
    const automatic = speechIsAutomatic();

    const res: SpeechSynthesisAdapter.Utterance = {
      status: { type: "starting" },
      cancel: () => cancelImpl(),
      subscribe: (callback) => {
        if (res.status.type === "ended") {
          let cancelled = false;
          queueMicrotask(() => {
            if (!cancelled) callback();
          });
          return () => {
            cancelled = true;
          };
        }
        subscribers.add(callback);
        return () => {
          subscribers.delete(callback);
        };
      },
    };
    const earlyFeed = currentEarlyReadFeed();
    if (earlyFeed) {
      // Only a global, automatic Studio read is in the first experiment. Never
      // play an unfinished reply via a different or character-routed engine.
      if (!automatic || routed || ttsEngine !== "studio") {
        cancelImpl = () => {};
        handleEnd("finished");
        return res;
      }
      earlyFeed.accept();
      const savedVoiceId = useVoiceSettingsStore.getState().ttsStudioVoiceId;
      let namedModel: string | null = null;
      const session = runEarlyReadAudio(earlyFeed, {
        generate: async (chunk, signal) => {
          if (!namedModel) {
            namedModel = await resolveReadAloudModel(Boolean(savedVoiceId), signal);
          }
          if (!namedModel || signal.aborted) throw new Error("Early read aloud requires an already loaded speech model.");
          if (useVoiceSettingsStore.getState().ttsStudioVoiceId !== savedVoiceId) {
            throw new Error("The saved voice changed during early read aloud.");
          }
          return generateStudioTtsAudio(chunk, signal, savedVoiceId, undefined, namedModel);
        },
        play: playEarlyAudio,
        release: releaseTtsAudioUrl,
        markRunning: () => {
          if (res.status.type === "ended") return;
          res.status = { type: "running" };
          for (const handler of subscribers) handler();
        },
        end: handleEnd,
      });
      cancelImpl = session.cancel;
      return res;
    }
    if (!text.trim()) {
      cancelImpl = () => {};
      handleEnd("finished");
      return res;
    }
    const browserVoice = StudioSpeechSynthesisAdapter.systemVoicesSupported();
    const speakWithSystemVoice = (spoken: string, native: boolean) => {
      if (native) {
        const { ttsRate, ttsPitch, ttsVolume: volume } = useVoiceSettingsStore.getState();
        const rate = voice?.rate ?? ttsRate;
        const pitch = voice?.pitch ?? ttsPitch;
        res.status = { type: "running" };
        cancelImpl = speakLinuxVoice({ text: spoken, lang, rate, pitch, volume }, handleEnd);
        return;
      }
      const utterance = createConfiguredUtterance(spoken, lang, voice);
      utterance.addEventListener("end", () => handleEnd("finished"));
      utterance.addEventListener("error", (e) => handleEnd("error", e.error));

      // Chrome silently drops speak() while a cancelled run's utterance is queued.
      window.speechSynthesis.cancel();
      window.speechSynthesis.speak(utterance);
      res.status = { type: "running" };

      cancelImpl = () => {
        window.speechSynthesis.cancel();
        handleEnd("cancelled");
      };
    };
    const trySystemVoice = (spoken: string, unavailable: () => void, fallback = false) => {
      const play = (native: boolean) => {
        if (fallback) {
          toast.info("No Unsloth speech model is loaded, so this device's voice is reading.");
        }
        speakWithSystemVoice(spoken, native);
        for (const handler of subscribers) handler();
      };
      if (browserVoice) {
        play(false);
      } else if (canProbeLinuxVoice()) {
        cancelImpl = () => handleEnd("cancelled");
        void linuxVoiceAvailable().then((available) => {
          if (res.status.type === "ended") return;
          if (available) play(true);
          else unavailable();
        });
      } else {
        unavailable();
      }
    };

    const speakWithModel = () => {
      const generate = (chunk: string, signal?: AbortSignal) =>
        ttsEngine === "custom"
          ? generateCustomTtsAudio(chunk, signal, voice?.providerVoice, voice)
          : generateStudioTtsAudio(chunk, signal, voice?.studioVoiceId, voice?.studioModel ? { path: voice.studioModel, variant: voice.studioModelVariant, automatic } : undefined);
      const onEnd = (
        reason: "finished" | "error" | "cancelled",
        error?: unknown,
        unplayed?: string,
      ) => {
        if (
          reason === "error" &&
          options?.systemFallback &&
          ttsEngine === "studio" &&
          error instanceof Error &&
          NO_SPEECH_MODEL.test(error.message) &&
          res.status.type !== "ended"
        ) {
          trySystemVoice(unplayed ?? text, () => handleEnd(reason, error), true);
          return;
        }
        handleEnd(reason, error);
      };
      const session = speakWithBackendAudio(
        generate,
        text,
        onEnd,
        () => {
          if (res.status.type === "ended") return;
          res.status = { type: "running" };
          for (const handler of subscribers) handler();
        },
        voice?.rate,
      );
      cancelImpl = session.cancel;
    };

    if (ttsEngine === "system") trySystemVoice(text, speakWithModel);
    else speakWithModel();
    return res;
  }
}
