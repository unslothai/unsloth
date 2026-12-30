// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useMemo, useState } from "react";
import { readLastPrompt, saveLastPrompt } from "@/lib/last-prompt";
import { toast } from "@/lib/toast";
import { DEFAULT_VOICE } from "../speak-connection-models";
import { generateAudio, runAudio, runSpeechOnConnection } from "../api";
import { TTS_MAX_TOKENS } from "../audio-workspace-constants";
import {
  audioOptionSpecsFor,
  audioOptionsForRequest,
  type AudioOptionValue,
  type AudioOptionValues,
  readAudioOptionValues,
  saveAudioOptionValues,
} from "../audio-options";
import {
  audioSamplingControlsApply,
  chatModelReadsAloud,
  isTtsAudioType,
  MINIMAX_MUSIC_DEFAULT_SECONDS,
  minimaxMusicFramesForSeconds,
  MOSS_TTS_DEFAULT_SECONDS,
  MOSS_TTS_FRAMES_PER_SECOND,
  MOSS_TTS_MAX_FRAMES,
  mossTtsFramesForSeconds,
  mossTtsMaxFrames,
  musicDurationRange,
  musicLyricsOptional,
  musicNeedsDescription as musicModelNeedsDescription,
  nativeAudioInstructionsKind,
  persistedClipForGeneration,
} from "../audio-page-policy";
import {
  isMusicGenerationModel,
  musicGenerationRequiresCuda,
} from "../catalog";
import type { AudioHostState } from "./audio-host-state";
import { type AudioGallery, galleryCache } from "./use-audio-gallery";
import { useAudioCloneStore } from "../stores/audio-clone-store";
import { useAudioVoicesStore } from "../stores/audio-voices-store";
import { useAudioWorkspaceStore } from "../stores/audio-workspace-store";
import {
  speakVoiceLogic,
  speakVoiceStored,
  voiceOptionName,
} from "../tools/panel-logic";
import { audioToolPanelsFor, isInstructionPanel } from "../tools/registry";
import {
  audioModelContextFor,
  claimedOptionNames,
  collectToolRequest,
  toolValueKey,
} from "../tools/select";
import { type TakeFields, eachTake, seedForTake, useSpeechTakes } from "../takes";
import { type RunGeneration, warnIgnoredOptions } from "./use-generation-run";
import type { AudioWorkflowId } from "../workflows";
import type { SpeakConnection } from "./use-speak-connection";

type TtsWorkflow = "speak" | "music";
type TtsDraftField = "prompt" | "instructions";

function ttsWorkflowOf(workflow: AudioWorkflowId): TtsWorkflow {
  return workflow === "music" ? "music" : "speak";
}

/** Speak's text keeps the pre-split key so existing drafts survive. */
export function ttsDraftKey(field: TtsDraftField, workflow: TtsWorkflow): string {
  const base = workflow === "music" ? "audio:music" : "audio";
  return field === "prompt" ? base : `${base}:instructions`;
}

export function useSpeechGeneration({
  submittedScript,
  workflow,
  status,
  runGeneration,
  refreshGallery,
  selectClip,
  setFallbackClip,
  setSelectedId,
  connection,
}: {
  submittedScript?: string;
  workflow: TtsWorkflow;
  runGeneration: RunGeneration;
  connection: SpeakConnection | null;
} & Pick<AudioHostState, "status"> &
  Pick<AudioGallery, "refreshGallery" | "selectClip" | "setFallbackClip" | "setSelectedId">) {
  const [drafts, setDrafts] = useState<Record<TtsDraftField, Record<TtsWorkflow, string>>>(
    () => ({
      prompt: {
        speak: readLastPrompt(ttsDraftKey("prompt", "speak")),
        music: readLastPrompt(ttsDraftKey("prompt", "music")),
      },
      instructions: {
        speak: readLastPrompt(ttsDraftKey("instructions", "speak")),
        music: readLastPrompt(ttsDraftKey("instructions", "music")),
      },
    }),
  );
  const [generationError, setGenerationError] = useState<string | null>(null);
  const prompt = drafts.prompt[workflow];
  const audioInstructions = drafts.instructions[workflow];
  const setDraft = useCallback((field: TtsDraftField, next: string, whose?: TtsWorkflow) => {
    const page = whose ?? ttsWorkflowOf(useAudioWorkspaceStore.getState().workflow);
    saveLastPrompt(ttsDraftKey(field, page), next);
    setDrafts((current) => ({
      ...current,
      [field]: { ...current[field], [page]: next },
    }));
  }, []);
  const setPrompt = useCallback(
    (next: string, whose?: TtsWorkflow) => setDraft("prompt", next, whose),
    [setDraft],
  );
  const setAudioInstructions = useCallback(
    (next: string, whose?: TtsWorkflow) => setDraft("instructions", next, whose),
    [setDraft],
  );
  const [audioLanguage, setAudioLanguage] = useState("");
  const [temperature, setTemperature] = useState(0.6);
  // Only send temperature once moved: model_fields_set makes it override the per-model recommendation.
  const [temperatureEdited, setTemperatureEdited] = useState(false);
  const [maxTokens, setMaxTokens] = useState(2048);
  const [mossMaxSeconds, setMossMaxSeconds] = useState(
    MOSS_TTS_DEFAULT_SECONDS,
  );
  const [minimaxMaxSeconds, setMinimaxMaxSeconds] = useState(
    MINIMAX_MUSIC_DEFAULT_SECONDS,
  );
  const mossFrameLimit = mossTtsMaxFrames(
    status?.audio_type,
    status?.context_length,
  );
  const mossMaxSecondsLimit =
    (mossFrameLimit ?? MOSS_TTS_MAX_FRAMES) / MOSS_TTS_FRAMES_PER_SECOND;

  const usualTemperature = mossFrameLimit !== null ? 1.7 : 0.6;
  const handleTemperatureChange = useCallback(
    (value: number | null) => {
      setTemperatureEdited(value !== null);
      setTemperature(value ?? usualTemperature);
    },
    [usualTemperature],
  );

  useEffect(() => {
    handleTemperatureChange(null);
    if (mossFrameLimit !== null) {
      setMossMaxSeconds((current) =>
        Math.min(current, mossFrameLimit / MOSS_TTS_FRAMES_PER_SECOND),
      );
    }
  }, [mossFrameLimit, handleTemperatureChange]);

  const ttsLoaded = Boolean(
    status?.active_model &&
      (isTtsAudioType(status.audio_type, status.is_gguf === true) || chatModelReadsAloud(status)),
  );
  const musicGeneration = isMusicGenerationModel(
    status?.active_model,
    status?.audio_type,
  );
  const cudaMusicGeneration = musicGenerationRequiresCuda(
    status?.active_model,
    status?.audio_type,
  );
  const musicNeedsDescription =
    cudaMusicGeneration ||
    musicModelNeedsDescription(status?.audio_type, status?.audio_family);
  const lyricsOptional = musicLyricsOptional(
    status?.audio_type,
    status?.audio_family,
  );
  const musicRange = musicDurationRange(cudaMusicGeneration);
  const musicSeconds = Math.min(
    Math.max(minimaxMaxSeconds, musicRange.min),
    musicRange.max,
  );
  const samplingControls = audioSamplingControlsApply(status?.audio_type);
  const audioOptionSpecs = useMemo(
    () => audioOptionSpecsFor(status, workflow),
    [status, workflow],
  );
  const audioOptionsModel = status?.active_model ?? null;
  const [audioOptionValues, setAudioOptionValues] = useState<AudioOptionValues>(
    () => readAudioOptionValues(audioOptionsModel),
  );
  const [audioOptionValuesModel, setAudioOptionValuesModel] = useState(
    audioOptionsModel,
  );
  if (audioOptionValuesModel !== audioOptionsModel) {
    setAudioOptionValuesModel(audioOptionsModel);
    setAudioOptionValues(readAudioOptionValues(audioOptionsModel));
  }
  const handleAudioOptionChange = useCallback(
    (name: string, value: AudioOptionValue | undefined) => {
      setAudioOptionValues((current) => {
        const next = { ...current };
        if (value === undefined) delete next[name];
        else next[name] = value;
        saveAudioOptionValues(audioOptionsModel, next);
        return next;
      });
    },
    [audioOptionsModel],
  );
  const handleAudioOptionsReset = useCallback(() => {
    setAudioOptionValues({});
    saveAudioOptionValues(audioOptionsModel, {});
  }, [audioOptionsModel]);
  const mossLocalGeneration = status?.audio_type === "moss_tts_local";
  const instructionsKind = musicGeneration
    ? "music"
    : nativeAudioInstructionsKind(status?.audio_type);

  const voices = useAudioVoicesStore((state) => state.voices);
  const voicesLoaded = useAudioVoicesStore(
    (state) => state.loaded && !state.error,
  );
  const toolContext = useMemo(
    () => ({
      ...audioModelContextFor(status, {
        musicGeneration: workflow === "music",
        cudaMusicGeneration,
        musicNeedsDescription,
      }),
      savedVoiceIds: voicesLoaded ? voices.map((voice) => voice.id) : null,
      voicesWithoutTranscript: voices
        .filter((voice) => !voice.transcript?.trim())
        .map((voice) => voice.id),
      voiceOption: voiceOptionName(audioOptionSpecs),
    }),
    [
      status,
      workflow,
      cudaMusicGeneration,
      musicNeedsDescription,
      voices,
      voicesLoaded,
      audioOptionSpecs,
    ],
  );
  const toolPanels = useMemo(
    () => audioToolPanelsFor(workflow, toolContext),
    [workflow, toolContext],
  );
  const storedToolValues = useAudioCloneStore((state) => state.toolValues);
  const toolValues = useMemo(() => {
    const values: Record<string, unknown> = {};
    for (const panel of toolPanels) {
      const stored =
        storedToolValues[toolValueKey(audioOptionsModel, workflow, panel.id)];
      values[panel.id] = isInstructionPanel(panel.id)
        ? { instructions: audioInstructions, language: audioLanguage }
        : panel.id === speakVoiceLogic.id
          ? speakVoiceStored(stored, audioOptionValues, toolContext.voiceOption)
          : stored;
    }
    return values;
  }, [
    toolPanels,
    audioOptionValues,
    toolContext.voiceOption,
    audioInstructions,
    audioLanguage,
    storedToolValues,
    audioOptionsModel,
    workflow,
  ]);
  const handleToolValueChange = useCallback(
    (panelId: string, value: unknown) => {
      if (isInstructionPanel(panelId)) {
        const next = value as { instructions?: string; language?: string };
        if (typeof next.instructions === "string")
          setAudioInstructions(next.instructions);
        if (typeof next.language === "string") setAudioLanguage(next.language);
        return;
      }
      useAudioCloneStore
        .getState()
        .setToolValue(
          toolValueKey(audioOptionsModel, workflow, panelId),
          value,
        );
    },
    [setAudioInstructions, audioOptionsModel, workflow],
  );
  // Keep the editable draft separate from the words submitted before the model opened.
  const script = submittedScript ?? prompt;
  const toolRequest = useMemo(
    () =>
      collectToolRequest(
        toolPanels,
        toolValues,
        { text: script },
        toolContext,
        audioOptionSpecs,
      ),
    [toolPanels, toolValues, script, toolContext, audioOptionSpecs],
  );
  const claimedOptions = useMemo(
    () => claimedOptionNames(toolPanels),
    [toolPanels],
  );
  const advancedOptionSpecs = useMemo(
    () => audioOptionSpecs.filter((spec) => !claimedOptions.has(spec.name)),
    [audioOptionSpecs, claimedOptions],
  );

  const handleGenerate = useCallback(async () => {
    const text = script.trim();
    if (!text && !lyricsOptional) return;
    const instructions = audioInstructions.trim();
    const { two } = useSpeechTakes.getState();
    saveLastPrompt(ttsDraftKey("prompt", workflow), prompt);
    await runGeneration({
      title: text,
      workflow: workflow,
      model: connection ? undefined : audioOptionsModel,
      ready: () => {
        const problem = connection
          ? null
          : musicNeedsDescription && !instructions
            ? "Add a music description. This model needs one beside the lyrics."
            : toolRequest.error;
        if (problem) toast.error(problem);
        return !problem;
      },
      requiredOptions: connection
        ? undefined
        : {
            specs: advancedOptionSpecs,
            values: audioOptionValues,
            before: "generating",
          },
      run: async ({ signal, finishing, show }) => {
        const requestOptions = {
          ...audioOptionsForRequest(advancedOptionSpecs, audioOptionValues),
          ...toolRequest.patch.options,
        };
        const savedVoice =
          workflow === "speak" ? toolRequest.patch.inputs?.reference : undefined;
        const usual = audioOptionSpecs.find(
          ({ name }) => name === toolContext.voiceOption,
        );
        if (
          workflow === "speak" &&
          !savedVoice &&
          !connection &&
          usual &&
          typeof usual.default === "string" &&
          usual.default !== "" &&
          requestOptions[usual.name] === undefined
        )
          requestOptions[usual.name] = usual.default;
        // MOSS Local's language rides its Style panel; Supertonic's has its own.
        const language = (
          toolRequest.patch.language ?? (mossLocalGeneration ? audioLanguage : "")
        ).trim();
        const makeOne = async (take: TakeFields, index: number, last: boolean) => {
        if (savedVoice || connection) {
          const response = connection
            ? await runSpeechOnConnection(
                {
                  text,
                  providerId: connection.providerId,
                  model: connection.model,
                  voice: connection.voice.trim() || DEFAULT_VOICE,
                  instructions: instructions || null,
                  speed: connection.speed,
                  ...take,
                },
                signal,
              )
            : await runAudio(
                {
                  workflow: "speak",
                  text,
                  instructions:
                    instructionsKind !== null && instructions
                      ? instructions
                      : null,
                  language: language || null,
                  inputs: { reference: savedVoice },
                  options: seedForTake(requestOptions, index),
                  speed: toolRequest.patch.speed ?? null,
                  ...take,
                },
                signal,
              );
          if (last) finishing();
          await show({ response, text, workflow: "speak" });
          return;
        }
        const generated = await generateAudio(text, {
          ...take,
          ...(!musicGeneration && samplingControls && temperatureEdited
            ? { temperature }
            : {}),
          max_tokens: musicGeneration
            ? minimaxMusicFramesForSeconds(musicSeconds)
            : mossFrameLimit !== null
              ? mossTtsFramesForSeconds(mossMaxSeconds, mossFrameLimit)
              : maxTokens,
          ...(instructionsKind !== null && instructions
            ? { audio_instructions: instructions }
            : {}),
          ...(language ? { audio_language: language } : {}),
          ...(Object.keys(requestOptions).length > 0
            ? { audio_options: seedForTake(requestOptions, index) }
            : {}),
          signal,
        });
        warnIgnoredOptions(generated.ignored_options, generated.model);
        if (generated.choices[0]?.finish_reason === "length")
          toast.warning(
            maxTokens < TTS_MAX_TOKENS
              ? "Speech stopped at the Max tokens limit before the end of the text. Raise Max tokens in the settings to hear the rest."
              : "Speech stopped at the Max tokens limit before the end of the text. Split the text into shorter parts to hear the rest.",
          );
        if (last) finishing();
        const refreshed = await refreshGallery();
        const generatedClip = persistedClipForGeneration(
          generated.clip_id,
          refreshed,
        );
        if (generatedClip) {
          setFallbackClip(null);
          selectClip(generatedClip.id);
        } else if (generated.clip_id) {
          // Persisted but missed by this refresh: keep the response audio, or selectedClip renders empty.
          setFallbackClip({
            url: `data:audio/wav;base64,${generated.audio.data}`,
            prompt: text,
            model: generated.model,
            saved: true,
            workflow,
          });
          selectClip(generated.clip_id, true);
        } else {
          galleryCache.selectedId = null;
          setSelectedId(null);
          setFallbackClip({
            url: `data:audio/wav;base64,${generated.audio.data}`,
            prompt: text,
            model: generated.model,
            saved: false,
            workflow,
          });
        }
        };
        if (musicGeneration) await makeOne({}, 0, true);
        else await eachTake(makeOne, signal, two);
      },
      failed: "Audio generation failed.",
      setError: setGenerationError,
    });
  }, [
    workflow,
    prompt,
    script,
    audioInstructions,
    audioLanguage,
    musicGeneration,
    musicNeedsDescription,
    lyricsOptional,
    advancedOptionSpecs,
    audioOptionValues,
    audioOptionsModel,
    toolRequest,
    mossLocalGeneration,
    mossFrameLimit,
    mossMaxSeconds,
    musicSeconds,
    samplingControls,
    instructionsKind,
    temperature,
    temperatureEdited,
    maxTokens,
    refreshGallery,
    runGeneration,
    selectClip,
    setFallbackClip,
    setSelectedId,
    connection,
    audioOptionSpecs,
    toolContext,
  ]);

  return {
    prompt,
    setPrompt,
    audioInstructions,
    setAudioInstructions,
    audioLanguage,
    setAudioLanguage,
    temperature,
    handleTemperatureChange,
    maxTokens,
    setMaxTokens,
    mossMaxSeconds,
    setMossMaxSeconds,
    setMinimaxMaxSeconds,
    mossFrameLimit,
    mossMaxSecondsLimit,
    ttsLoaded,
    musicGeneration,
    cudaMusicGeneration,
    musicNeedsDescription,
    lyricsOptional,
    musicRange,
    musicSeconds,
    samplingControls,
    audioOptionSpecs,
    audioOptionValues,
    handleAudioOptionChange,
    handleAudioOptionsReset,
    mossLocalGeneration,
    instructionsKind,
    handleGenerate,
    generationError,
    setGenerationError,
    toolContext,
    toolPanels,
    toolValues,
    handleToolValueChange,
    toolBlocker: toolRequest.error,
    toolOptions: toolRequest.patch.options,
    claimedOptions,
    advancedOptionSpecs,
  };
}

export type SpeechGeneration = ReturnType<typeof useSpeechGeneration>;
