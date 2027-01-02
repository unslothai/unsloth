// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  MINIMAX_MUSIC_DEFAULT_SECONDS,
  MINIMAX_MUSIC_FRAMES_PER_SECOND,
  MINIMAX_MUSIC_MAX_FRAMES,
  MINIMAX_MUSIC_MAX_SECONDS,
  audioEjectAvailable,
  audioGenerationPresentation,
  audioEjectId,
  audioModelToReplace,
  audioRestoreRequest,
  canTransitionAudioMode,
  chatModelReadsAloud,
  describeAudioSlot,
  exactGgufLoadSelector,
  expectedGgufDownloadBytes,
  isGgufTtsTarget,
  isTtsAudioType,
  macTtsPickAction,
  minimaxMusicFramesForSeconds,
  nativeAudioInstructionsKind,
  persistedClipForGeneration,
  reconcileSttSelection,
  resolveSttResidency,
  selectAutoGgufVariant,
  settledDeleteMarkers,
  stagedTtsLoadIsOwned,
  sttEjectSucceeded,
  sttSelectionReady,
  audioLoadedSelection,
  deleteCoversRememberedModel,
  rememberedModelIsGone,
  rememberedModelUnavailable,
} from "../src/features/audio/audio-page-policy.ts";
import {
  sttEngineForRepoId,
  sttRepoIdForSidecarKey,
  sttSidecarKeyFor,
} from "../src/features/audio/stt-artifacts.ts";

import { readSrc } from "./helpers/kit.ts";
import { loose } from "./helpers/loose-stubs.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import { readAudioWorkspaceSource } from "./helpers/audio-workspace.ts";

const audioPageSource = readAudioWorkspaceSource();
const audioSourceCard = readSrc("features/audio/hooks/use-audio-source.ts");
const audioSourceInput = readSrc("features/audio/simple/source-box.tsx");

test("a clip goes on being made while other tools are opened; other work holds the page", () => {
  assert.equal(canTransitionAudioMode(null), true);
  assert.equal(canTransitionAudioMode("generating"), true);
  assert.equal(canTransitionAudioMode("loading"), false);
  assert.equal(canTransitionAudioMode("unloading"), false);
  assert.equal(canTransitionAudioMode("transcribing"), false);
});

test("audio generation phases expose truthful indeterminate presentation", () => {
  assert.equal(audioGenerationPresentation(null), null);
  assert.deepEqual(audioGenerationPresentation("preparing"), {
    status: "Preparing audio…",
    canStop: false,
  });
  assert.deepEqual(audioGenerationPresentation("generating"), {
    status: "Generating audio…",
    canStop: true,
  });
  assert.deepEqual(audioGenerationPresentation("stopping"), {
    status: "Stopping audio…",
    canStop: false,
  });
  assert.deepEqual(audioGenerationPresentation("finishing"), {
    status: "Finishing audio…",
    canStop: false,
  });

  for (const phase of [
    "preparing",
    "generating",
    "stopping",
    "finishing",
  ] as const) {
    const presentation = audioGenerationPresentation(phase);
    assert.ok(presentation);
    assert.doesNotMatch(presentation.status, /%|percent|eta|remaining/i);
  }
});

test("staged TTS completion requires the same Speak ownership generation", () => {
  assert.equal(stagedTtsLoadIsOwned(4, 4, "speak"), true);
  assert.equal(stagedTtsLoadIsOwned(4, 5, "speak"), false);
  assert.equal(stagedTtsLoadIsOwned(4, 4, "transcribe"), false);
  assert.equal(stagedTtsLoadIsOwned(null, 4, "speak"), false);
});

test("cached GGUF quant labels remain exact when no filename is present", () => {
  assert.equal(exactGgufLoadSelector({ ggufVariant: "Q4_K_M" }), "Q4_K_M");
  assert.equal(
    exactGgufLoadSelector({
      ggufVariant: "Q4_K_M",
      ggufFilename: "model-q4_k_m.gguf",
    }),
    "model-q4_k_m.gguf",
  );
});

test("TTS load context matches the advertised generation ceiling", () => {
  assert.match(audioPageSource, /const TTS_MAX_TOKENS = 8192/);
  assert.match(audioPageSource, /max_seq_length: TTS_MAX_TOKENS/);
  assert.match(audioPageSource, /label="Max tokens"[\s\S]*max=\{TTS_MAX_TOKENS\}/);
});

test("MiniMax duration converts seconds to the official frame budget", () => {
  assert.equal(MINIMAX_MUSIC_FRAMES_PER_SECOND, 25);
  assert.equal(MINIMAX_MUSIC_DEFAULT_SECONDS, 30);
  assert.equal(MINIMAX_MUSIC_MAX_FRAMES, 9000);
  assert.equal(MINIMAX_MUSIC_MAX_SECONDS, 360);
  assert.equal(
    minimaxMusicFramesForSeconds(MINIMAX_MUSIC_DEFAULT_SECONDS),
    750,
  );
  assert.equal(minimaxMusicFramesForSeconds(1.99), 49);
  assert.equal(minimaxMusicFramesForSeconds(1.16), 29);
  assert.equal(minimaxMusicFramesForSeconds(360), 9000);
  assert.equal(minimaxMusicFramesForSeconds(999), 9000);
  assert.equal(minimaxMusicFramesForSeconds(0), 1);
  for (let frames = 1; frames <= MINIMAX_MUSIC_MAX_FRAMES; frames += 1) {
    assert.equal(
      minimaxMusicFramesForSeconds(frames / MINIMAX_MUSIC_FRAMES_PER_SECOND),
      frames,
    );
  }
});

test("native audio instruction fields match the runtime payload contract", () => {
  assert.equal(nativeAudioInstructionsKind("higgs_tts2"), "scene");
  assert.equal(nativeAudioInstructionsKind("moss_tts_local"), "style");
  assert.equal(nativeAudioInstructionsKind("minimax_music3"), "music");
  assert.equal(nativeAudioInstructionsKind("higgs_tts3"), null);
  assert.equal(nativeAudioInstructionsKind("moss_tts_nano"), null);
  assert.equal(nativeAudioInstructionsKind(null), null);
});

test("Audio sends model-specific duration and instruction payloads", () => {
  assert.match(
    audioPageSource,
    /musicGeneration\s*\? minimaxMusicFramesForSeconds\(musicSeconds\)/,
  );
  assert.match(audioPageSource, /max=\{musicRange\.max\}/);
  assert.match(
    audioPageSource,
    /const asked = musicGeneration \? instructions : \(toolRequest\.patch\.instructions \?\? ""\);[\s\S]*audio_instructions: asked/,
  );
  assert.match(audioPageSource, /\? "Scene"/);
});

test("Mac rejects safetensors-only TTS and redirects sibling families", () => {
  assert.equal(
    macTtsPickAction({ isMac: true, isGguf: false, ggufSibling: null }),
    "reject",
  );
  assert.equal(
    macTtsPickAction({
      isMac: true,
      isGguf: false,
      ggufSibling: "org/model-GGUF",
    }),
    "use-gguf-sibling",
  );
  assert.equal(
    macTtsPickAction({ isMac: true, isGguf: true, ggufSibling: null }),
    "allow",
  );
});

test("Mac sibling resolution returns an exact managed-download file", () => {
  const variants = [
    {
      filename: "model-q4.gguf",
      quant: "Q4_K_M",
      size_bytes: 4_000,
      download_size_bytes: 3_500,
      downloaded: false,
    },
    {
      filename: "model-q8.gguf",
      quant: "Q8_0",
      size_bytes: 8_000,
      downloaded: true,
    },
  ];
  const cached = selectAutoGgufVariant(variants, "Q4_K_M");
  assert.equal(cached?.filename, "model-q8.gguf");

  const remote = selectAutoGgufVariant(
    variants.map((variant) => ({ ...variant, downloaded: false })),
    "Q4_K_M",
  );
  assert.equal(remote?.filename, "model-q4.gguf");
  assert.equal(remote && expectedGgufDownloadBytes(remote), 3_500);
});

test("only the generation's persisted gallery id is selected", () => {
  const refreshed = [{ id: "other-client" }, { id: "ours" }];
  assert.deepEqual(persistedClipForGeneration("ours", refreshed), {
    id: "ours",
  });
  assert.equal(persistedClipForGeneration(null, refreshed), null);
  assert.equal(persistedClipForGeneration("missing", refreshed), null);
});

test("Speak requires a supported TTS codec, not any audio model", () => {
  for (const codec of ["snac", "csm", "bicodec", "dac"])
    assert.equal(isTtsAudioType(codec), true);
  assert.equal(isTtsAudioType("csm", true), false);
  for (const codec of ["snac", "bicodec", "dac"])
    assert.equal(isTtsAudioType(codec, true), true);
  for (const codec of ["whisper", "audio_vlm", "", null])
    assert.equal(isTtsAudioType(codec), false);
});

test("STT controls require the selected sidecar to be resident", () => {
  const keyFor = (repo: string) => (repo === "org/asr" ? "asr" : repo);
  assert.equal(sttSelectionReady("org/asr", "asr", keyFor), true);
  assert.equal(sttSelectionReady("org/asr", null, keyFor), false);
  assert.equal(sttSelectionReady("org/asr", "other", keyFor), false);
  assert.equal(
    sttSelectionReady("org/asr", "asr", keyFor, "transformers", "gguf"),
    false,
  );
});

test("STT activation adopts resident sidecars and preserves only pending selections", () => {
  const sidecarKeyFor = (repo: string) =>
    repo === "org/asr-a" ? "asr-a" : repo === "org/asr-b" ? "asr-b" : repo;
  const repoIdForSidecarKey = (key: string) =>
    key === "asr-a" ? "org/asr-a" : key === "asr-b" ? "org/asr-b" : key;

  assert.equal(
    reconcileSttSelection({
      selectedRepo: null,
      loadedModel: "asr-b",
      preservePending: false,
      sidecarKeyFor,
      repoIdForSidecarKey,
    }),
    "org/asr-b",
  );
  assert.equal(
    reconcileSttSelection({
      selectedRepo: "org/asr-a",
      loadedModel: "asr-b",
      preservePending: false,
      sidecarKeyFor,
      repoIdForSidecarKey,
    }),
    "org/asr-b",
  );
  assert.equal(
    reconcileSttSelection({
      selectedRepo: "org/asr-a",
      loadedModel: null,
      preservePending: true,
      sidecarKeyFor,
      repoIdForSidecarKey,
    }),
    "org/asr-a",
  );
  assert.equal(
    reconcileSttSelection({
      selectedRepo: "org/asr-a",
      loadedModel: null,
      preservePending: false,
      sidecarKeyFor,
      repoIdForSidecarKey,
    }),
    null,
  );

  assert.equal(
    reconcileSttSelection({
      selectedRepo: "unsloth/whisper-small",
      loadedModel: "small",
      loadedEngine: "gguf",
      preservePending: false,
      sidecarKeyFor: () => "small",
      repoIdForSidecarKey: (_key, engine) =>
        engine === "gguf"
          ? "unslothai/whisper-small-GGUF"
          : "unsloth/whisper-small",
      engineForRepo: (repo) =>
        repo.endsWith("-GGUF") ? "gguf" : "transformers",
    }),
    "unslothai/whisper-small-GGUF",
  );
});

test("STT residency reads the selected engine instead of Transformers-only legacy fields", () => {
  const qwenStatus = {
    loaded_model: null,
    loading: false,
    transformers: { loaded_model: null, loading: false },
    gguf: { loaded_model: null, loading: false },
    mtmd: { loaded_model: "qwen3-asr-0.6b", loading: false },
  };
  assert.equal(
    resolveSttResidency(qwenStatus, "mtmd", false)?.model,
    "qwen3-asr-0.6b",
  );

  const whisperStatus = {
    ...qwenStatus,
    mtmd: { loaded_model: null, loading: false },
    gguf: { loaded_model: "small", loading: false },
  };
  assert.equal(resolveSttResidency(whisperStatus, null, false)?.model, "small");
  assert.deepEqual(resolveSttResidency(whisperStatus, "gguf", false), {
    model: "small",
    engine: "gguf",
  });
});

test("a pending engine selection is not replaced by an older resident sidecar", () => {
  const status = {
    loaded_model: "small",
    loading: false,
    transformers: { loaded_model: "small", loading: false },
    mtmd: { loaded_model: null, loading: false },
  };
  assert.equal(resolveSttResidency(status, "mtmd", true), null);
  assert.equal(resolveSttResidency(status, "mtmd", false)?.model, "small");
});

test("MediaRecorder setup failures release the acquired microphone stream", () => {
  assert.match(
    audioSourceCard,
    /recorder = createAudioRecorder\(stream\);\s*\} catch \{\s*stopStream\(\);/,
  );
});

test("leaving Audio clears an unresolved microphone permission wait", () => {
  assert.match(
    audioSourceCard,
    /\} else abortAll\(\);\s*for \(const track of streamRef\.current\?\.getTracks\(\) \?\? \[\]\) track\.stop\(\);/,
  );
  assert.match(
    audioSourceCard,
    /if \(keep\) \{\s*acquisition\.current \+= 1;[\s\S]{0,120}?if \(recorderRef\.current\) return recorderRef\.current\.stop\(\);/,
  );
});

test("routed picks wait in the URL until Audio is idle", () => {
  assert.match(
    audioPageSource,
    /if \(busyRef\.current !== null\) return;[\s\S]*handledRouteModel\.current = key;[\s\S]*handleModelSelect\(wanted/,
  );
  assert.match(audioPageSource, /\[\s*active,\s*busy,/);
});

test("picking a file cannot overlap a recording on the same card", () => {
  assert.match(
    audioSourceInput,
    /status\.phase === "recording" \? \(\s*<Recording[\s\S]*?\) : status\.phase === "uploading"/,
  );
  assert.match(
    audioSourceInput,
    /disabled: !active \|\| status\.phase === "recording"/,
  );
});

test("older STT status requests cannot overwrite newer residency", () => {
  assert.match(
    audioPageSource,
    /const generation = \+\+sttStatusRefreshGeneration\.current;[\s\S]*await fetchSttStatus[\s\S]*generation !== sttStatusRefreshGeneration\.current\) return;[\s\S]*catch \{[\s\S]*generation !== sttStatusRefreshGeneration\.current\) return;/,
  );
});

test("older TTS status requests cannot overwrite newer residency", () => {
  assert.match(
    audioPageSource,
    /const generation = \+\+ttsStatusRefreshGeneration\.current;[\s\S]*await getInferenceStatus\(\)[\s\S]*generation !== ttsStatusRefreshGeneration\.current\) return;[\s\S]*catch \{[\s\S]*generation !== ttsStatusRefreshGeneration\.current\) return;/,
  );
});

test("leaving Audio cancels an owned TTS load without touching a pre-request prompt", () => {
  assert.match(
    audioPageSource,
    /const loadRequestId = crypto\.randomUUID\(\);[\s\S]*load_request_id: loadRequestId/,
  );
  assert.match(
    audioPageSource,
    // Cancel under the target actually sent: a pinned directory does not map back from the display id.
    /const pending = pendingTtsLoad\.current;[\s\S]*pending\.controller\.abort\(\);[\s\S]*if \(pending\.requestStarted\)[\s\S]*unloadModel\(\{[\s\S]*model_path: pending\.loadTarget,[\s\S]*cancel_load_request_id: pending\.loadRequestId/,
  );
});

test("cancelling during preparation skips start, otherwise start precedes the chosen transport", async () => {
  const events: string[] = [];
  const controller = new AbortController();
  const transport = (name: string) => async (url: RequestInfo | URL, init?: RequestInit) => {
    events.push(name);
    assert.equal(url, "/api/inference/load");
    assert.equal(init?.method, "POST");
    assert.equal(init.signal, controller.signal);
    return Response.json({ status: "loaded", model: "voice" });
  };
  const { loadModel } = loadWithStubs<typeof import("../src/features/chat/api/chat-api.ts")>(
    new URL("../src/features/chat/api/chat-api.ts", import.meta.url),
    loose({
      "@/features/auth": { authFetch: transport("default") },
      "@/features/hf-auth": { prepareHfTokenForUse: async () => ({ proceed: true }) },
      "@/lib/model-lifecycle-events": { withModelLoadNotice: (_r: string, _m: string, run: () => unknown) => run() },
      "../lib/load-request": { wireLoadRequest: (payload: unknown) => payload },
    }),
  );
  const payload = { model_path: "voice", hf_token: null, max_seq_length: 512, load_in_4bit: false, is_lora: false };
  const onRequestStart = () => events.push("start");
  const cancelled = new AbortController();
  const pending = loadModel(payload, { signal: cancelled.signal, onRequestStart });
  cancelled.abort();
  await assert.rejects(pending, { name: "AbortError" });
  assert.equal(events.length, 0);

  const beforeRequest = async () => {
    await Promise.resolve();
    events.push("ready");
  };
  const options = { signal: controller.signal, beforeRequest, onRequestStart };
  await loadModel(payload, options);
  await loadModel(payload, { ...options, request: transport("selected") });
  assert.deepEqual(events, ["ready", "start", "default", "ready", "start", "selected"]);
});

test("Record is offered only where the browser can capture audio", () => {
  // Safari has no MediaRecorder, and an http LAN origin has no navigator.mediaDevices.
  assert.match(
    audioSourceCard,
    /typeof navigator\.mediaDevices\?\.getUserMedia === "function"/,
  );
  assert.match(
    audioSourceInput,
    /recordingSupported\(\) && \(\s*<button\s*key="mic"/,
  );
  assert.match(audioPageSource, /<SourceBox/);
});

test("a Transcribe recording is stopped at the 30 minute limit the inputs route accepts", () => {
  // 30 minutes of 16 kHz PCM is ~58 MB, under the backend cap's 200 MB floor.
  assert.match(audioPageSource, /const RECORDING_MAX_SECONDS = 30 \* 60;/);
  assert.match(
    audioSourceCard,
    /window\.setTimeout\(\(\) => \{\s*if \(recorder\.state !== "inactive"\) recorder\.stop\(\);\s*\}, maxRecordSeconds \* 1000\);/,
  );
  assert.match(audioSourceCard, /window\.clearTimeout\(limit\);/);
});

test("the trained-model list applies the native-aware macOS policy", () => {
  assert.match(
    audioPageSource,
    /!isMac \|\|\s*trainedTtsCheckpointIsRunnableOnMac\(\s*lora\.audio_type,\s*lora\.export_type,?\s*\)/,
  );
});

test("the transcript download revokes its URL only after the click is consumed", () => {
  assert.match(readSrc("features/audio/transcript-download.ts"), /await downloadFile\(\s*content,/);
  assert.match(readSrc("lib/native-files.ts"), /anchor\.click\(\);[\s\S]*?window\.setTimeout\(\(\) => URL\.revokeObjectURL\(url\), 0\);/);
});

test("generating waits for the transcribe release the mode switch started", () => {
  assert.match(
    audioPageSource,
    /if \(busyRef\.current\) return;[\s\S]{0,500}?const releaseInFlight = pendingTranscribeRelease\.current;[\s\S]{0,240}?if \(releaseInFlight && !\(await releaseInFlight\)\) \{[\s\S]{0,160}?setMode\("transcribe"\);/,
  );
});

test("a failed transcribe release puts the page back in Transcribe", () => {
  assert.match(
    audioPageSource,
    /void release\.then\(\(released\) => \{[\s\S]{0,600}?if \(!released && modeRef\.current === "speak"\) setMode\("transcribe"\);/,
  );
});

test("a gguf selection served by Transformers still reads as resident", () => {
  // Without whisper-server the backend loads the Transformers model, so residency is in that block.
  const status = {
    transformers: { loaded_model: "small", available: true },
    gguf: { loaded_model: null, available: false },
  };
  assert.deepEqual(resolveSttResidency(status, "gguf", true), {
    model: "small",
    engine: "gguf",
  });

  const live = {
    transformers: { loaded_model: "small", available: true },
    gguf: { loaded_model: "base", available: true },
  };
  assert.deepEqual(resolveSttResidency(live, "gguf", true), {
    model: "base",
    engine: "gguf",
  });
  assert.equal(resolveSttResidency({ gguf: { loaded_model: null } }, "gguf", true), null);
});

test("generation is claimed before the transcribe release is awaited", () => {
  assert.match(
    audioPageSource,
    /if \(busyRef\.current\) return;\s*busyRef\.current = "generating";\s*setBusy\("generating"\);[\s\S]{0,400}?const releaseInFlight = pendingTranscribeRelease\.current;\s*if \(releaseInFlight/,
  );
  assert.match(
    audioPageSource,
    /if \(releaseInFlight && !\(await releaseInFlight\)\) \{\s*release\(\);\s*setMode\("transcribe"\);/,
  );
});

test("a direct .gguf pick is a GGUF target even without a variant filename", () => {
  assert.equal(
    isGgufTtsTarget({ repoId: "/models/orpheus-3b-Q4_K_M.gguf" }),
    true,
  );
  assert.equal(
    isGgufTtsTarget({ repoId: "Orpheus TTS", loadId: "/m/x.GGUF" }),
    true,
  );
  assert.equal(isGgufTtsTarget({ repoId: "unsloth/orpheus-3b-0.1-ft-GGUF" }), true);
  assert.equal(
    isGgufTtsTarget({ repoId: "unsloth/orpheus", ggufFilename: "x-Q4.gguf" }),
    true,
  );
});

test("the catalog's own answer outranks the name heuristics", () => {
  assert.equal(
    isGgufTtsTarget({ repoId: "acme/voicebox", isGguf: true }),
    true,
  );
  assert.equal(
    isGgufTtsTarget({ repoId: "acme/voicebox-GGUF", isGguf: false }),
    true,
  );
  assert.equal(
    isGgufTtsTarget({ repoId: "acme/voicebox", isGguf: null }),
    false,
  );
});

test("a safetensors pick is not a GGUF target", () => {
  assert.equal(isGgufTtsTarget({ repoId: "unsloth/orpheus-3b-0.1-ft" }), false);
  assert.equal(isGgufTtsTarget({ repoId: "bosonai/higgs-tts-2-3b-base" }), false);
  assert.equal(isGgufTtsTarget({ repoId: "acme/ggufology" }), false);
});

test("a CPU GGUF audio load declares speculation off", () => {
  // An absent speculative_type resolves to "auto", which can attach a GPU drafter.
  assert.match(
    audioPageSource,
    /gpu_memory_mode: "manual" as const,\s*gpu_layers: 0,\s*speculative_type: "off" as const,/,
  );
});

test("selecting CPU never ejects a resident MiniMax, which cannot load on CPU", () => {
  const handler = audioPageSource.slice(
    audioPageSource.indexOf('const next = value === "cpu" ? "cpu" : "auto";'),
  );
  const guard = handler.indexOf('status?.audio_type === "minimax_music3"');
  const eject = handler.indexOf("handleEject()");
  assert.ok(guard > -1, "no MiniMax guard on the placement control");
  assert.ok(guard < eject, "the guard must return before the eject");
  assert.match(handler.slice(guard, eject), /return;/);
});

test("trained speech checkpoints are offered only on Speak and Music", () => {
  const host = readSrc("features/audio/audio-page.tsx");
  assert.match(
    host,
    /ttsWorkflow !== "speak" && ttsWorkflow !== "music"\s*\?\s*\[\]\s*:\s*trainedTtsModels\.filter\(/,
  );
});

test("the audio picker marks the main slot's loaded model and quant, not the chat model", () => {
  assert.deepEqual(
    audioLoadedSelection({
      active_model: "audio-cpp/audio.cpp-gguf/Qwen3-TTS-12Hz-0.6B-Base-GGUF",
      model_identifier: "audio-cpp/audio.cpp-gguf/Qwen3-TTS-12Hz-0.6B-Base-GGUF",
      gguf_variant: "Q8_0",
    }),
    { id: "audio-cpp/audio.cpp-gguf/Qwen3-TTS-12Hz-0.6B-Base-GGUF", variant: "Q8_0" },
  );
  // llama-server names a custom-folder GGUF by its file stem; the picker row uses the path.
  assert.deepEqual(
    audioLoadedSelection({
      active_model: "orpheus-3b-q4_k_m",
      model_identifier: "/models/orpheus/orpheus-3b-q4_k_m.gguf",
      gguf_variant: "Q4_K_M",
    }),
    { id: "/models/orpheus/orpheus-3b-q4_k_m.gguf", variant: "Q4_K_M" },
  );
  // A Hub model loaded from a cache snapshot keeps the repo id its row uses.
  assert.deepEqual(
    audioLoadedSelection({
      active_model: "unsloth/orpheus-3b-0.1-ft-GGUF",
      model_identifier:
        "/data/hf/hub/models--unsloth--orpheus-3b-0.1-ft-GGUF/snapshots/abc123",
      gguf_variant: "Q4_K_M",
    }),
    { id: "unsloth/orpheus-3b-0.1-ft-GGUF", variant: "Q4_K_M" },
  );
  assert.deepEqual(audioLoadedSelection({ active_model: null, gguf_variant: "Q8_0" }), {
    id: null,
    variant: null,
  });
  assert.deepEqual(audioLoadedSelection(null), { id: null, variant: null });
  assert.match(audioPageSource, /const speakLoaded = audioLoadedSelection\(status, ggufQuantLabel\)/);
  assert.match(audioPageSource, /mode === "speak"\s*\? \(speakLoaded\.id \?\? ""\)/);
  assert.match(
    audioPageSource,
    /loadedGgufVariantOverride=\{\s*mode === "speak" \? speakLoaded\.variant : undefined\s*\}/,
  );
  assert.match(audioPageSource, /: \(speakLoaded\.id \?\? undefined\)/);
});

test("a deleted model is forgotten only once the settled inventory lacks it", () => {
  const available = new Set(["hexgrad/kokoro-82m", "audio-cpp/audio.cpp-gguf"]);
  const settled = { settled: true, error: false, available };
  assert.equal(rememberedModelIsGone("hexgrad/Kokoro-82M", settled), false);
  assert.equal(rememberedModelIsGone("unsloth/orpheus-3b-0.1-ft", settled), true);
  assert.equal(
    rememberedModelIsGone("unsloth/orpheus-3b-0.1-ft", { ...settled, settled: false }),
    false,
  );
  assert.equal(
    rememberedModelIsGone("unsloth/orpheus-3b-0.1-ft", { ...settled, error: true }),
    false,
  );
  // An inventory without folder rows cannot tell an audio.cpp folder is gone.
  const qwenTts = "audio-cpp/audio.cpp-gguf/Qwen3-TTS-12Hz-0.6B-Base-GGUF";
  assert.equal(rememberedModelIsGone(qwenTts, settled), false);
  const withFolders = new Set([...available, "audio-cpp/audio.cpp-gguf/kokoro-82m-gguf"]);
  assert.equal(rememberedModelIsGone(qwenTts, { ...settled, available: withFolders }), true);
  assert.equal(
    rememberedModelIsGone(qwenTts, {
      ...settled,
      available: new Set([...withFolders, qwenTts.toLowerCase()]),
    }),
    false,
  );
  // Only a delete puts a model up for forgetting, so a load racing the inventory keeps it.
  assert.match(
    audioPageSource,
    /subscribeModelDeleted\(\(repoId\) => \{\s*deletedModelsRef\.current\.set\(repoId\.toLowerCase\(\), Date\.now\(\)\);/,
  );
  assert.match(audioPageSource, /if \(rememberedModelIsGone\(id, inventory\)\) forgetModel\(id\);/);
});

test("a delete marker is spent once a settled listing fetched after the delete was judged", () => {
  // A kept package marker forgot a folder downloaded again later, before its listing arrived.
  const deletedAt = 1_000;
  const markers = new Map([["audio-cpp/audio.cpp-gguf", deletedAt]]);
  const settled = { settled: true, error: false };
  assert.deepEqual(settledDeleteMarkers(markers, { ...settled, refreshStartedAt: deletedAt - 1 }), []);
  assert.deepEqual(settledDeleteMarkers(markers, { ...settled, refreshStartedAt: null }), []);
  assert.deepEqual(
    settledDeleteMarkers(markers, { settled: false, error: false, refreshStartedAt: deletedAt + 1 }),
    [],
  );
  assert.deepEqual(
    settledDeleteMarkers(markers, { settled: true, error: true, refreshStartedAt: deletedAt + 1 }),
    [],
  );
  // A fetch sent in the delete's own millisecond may still have read the old cache.
  assert.deepEqual(settledDeleteMarkers(markers, { ...settled, refreshStartedAt: deletedAt }), []);
  assert.deepEqual(settledDeleteMarkers(markers, { ...settled, refreshStartedAt: deletedAt + 1 }), [
    "audio-cpp/audio.cpp-gguf",
  ]);
  assert.match(
    audioPageSource,
    /for \(const repoId of settledDeleteMarkers\(deleted, inventory\)\) \{\s*deleted\.delete\(repoId\);/,
  );
  assert.match(audioPageSource, /refreshStartedAt: modelInventory\.hubCacheRefreshStartedAt,/);
  assert.match(
    audioPageSource,
    /useHubInventory\(\{\s*kind: "models",\s*includeUmbrellaFolders: true,\s*\}\)/,
  );
});

function deleteForgetReplay(remembered: Record<string, string>, available: Set<string>) {
  const markers = new Map<string, number>();
  const forgotten: string[] = [];
  let now = 1_000;
  let listing = { available, refreshStartedAt: 0 as number | null };
  const effect = () => {
    const inventory = { settled: true, error: false, ...listing };
    for (const id of new Set(Object.values(remembered))) {
      if (![...markers.keys()].some((repoId) => deleteCoversRememberedModel(repoId, id))) continue;
      if (!rememberedModelIsGone(id, inventory)) continue;
      forgotten.push(id);
      for (const [workflow, value] of Object.entries(remembered)) {
        if (value === id) delete remembered[workflow];
      }
    }
    for (const repoId of settledDeleteMarkers(markers, inventory)) markers.delete(repoId);
  };
  return {
    forgotten,
    markers,
    remembered,
    deleteModel(repoId: string) {
      now += 10;
      markers.set(repoId.toLowerCase(), now);
      effect();
    },
    render(next: Set<string>, refresh: "local" | "hub-cache" | "stale-hub-cache") {
      now += 10;
      listing = {
        available: next,
        refreshStartedAt:
          refresh === "hub-cache"
            ? now
            : refresh === "stale-hub-cache"
              ? now - 100
              : listing.refreshStartedAt,
      };
      effect();
    },
  };
}

test("the local listing landing first keeps a delete marker until the Hub cache fetch lands", () => {
  const gguf = "unsloth/orpheus-3b-0.1-ft-GGUF";
  const local = "/models/other";
  const replay = deleteForgetReplay({ speak: gguf }, new Set([gguf.toLowerCase(), local]));
  replay.deleteModel(gguf);
  // localModels is not debounced, so its fresh rows land beside the old Hub cache rows.
  replay.render(new Set([gguf.toLowerCase(), local]), "local");
  assert.equal(replay.markers.size, 1);
  replay.render(new Set([local]), "hub-cache");
  assert.deepEqual(replay.forgotten, [gguf]);
  assert.equal(replay.markers.size, 0);
});

test("a Hub cache fetch sent before the delete does not spend its marker", () => {
  const pkg = "audio-cpp/audio.cpp-gguf";
  const folder = `${pkg}/Kokoro-82M-GGUF`;
  const replay = deleteForgetReplay({ speak: folder }, new Set([pkg, folder.toLowerCase()]));
  replay.deleteModel(pkg);
  replay.render(new Set([pkg, folder.toLowerCase()]), "stale-hub-cache");
  assert.equal(replay.markers.size, 1);
  replay.render(new Set(), "hub-cache");
  assert.deepEqual(replay.forgotten, [folder]);
});

test("deleting one audio.cpp folder forgets it while its package keeps other folders", () => {
  const pkg = "audio-cpp/audio.cpp-gguf";
  const kokoro = `${pkg}/Kokoro-82M-GGUF`;
  const qwen = `${pkg}/Qwen3-TTS-12Hz-0.6B-Base-GGUF`;
  const replay = deleteForgetReplay(
    { speak: kokoro, clone: qwen },
    new Set([pkg, kokoro.toLowerCase(), qwen.toLowerCase()]),
  );
  replay.deleteModel(kokoro);
  replay.render(new Set([pkg, qwen.toLowerCase()]), "hub-cache");
  assert.deepEqual(replay.forgotten, [kokoro]);
  assert.deepEqual(replay.remembered, { clone: qwen });
});

test("a remembered Hub repo the inventory no longer lists is not offered, but kept", () => {
  const settled = { settled: true, error: false, available: new Set(["hexgrad/kokoro-82m"]) };
  assert.equal(rememberedModelUnavailable("hexgrad/Kokoro-82M", settled), false);
  // Deleted from the Hub while the Audio page was closed.
  assert.equal(rememberedModelUnavailable("unsloth/orpheus-3b-0.1-ft", settled), true);
  assert.equal(
    rememberedModelUnavailable("unsloth/orpheus-3b-0.1-ft", { ...settled, settled: false }),
    false,
  );
  // Trained checkpoints and local folders are not listed by repo id.
  assert.equal(rememberedModelUnavailable("/home/me/outputs/tts-checkpoint", settled), false);
  assert.equal(
    rememberedModelUnavailable("audio-cpp/audio.cpp-gguf/Qwen3-TTS-12Hz-0.6B-Base-GGUF", settled),
    false,
  );
  assert.match(
    audioPageSource,
    /rememberedPageModel &&\s*!rememberedModelUnavailable\(rememberedPageModel, \{/,
  );
});

test("deleting the audio.cpp package forgets the folders remembered from it", () => {
  const qwenTts = "audio-cpp/audio.cpp-gguf/Qwen3-TTS-12Hz-0.6B-Base-GGUF";
  assert.equal(deleteCoversRememberedModel("audio-cpp/audio.cpp-gguf", qwenTts), true);
  assert.equal(deleteCoversRememberedModel(qwenTts, qwenTts.toUpperCase()), true);
  assert.equal(deleteCoversRememberedModel("hexgrad/Kokoro-82M", "hexgrad/Kokoro-82M"), true);
  assert.equal(deleteCoversRememberedModel("hexgrad/Kokoro", "hexgrad/Kokoro-82M"), false);
  assert.equal(deleteCoversRememberedModel("audio-cpp/audio.cpp-gguf", "unsloth/orpheus"), false);
  const settled = { settled: true, error: false };
  // The package repo is gone, so is every folder in it.
  assert.equal(
    rememberedModelIsGone(qwenTts, { ...settled, available: new Set(["hexgrad/kokoro-82m"]) }),
    true,
  );
  assert.equal(
    rememberedModelIsGone(qwenTts, {
      ...settled,
      available: new Set(["audio-cpp/audio.cpp-gguf"]),
    }),
    false,
  );
  assert.match(
    audioPageSource,
    /\[\.\.\.deleted\.keys\(\)\]\.some\(\(repoId\) =>\s*deleteCoversRememberedModel\(repoId, id\),?\s*\)/,
  );
});

test("Eject is offered only for a resident Transcribe model, and never while loading or unloading", () => {
  const idle = { busy: null, hasValue: true, showLastPageModel: false } as const;
  assert.equal(audioEjectAvailable({ ...idle, mode: "transcribe", sttReady: true }), true);
  // After an unload the selector still shows the last model; Eject there released nothing.
  assert.equal(audioEjectAvailable({ ...idle, mode: "transcribe", sttReady: false }), false);
  assert.equal(audioEjectAvailable({ ...idle, mode: "speak", sttReady: false }), true);
  assert.equal(
    audioEjectAvailable({ ...idle, mode: "speak", sttReady: false, busy: "loading" }),
    false,
  );
  assert.equal(
    audioEjectAvailable({ ...idle, mode: "transcribe", sttReady: true, busy: "unloading" }),
    false,
  );
  assert.equal(
    audioEjectAvailable({ ...idle, mode: "speak", sttReady: false, busy: "generating" }),
    true,
  );
  assert.equal(
    audioEjectAvailable({ ...idle, mode: "transcribe", sttReady: true, busy: "transcribing" }),
    true,
  );
  assert.equal(
    audioEjectAvailable({ ...idle, mode: "speak", sttReady: false, hasValue: false }),
    false,
  );
  assert.equal(
    audioEjectAvailable({ ...idle, mode: "speak", sttReady: false, showLastPageModel: true }),
    false,
  );
});

test("a legacy dictation key or other casing still marks the Transcribe row ready", () => {
  const row = "audio-cpp/audio.cpp-gguf/Qwen3-ASR-0.6B-GGUF";
  const ready = (loaded: string, selected = row) =>
    sttSelectionReady(
      selected,
      loaded,
      sttSidecarKeyFor,
      "audiocpp",
      "audiocpp",
      sttRepoIdForSidecarKey,
    );
  assert.equal(ready("audiocpp-qwen3-asr-0.6b"), true);
  assert.equal(ready(row.toLowerCase()), true);
  assert.equal(ready(row), true);
  assert.equal(ready("audio-cpp/audio.cpp-gguf/Qwen3-ASR-1.7B-GGUF"), false);
  assert.equal(ready("audiocpp-qwen3-asr-1.7b"), false);
  // Without the mapping (older callers) only the exact key matches.
  assert.equal(
    sttSelectionReady(row, "audiocpp-qwen3-asr-0.6b", sttSidecarKeyFor, "audiocpp", "audiocpp"),
    false,
  );
  // An engine mismatch is still not ready.
  assert.equal(
    sttSelectionReady(
      row,
      "audiocpp-qwen3-asr-0.6b",
      sttSidecarKeyFor,
      "transformers",
      "audiocpp",
      sttRepoIdForSidecarKey,
    ),
    false,
  );
  // Reconcile keeps the picked row instead of swapping it for the legacy key's id.
  assert.equal(
    reconcileSttSelection({
      selectedRepo: row,
      loadedModel: "audiocpp-qwen3-asr-0.6b",
      loadedEngine: "audiocpp",
      preservePending: false,
      sidecarKeyFor: sttSidecarKeyFor,
      repoIdForSidecarKey: sttRepoIdForSidecarKey,
      engineForRepo: sttEngineForRepoId,
    }),
    row,
  );
});

test("a GGUF repo without a -GGUF suffix keeps the engine it was picked with", () => {
  const repo = "someorg/whisper-quant";
  // Re-derived from the id alone it resolves to Transformers, so it never showed ready.
  assert.equal(sttEngineForRepoId(repo), "transformers");
  const engines = new Map([[repo, sttEngineForRepoId(repo, true)]]);
  const engineFor = (id: string) => engines.get(id) ?? sttEngineForRepoId(id);
  assert.equal(engineFor(repo), "audiocpp");
  assert.equal(
    sttSelectionReady(repo, repo, sttSidecarKeyFor, engineFor(repo), "audiocpp"),
    true,
  );
  assert.equal(
    reconcileSttSelection({
      selectedRepo: repo,
      loadedModel: repo,
      loadedEngine: "audiocpp",
      preservePending: false,
      sidecarKeyFor: sttSidecarKeyFor,
      repoIdForSidecarKey: sttRepoIdForSidecarKey,
      engineForRepo: engineFor,
    }),
    repo,
  );
});

test("an eject counts as done unless the backend says it kept the model", () => {
  assert.equal(sttEjectSucceeded(true), true);
  assert.equal(sttEjectSucceeded(undefined), true);
  assert.equal(sttEjectSucceeded(false), false);
});

test("reconcile keeps the same repo id when only the resident engine changed", () => {
  // The hook therefore has to adopt the engine without waiting for the id to change.
  const repo = "someorg/whisper-quant";
  assert.equal(
    reconcileSttSelection({
      selectedRepo: repo,
      loadedModel: repo,
      loadedEngine: "audiocpp",
      preservePending: false,
      sidecarKeyFor: sttSidecarKeyFor,
      repoIdForSidecarKey: sttRepoIdForSidecarKey,
      engineForRepo: () => "transformers",
    }),
    repo,
  );
});

const chatPrimary = {
  active_model: "unsloth/Qwen3-1.7B-GGUF",
  model_identifier: "unsloth/Qwen3-1.7B-GGUF",
  gguf_variant: "UD-Q4_K_XL",
  is_audio: false,
  loading: [],
  loaded: ["unsloth/Qwen3-1.7B-GGUF"],
  serving: ["unsloth/Qwen3-1.7B-GGUF", "audio-cpp/audio.cpp-gguf/Kokoro-82M-GGUF"],
  serving_checkpoints: ["unsloth/Qwen3-1.7B-GGUF", ""],
} as unknown as import("../src/features/chat/types/api.ts").InferenceStatusResponse;
const kokoroSlot = {
  ...chatPrimary,
  active_model: "audio-cpp/audio.cpp-gguf/Kokoro-82M-GGUF",
  model_identifier: "audio-cpp/audio.cpp-gguf/Kokoro-82M-GGUF",
  is_audio: true,
  audio_type: "audiocpp_tts",
};

test("the Audio page finds its speech model beside the chat model", async () => {
  const probed: string[] = [];
  const view = await describeAudioSlot(chatPrimary, async (id) => {
    probed.push(id);
    return kokoroSlot;
  });
  assert.deepEqual(probed, ["audio-cpp/audio.cpp-gguf/Kokoro-82M-GGUF"]);
  assert.equal(view.status.active_model, "audio-cpp/audio.cpp-gguf/Kokoro-82M-GGUF");
  assert.equal(view.slotModel, "audio-cpp/audio.cpp-gguf/Kokoro-82M-GGUF");
});

test("a primary speech model is used as is, without probing", async () => {
  const view = await describeAudioSlot(kokoroSlot, async () => {
    throw new Error("must not probe");
  });
  assert.equal(view.status, kokoroSlot);
  assert.equal(view.slotModel, null);
});

test("with only the chat model loaded, the Audio page shows no model to eject", async () => {
  // An id not in a slot answers with the primary; a failed probe counts as nothing.
  for (const probe of [async () => chatPrimary, async () => Promise.reject(new Error("x"))]) {
    const view = await describeAudioSlot(chatPrimary, probe);
    assert.equal(view.status.active_model, null);
    assert.equal(view.status.is_audio, false);
    assert.equal(view.status.gguf_variant, null);
    assert.equal(view.slotModel, null);
    // The rest of the status (memory mode, serving list) stays.
    assert.deepEqual(view.status.serving, chatPrimary.serving);
  }
});

test("a new speech load replaces only another speech model", () => {
  assert.equal(audioModelToReplace(kokoroSlot, "pocket"), kokoroSlot.active_model);
  assert.equal(audioModelToReplace(kokoroSlot, kokoroSlot.active_model as string), null);
  assert.equal(audioModelToReplace(chatPrimary, "pocket"), null);
  assert.equal(audioModelToReplace(null, "pocket"), null);
});

test("a speech model kept after the chat model was ejected is still found", async () => {
  // A kept model is never promoted, so the primary is empty and only the slot serves.
  const emptyPrimary = {
    ...chatPrimary,
    active_model: null,
    model_identifier: null,
    gguf_variant: null,
    loaded: [],
    serving: ["audio-cpp/audio.cpp-gguf/Kokoro-82M-GGUF"],
    serving_checkpoints: [""],
  };
  const probed: string[] = [];
  const view = await describeAudioSlot(emptyPrimary, async (id) => {
    probed.push(id);
    return kokoroSlot;
  });
  assert.deepEqual(probed, ["audio-cpp/audio.cpp-gguf/Kokoro-82M-GGUF"]);
  assert.equal(view.slotModel, "audio-cpp/audio.cpp-gguf/Kokoro-82M-GGUF");
  assert.equal(audioModelToReplace(view.status, "pocket"), kokoroSlot.active_model);
});

test("a kept local speech model is routed by its path, not its short name", async () => {
  // The status names a custom-folder GGUF by its file stem; serving_checkpoints has the path.
  const primary = {
    ...chatPrimary,
    serving: ["unsloth/Qwen3-1.7B-GGUF", "MyVoice"],
    serving_checkpoints: ["unsloth/Qwen3-1.7B-GGUF", "/models/custom/MyVoice.gguf"],
  };
  const view = await describeAudioSlot(primary, async () => ({
    ...kokoroSlot,
    active_model: "MyVoice",
  }));
  assert.equal(view.slotModel, "/models/custom/MyVoice.gguf");
  assert.equal(view.slotLabel, "MyVoice");
  assert.equal(view.status.active_model, "MyVoice");
});

test("a local speech model is replaced by its path, not its short name", () => {
  // Loaded first, it is the active model: model_identifier holds the path unload needs.
  const local = {
    ...kokoroSlot,
    active_model: "MyVoice",
    model_identifier: "/models/custom/MyVoice.gguf",
  };
  assert.equal(audioModelToReplace(local, "pocket"), "/models/custom/MyVoice.gguf");
  assert.equal(audioModelToReplace(local, "/models/custom/MyVoice.gguf"), null);
  assert.equal(audioModelToReplace(local, "MyVoice"), null);
});

const restoreDefaults = {
  hf_token: null,
  max_seq_length: 4096,
  audio_device: "auto" as const,
};

test("a failed speech switch reloads the replaced model with the request that loaded it", () => {
  const loaded = {
    model_path: "audio-cpp/audio.cpp-gguf/Kokoro-82M-GGUF",
    load_request_id: "first",
    force_cancel_active: true,
    hf_token: "hf_x",
    max_seq_length: 2048,
    load_in_4bit: false,
    is_lora: false,
    gguf_variant: "kokoro-82m-q8_0.gguf",
    trust_remote_code: true,
    approved_remote_code_fingerprint: "abc",
    alongside: true,
    audio_device: "cpu" as const,
  };
  const request = audioRestoreRequest(
    kokoroSlot,
    "audio-cpp/audio.cpp-gguf/Kokoro-82M-GGUF",
    loaded,
    restoreDefaults,
  );
  assert.deepEqual(
    { ...request, load_request_id: undefined },
    { ...loaded, load_request_id: undefined, force_cancel_active: false },
  );
  assert.notEqual(request.load_request_id, "first");
});

test("a failed speech switch reloads a model loaded before the page was opened from its status", () => {
  const status = { ...kokoroSlot, gguf_variant: "kokoro-82m-q8_0.gguf" };
  const other = {
    model_path: "audio-cpp/audio.cpp-gguf/KittenTTS-GGUF",
    hf_token: null,
    max_seq_length: 2048,
    load_in_4bit: false,
    is_lora: false,
    trust_remote_code: true,
  };
  for (const lastLoad of [null, other]) {
    const request = audioRestoreRequest(
      status,
      "audio-cpp/audio.cpp-gguf/Kokoro-82M-GGUF",
      lastLoad,
      restoreDefaults,
    );
    assert.equal(
      request.model_path,
      "audio-cpp/audio.cpp-gguf/Kokoro-82M-GGUF",
    );
    assert.equal(request.gguf_variant, "kokoro-82m-q8_0.gguf");
    assert.equal(request.alongside, true);
    assert.equal(request.max_seq_length, 4096);
    assert.equal(request.audio_device, "auto");
    assert.equal(request.trust_remote_code, false);
    assert.equal(request.force_cancel_active, false);
    assert.ok(request.load_request_id);
  }
});

test("a status-only rollback keeps the resident model's custom-code trust and RAM placement", () => {
  const status = {
    ...kokoroSlot,
    is_gguf: true,
    resident_on_gpu: false,
    inference: { trust_remote_code: true },
  };
  const request = audioRestoreRequest(
    status,
    "audio-cpp/audio.cpp-gguf/Kokoro-82M-GGUF",
    null,
    restoreDefaults,
  );
  assert.equal(request.trust_remote_code, true);
  assert.equal(request.gpu_memory_mode, "manual");
  assert.equal(request.gpu_layers, 0);
  assert.equal(request.speculative_type, "off");
  assert.equal(
    audioRestoreRequest(
      { ...status, requested_context_length: 2048 },
      "audio-cpp/audio.cpp-gguf/Kokoro-82M-GGUF",
      null,
      restoreDefaults,
    ).max_seq_length,
    2048,
  );
  const onGpu = audioRestoreRequest(
    { ...status, resident_on_gpu: true, inference: null },
    "audio-cpp/audio.cpp-gguf/Kokoro-82M-GGUF",
    null,
    restoreDefaults,
  );
  assert.equal(onGpu.trust_remote_code, false);
  assert.equal(onGpu.gpu_layers, undefined);
});

test("a failed switch from a local speech model reloads it by its path", () => {
  const local = {
    ...kokoroSlot,
    active_model: "MyVoice",
    model_identifier: "/models/custom/MyVoice.gguf",
  };
  const loaded = {
    model_path: "/models/custom/MyVoice.gguf",
    hf_token: null,
    max_seq_length: 2048,
    load_in_4bit: false,
    is_lora: false,
  };
  assert.equal(
    audioRestoreRequest(
      local,
      "/models/custom/MyVoice.gguf",
      loaded,
      restoreDefaults,
    ).max_seq_length,
    2048,
  );
  assert.equal(
    audioRestoreRequest(
      local,
      "/models/custom/MyVoice.gguf",
      null,
      restoreDefaults,
    ).model_path,
    "/models/custom/MyVoice.gguf",
  );
});

test("a kept speech model sharing the chat model's short name is still found", async () => {
  // Two local GGUFs with one file stem: the server keeps them apart by checkpoint.
  const primary = {
    ...chatPrimary,
    active_model: "Voice",
    model_identifier: "/models/chat/Voice.gguf",
    serving: ["Voice", "Voice"],
    serving_checkpoints: ["/models/chat/Voice.gguf", "/models/tts/Voice.gguf"],
  };
  const probed: string[] = [];
  const view = await describeAudioSlot(primary, async (id) => {
    probed.push(id);
    return { ...kokoroSlot, active_model: "Voice", model_identifier: id };
  });
  assert.deepEqual(probed, ["/models/tts/Voice.gguf"]);
  assert.equal(view.slotModel, "/models/tts/Voice.gguf");
});

test("Speak can use an MLX chat decoder without replacing the chat or a dedicated voice", async () => {
  const chat = {
    ...chatPrimary,
    active_model: "LiquidAI/LFM3-Audio-2B-MLX-4bit",
    model_identifier: "LiquidAI/LFM3-Audio-2B-MLX-4bit",
    is_mlx: true,
    audio_type: "audio_vlm",
    speaks: true,
    audio_workflows: ["speak"],
    serving: [],
    serving_checkpoints: [],
  };
  assert.equal(chatModelReadsAloud(chat), true);
  assert.equal(chatModelReadsAloud({ ...chat, audio_workflows: [] }), false);
  assert.equal(chatModelReadsAloud({ ...chat, speaks: false }), false);
  assert.equal(audioModelToReplace(chat, "another voice"), null);
  const primary = await describeAudioSlot(chat, async () => assert.fail());
  assert.equal(primary.status.active_model, chat.active_model);
  assert.equal(primary.slotModel, null);
  const kept = await describeAudioSlot(
    { ...chatPrimary, serving: [chat.active_model], serving_checkpoints: [] },
    async () => chat,
  );
  assert.equal(kept.slotModel, chat.active_model);
  const dedicated = await describeAudioSlot(
    { ...chat, serving: [kokoroSlot.active_model] },
    async () => kokoroSlot,
  );
  assert.equal(dedicated.slotModel, kokoroSlot.active_model);
  const pick = { isMac: true, isGguf: false, ggufSibling: null };
  assert.equal(macTtsPickAction({ ...pick, mlxSpeech: true }), "allow");
  assert.equal(macTtsPickAction(pick), "reject");
});

test("Speak routes to the selected chat decoder even when the primary also speaks", async () => {
  const primary = {
    ...chatPrimary,
    active_model: "LFM3-Audio",
    model_identifier: "LFM3-Audio",
    audio_type: "audio_vlm",
    speaks: true,
    audio_workflows: ["speak"],
    serving: ["LFM3-Audio", "LFM3-Omni"],
    serving_checkpoints: ["LFM3-Audio", "/models/LFM3-Omni"],
  };
  const omni = {
    ...primary,
    active_model: "LFM3-Omni",
    model_identifier: "/models/LFM3-Omni",
  };
  const selected = await describeAudioSlot(primary, async () => omni, omni.model_identifier);
  assert.equal(selected.status, omni);
  assert.equal(selected.slotModel, omni.model_identifier);
  assert.equal(selected.slotLabel, omni.active_model);
  const switchedBack = await describeAudioSlot(primary, async () => omni, primary.model_identifier);
  assert.equal(switchedBack.slotModel, null);
  assert.equal(switchedBack.status, primary);
  const gone = await describeAudioSlot(primary, async () => primary, omni.model_identifier);
  assert.equal(gone.slotModel, null);
});

test("picking another variant of an audio.cpp folder replaces the resident variant", () => {
  const moss = "audio-cpp/audio.cpp-gguf/MossFormer2-GGUF";
  const single = { ...kokoroSlot, active_model: moss, model_identifier: moss, audio_type: "audiocpp_sep", gguf_variant: "sr-48k/F16" };
  assert.equal(audioModelToReplace(single, moss, "se-48k/F32"), moss);
  assert.equal(audioModelToReplace(single, moss, "sr-48k/F16"), null);
  assert.equal(audioModelToReplace(single, moss, "F16"), null);
  assert.equal(audioModelToReplace({ ...single, gguf_variant: "F16" }, moss, "SR-48K/f16"), null);
  assert.equal(audioModelToReplace(single, moss, "ss-16k/F16"), moss);
  assert.equal(audioModelToReplace({ ...single, gguf_variant: "BF16" }, moss, "F16"), moss);
  const twin = { ...single, model_identifier: `${moss}:sr-48k/F16` };
  assert.equal(audioModelToReplace(twin, moss, "se-48k/F32"), `${moss}:sr-48k/F16`);
  assert.equal(audioModelToReplace(twin, moss, "sr-48k/F16"), null);
  assert.equal(audioModelToReplace({ ...single, audio_type: "snac", gguf_variant: "Q4_K_M" }, moss, "Q8_0"), null);
});

test("the loaded file wins over an ambiguous variant suffix on switch and rollback", () => {
  const id = "audio-cpp/audio.cpp-gguf/VoxCPM2-GGUF";
  const file = "VoxCPM2-GGUF/vox-orig.gguf";
  const other = "VoxCPM2-GGUF/finetune/vox-orig.gguf";
  const status = { ...kokoroSlot, active_model: id, model_identifier: id, audio_type: "audiocpp_tts", gguf_variant: "orig", audio_gguf_file: file };
  assert.equal(audioModelToReplace(status, id, "finetune/orig", other), id);
  assert.equal(audioModelToReplace(status, id, "orig", file), null);
  const last = { ...restoreDefaults, model_path: id, gguf_variant: other, load_in_4bit: false, is_lora: false };
  assert.equal(audioRestoreRequest(status, id, last, restoreDefaults, "finetune/orig").gguf_variant, file);
  assert.equal(audioRestoreRequest(status, id, null, restoreDefaults).gguf_variant, file);
});

test("the Audio page stays on the model just loaded when others are kept", async () => {
  const moss = "audio-cpp/audio.cpp-gguf/MossFormer2-GGUF";
  const slot = (variant: string) => ({ ...kokoroSlot, active_model: moss, model_identifier: `${moss}:${variant}`, audio_type: "audiocpp_sep", gguf_variant: variant });
  const kokoro = kokoroSlot.active_model as string;
  const slots: Record<string, typeof kokoroSlot> = {
    [kokoro]: kokoroSlot,
    [`${moss}:se-48k/F32`]: slot("se-48k/F32"),
    [`${moss}:ss-16k/F16`]: slot("ss-16k/F16"),
  };
  const chat = { ...chatPrimary, serving: [chatPrimary.active_model as string, kokoro, moss, moss], serving_checkpoints: [chatPrimary.active_model as string, ...Object.keys(slots)] };
  const probe = async (id: string) => slots[id] ?? chat;
  for (const id of Object.keys(slots))
    assert.equal((await describeAudioSlot(chat, probe, id)).slotModel, id);
  assert.equal((await describeAudioSlot(chat, probe, "gone/model")).slotModel, kokoro);

  const twin = { ...slot("sr-48k/F16"), serving: [moss, moss], serving_checkpoints: [`${moss}:sr-48k/F16`, `${moss}:se-48k/F32`] };
  const raced = await describeAudioSlot(twin, async () => ({ ...twin, model_identifier: moss }), `${moss}:se-48k/F32`);
  assert.equal(raced.slotModel, null);

  const path = "/models/tts/orpheus.gguf";
  slots[path] = { ...kokoroSlot, active_model: "orpheus", model_identifier: path, gguf_variant: "Q8_0" };
  const local = { ...chat, serving: [...(chat.serving ?? []), "orpheus"], serving_checkpoints: [...(chat.serving_checkpoints ?? []), path] };
  assert.equal((await describeAudioSlot(local, probe, `${path}:Q8_0`)).slotModel, path);

  const main = { ...slot("ss-16k/F16"), model_identifier: moss, serving: [moss, kokoro], serving_checkpoints: [moss, kokoro] };
  assert.equal((await describeAudioSlot(main, probe, `${moss}:ss-16k/F16`)).slotModel, null);
  assert.equal((await describeAudioSlot(main, async () => kokoroSlot, kokoro)).slotModel, kokoro);
});

test("Eject names the audio.cpp variant shown, and any other model as before", () => {
  const moss = "audio-cpp/audio.cpp-gguf/MossFormer2-GGUF";
  const twin = { ...kokoroSlot, active_model: moss, model_identifier: `${moss}:sr-48k/F16`, audio_type: "audiocpp_sep" };
  assert.equal(audioEjectId(twin), `${moss}:sr-48k/F16`);
  const local = { ...twin, active_model: "Orpheus", model_identifier: "/models/Orpheus:Q4_K_M", audio_type: "snac" };
  assert.equal(audioEjectId(local), "Orpheus");
});

test("audio.cpp rollback restores the resident variant with a bare model_path", () => {
  const moss = "audio-cpp/audio.cpp-gguf/MossFormer2-GGUF";
  const resident = { ...kokoroSlot, active_model: moss, model_identifier: `${moss}:se-48k/F32`, audio_type: "audiocpp_sep", gguf_variant: "se-48k/F32" };
  const otherLoad = { model_path: moss, hf_token: "hf_x", max_seq_length: 2048, load_in_4bit: false, is_lora: false, gguf_variant: "mossformer2-sr-48k-f16.gguf" };
  const req = audioRestoreRequest(resident, `${moss}:se-48k/F32`, otherLoad, restoreDefaults, "sr-48k/F16");
  assert.equal(req.model_path, moss);
  assert.equal(req.gguf_variant, "se-48k/F32");
  const sameLoad = { ...otherLoad, gguf_variant: "mossformer2-se-48k-f32.gguf" };
  const reused = audioRestoreRequest(resident, `${moss}:se-48k/F32`, sameLoad, restoreDefaults, "se-48k/F32");
  assert.equal(reused.model_path, moss);
  assert.equal(reused.gguf_variant, "mossformer2-se-48k-f32.gguf");
  assert.equal(reused.max_seq_length, 2048);

  const standalone = { ...kokoroSlot, active_model: "Zyphra/ZONOS3-Mini", model_identifier: "Zyphra/ZONOS3-Mini:Q8_0", audio_type: "audiocpp_tts", gguf_variant: "Q8_0" };
  const restored = audioRestoreRequest(standalone, "Zyphra/ZONOS3-Mini:Q8_0", null, restoreDefaults);
  assert.equal(restored.model_path, "Zyphra/ZONOS3-Mini");
  assert.equal(restored.gguf_variant, "Q8_0");
  const local = { ...standalone, active_model: "Orpheus", model_identifier: "/m/orpheus:Q4_K_M", audio_type: "snac", gguf_variant: "Q4_K_M" };
  const kept = audioRestoreRequest(local, "/m/orpheus:Q4_K_M", { ...otherLoad, model_path: "/m/orpheus", gguf_variant: "Q8_0" }, restoreDefaults, "Q8_0");
  assert.deepEqual([kept.model_path, kept.gguf_variant], ["/m/orpheus:Q4_K_M", "Q4_K_M"]);
  const hub = { ...local, active_model: "org/Orpheus", model_identifier: "org/Orpheus" };
  const last = { ...otherLoad, model_path: "org/Orpheus", gguf_variant: "Q8_0" };
  assert.equal(audioRestoreRequest(hub, "org/Orpheus", last, restoreDefaults, "Q8_0").gguf_variant, "Q8_0");
});
