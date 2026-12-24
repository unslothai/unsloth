// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The store directly: the feature barrel imports back here through the dictation dispatcher.
import { encodeWav } from "@/features/chat/adapters/pcm-recorder";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import {
  createBargeGate,
  resetBargeGate,
  stepBargeGate,
} from "@/features/chat/voice/barge-gate";
import {
  isBackchannel,
  joinTurn,
  looksUnfinished,
} from "@/features/chat/voice/turn-complete";
import {
  VadUnavailableError,
  detectSpeech,
  loadVadModel,
  markVadUnavailable,
  vadUnavailable,
} from "@/features/chat/voice/vad-client";
import {
  getVoiceMode,
  voiceOffEpoch,
  isVoicePlaybackActive,
  onVoiceOff,
  requestVoiceBargeAbort,
  requestVoiceBargeIn,
  requestVoiceResume,
  registerVoiceSessionEnd,
  requestVoiceSubmit,
  voiceLoopSupported,
} from "@/features/chat/voice/voice-loop-bridge";
import { requestSttDownload } from "@/features/settings/stores/stt-download-prompt-store";
import { useVoiceSettingsStore } from "@/features/settings/stores/voice-settings-store";
import { toast } from "@/lib/toast";
import type { DictationAdapter } from "@assistant-ui/react";
import { SttModelNotDownloadedError } from "./stt-errors";
import {
  loadSttModel,
  transcribeAudioBlob,
} from "./studio-model-dictation-adapter";
import { isMissingDeviceError } from "./studio-web-speech-dictation-adapter";

const SILENCE_RMS = 0.012;
const SPEECH_RMS = 0.02;
const SILENCE_HANG_MS = 1000;
const CONTINUATION_HANG_MS = 1800;
const CONTINUATION_FLUSH_MS = 4000;
const CONTINUATION_MAX_MS = 20000;
const MAX_UTTERANCE_MS = 30000;
const NO_SPEECH_TIMEOUT_MS = 8000;
const MIN_SPEECH_MS = 350;
const BARGE_PREROLL_MS = 600;
const BARGE_UNCONFIRMED_MS = 450;
const BARGE_CONFIRMED_MS = 250;
const VAD_MIN_SPEECH_MS = 300;
// The probe clip holds only ~BARGE_CONFIRMED_MS of voice: the full bar always failed it.
const BARGE_VAD_MIN_SPEECH_MS = 200;
// The reply pauses before the detector answers; one slower than this counts as speech.
const BARGE_VAD_WAIT_MS = 300;
const SILENCE_PAD_MS = 200;
const REVEAL_CHAR_MS = 12;
const REVEAL_MAX_MS = 1000;

type AudioContextCtor = typeof AudioContext;

const vadModel = () => useChatRuntimeStore.getState().selectedVadModelId;
const vadDisabled = () => vadUnavailable(vadModel(), voiceOffEpoch());
const disableVad = (model: string) => markVadUnavailable(model, voiceOffEpoch());

const getAudioContextCtor = (): AudioContextCtor | undefined => {
  if (typeof window === "undefined") return undefined;
  return (
    window.AudioContext ??
    (window as unknown as { webkitAudioContext?: AudioContextCtor })
      .webkitAudioContext
  );
};

function isHallucinatedTranscript(text: string): boolean {
  const words = text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s]/gu, " ")
    .split(/\s+/)
    .filter(Boolean);
  if (words.length < 6) return false;
  return new Set(words).size / words.length < 0.3;
}

let heldTurn: { text: string; at: number } | null = null;
// The fragment cut into the reply: the next session resumes it as a barge-in, not via the reset barge gate.
let heldFromBarge = false;

let voiceBoxText = "";

export function voiceWroteBox(text: string): boolean {
  return text.trim() !== "" && text.trim() === voiceBoxText.trim();
}

// The box minus this loop's last transcript, or null when that transcript is not its tail:
// dictation prepends a typed draft, so a held fragment sits after it and must go before re-arming.
export function voiceTextReleaser(): () => void {
  const said = voiceBoxText;
  return () => {
    if (voiceBoxText === said) voiceBoxText = "";
  };
}

export function withoutVoiceText(text: string): string | null {
  const said = voiceBoxText.trim();
  const box = text.trimEnd();
  if (!said || !box.endsWith(said)) return null;
  const before = box.slice(0, box.length - said.length);
  // Only a whole tail: a typed word that merely ends in the same letters stays.
  if (before && !/\s$/.test(before)) return null;
  return before.trimEnd();
}

// Bumped by clearHeldTurn (voice off, thread switch): a recording still in STT belongs to the turn it cleared.
let heldEpoch = 0;

let utterancesPending = 0;
// Hearing ends before VAD and STT run: the coalesced reply must still wait for this phrase.
export function voiceUtterancePending(): boolean {
  return utterancesPending > 0 || heldTurn !== null;
}

// Between a finished turn and its submit the composer is free but its text is not: a re-arm would clear it.
let submitPending = false;
export function voiceSubmitPending(): boolean {
  return submitPending;
}

let openSession: DictationAdapter.Session | null = null;
registerVoiceSessionEnd(() => openSession?.cancel());

// One mic stream per voice session: reopening it each turn re-ran the device fallback and reloaded VAD and STT.
let voiceMic: { stream: MediaStream; epoch: number; wanted: string } | null = null;
let micOpening: {
  epoch: number;
  wanted: string;
  promise: Promise<MediaStream>;
} | null = null;
let missingMic: { id: string; epoch: number } | null = null;

const micLive = (stream: MediaStream) =>
  stream.getAudioTracks().some((track) => track.readyState === "live");

// The mic graph between two sessions: words said while the last clip is in VAD and STT open the next one.
type CarriedCapture = {
  stream: MediaStream;
  audioCtx: AudioContext;
  source: MediaStreamAudioSourceNode;
  processor: ScriptProcessorNode;
  frames: { data: Float32Array; at: number }[];
};
let carried: CarriedCapture | null = null;

function dropCarried(): void {
  if (!carried) return;
  const { processor, source, audioCtx } = carried;
  carried = null;
  processor.onaudioprocess = null;
  processor.disconnect();
  source.disconnect();
  void audioCtx.close().catch(() => {});
}

function carryCapture(capture: Omit<CarriedCapture, "frames">): void {
  dropCarried();
  const frames: CarriedCapture["frames"] = [];
  const since = performance.now();
  carried = { ...capture, frames };
  capture.processor.onaudioprocess = (event) => {
    const at = performance.now();
    if (at - since > MAX_UTTERANCE_MS) {
      dropCarried();
      return;
    }
    // Only the reply's own echo could be in these: barge-in needs a live session.
    if (isVoicePlaybackActive()) frames.length = 0;
    else frames.push({ data: new Float32Array(event.inputBuffer.getChannelData(0)), at });
  };
}

function takeCarried(stream: MediaStream): CarriedCapture | null {
  if (carried?.stream !== stream) {
    dropCarried();
    return null;
  }
  const capture = carried;
  carried = null;
  return capture;
}

export function releaseVoiceMic(): void {
  dropCarried();
  voiceMic?.stream.getTracks().forEach((t) => t.stop());
  voiceMic = null;
  micOpening = null;
}

async function openVoiceMic(wanted: string, epoch: number): Promise<MediaStream> {
  const baseAudio: MediaTrackConstraints = {
    echoCancellation: true,
    noiseSuppression: true,
  };
  const pinned =
    wanted !== "" &&
    wanted !== "default" &&
    !(missingMic?.id === wanted && missingMic.epoch === epoch);
  if (!pinned) return navigator.mediaDevices.getUserMedia({ audio: baseAudio });
  try {
    return await navigator.mediaDevices.getUserMedia({
      audio: { ...baseAudio, deviceId: { exact: wanted } },
    });
  } catch (error) {
    if (!isMissingDeviceError(error)) throw error;
    missingMic = { id: wanted, epoch };
    return navigator.mediaDevices.getUserMedia({ audio: baseAudio });
  }
}

export function acquireVoiceMic(): Promise<MediaStream> {
  const epoch = voiceOffEpoch();
  const wanted = useVoiceSettingsStore.getState().micDeviceId;
  const stale =
    voiceMic &&
    (voiceMic.epoch !== epoch || voiceMic.wanted !== wanted || !micLive(voiceMic.stream));
  if (stale) releaseVoiceMic();
  if (voiceMic) return Promise.resolve(voiceMic.stream);
  if (micOpening?.epoch === epoch && micOpening.wanted === wanted) return micOpening.promise;
  const opening = {
    epoch,
    wanted,
    promise: openVoiceMic(wanted, epoch).then(
      (stream) => {
        if (voiceOffEpoch() !== epoch) {
          stream.getTracks().forEach((t) => t.stop());
          throw new DOMException("Voice mode ended", "AbortError");
        }
        if (micOpening !== opening) {
          stream.getTracks().forEach((t) => t.stop());
          return acquireVoiceMic();
        }
        micOpening = null;
        voiceMic = { stream, epoch, wanted };
        return stream;
      },
      (error: unknown) => {
        if (micOpening === opening) micOpening = null;
        throw error;
      },
    ),
  };
  micOpening = opening;
  return opening.promise;
}

let sessionLoads: { epoch: number; byKey: Map<string, Promise<unknown>> } = {
  epoch: -1,
  byKey: new Map(),
};

function loadOncePerSession<T>(key: string, load: () => Promise<T>): Promise<T> {
  const epoch = voiceOffEpoch();
  if (sessionLoads.epoch !== epoch) sessionLoads = { epoch, byKey: new Map() };
  const byKey = sessionLoads.byKey;
  const known = byKey.get(key) as Promise<T> | undefined;
  if (known) return known;
  const pending: Promise<T> = load().catch((error: unknown) => {
    if (byKey.get(key) === pending) byKey.delete(key);
    throw error;
  });
  byKey.set(key, pending);
  return pending;
}

// The load is retried every listen: a dismissed download prompt must not come back each time.
let promptedStt: { epoch: number; model: string } | null = null;

function forgetSessionLoad(key: string): void {
  sessionLoads.byKey.delete(key);
}

onVoiceOff(() => {
  releaseVoiceMic();
  missingMic = null;
  sessionLoads = { epoch: -1, byKey: new Map() };
});

export function clearHeldTurn(): void {
  heldEpoch += 1;
  dropCarried();
  heldTurn = null;
  heldFromBarge = false;
  // The box it named belongs to the chat being left; a matching draft in the next one is the user's.
  voiceBoxText = "";
}

export class StudioVoiceLoopAdapter implements DictationAdapter {
  static isSupported(): boolean {
    return voiceLoopSupported();
  }

  listen(): DictationAdapter.Session {
    const AudioCtx = getAudioContextCtor();
    if (!AudioCtx || !navigator.mediaDevices?.getUserMedia) {
      throw new Error("Voice mode can't use the microphone in this browser.");
    }

    const speechStartCallbacks = new Set<() => void>();
    const speechEndCallbacks = new Set<
      (result: DictationAdapter.Result) => void
    >();
    const speechCallbacks = new Set<
      (result: DictationAdapter.Result) => void
    >();

    let stream: MediaStream | null = null;
    let audioCtx: AudioContext | null = null;
    let processor: ScriptProcessorNode | null = null;
    let source: MediaStreamAudioSourceNode | null = null;
    const chunks: Float32Array[] = [];
    const chunkVoiced: boolean[] = [];
    let voicedMs = 0;
    const offAtOpen = voiceOffEpoch();
    const epoch = heldEpoch;
    const switchedOff = () =>
      getVoiceMode() === "off" || voiceOffEpoch() !== offAtOpen || epoch !== heldEpoch;
    // A thread switch or Stop queued behind finish() resets the turn: the old words never submit into it.
    // A re-arm may have given up while this clip was in STT: voice still on listens again.
    const dropSwitched = () => {
      finish("cancelled");
      if (getVoiceMode() === "active") setTimeout(() => requestVoiceResume(), 0);
    };
    const finishAndSubmit = (text: string) => {
      submitPending = true;
      emitSpeech(text, true);
      finish("stopped", text);
      setTimeout(() => {
        submitPending = false;
        if (!switchedOff()) requestVoiceSubmit();
        else if (getVoiceMode() === "active") requestVoiceResume();
      }, 0);
    };
    let prerollVoicedMs = 0;
    const bargeGate = createBargeGate(
      vadDisabled() ? BARGE_UNCONFIRMED_MS : BARGE_CONFIRMED_MS,
    );
    let vadReady = false;
    let bargeConfirming = false;
    // Paused on the gate alone: a session ending before the detector said yes lets the reply go on.
    let bargePaused = false;
    // The longest loud run while the detector was asked: quiet frames reset the gate meanwhile.
    let bargePeakMs = 0;
    const preroll: Float32Array[] = [];
    let bargedIn = heldTurn !== null && heldFromBarge;
    let sampleRate = 16000;
    let heardSpeech = false;
    let lastVoiceAt = 0;
    let startedAt = 0;
    let ended = false;
    let resolveEnded: (() => void) | null = null;
    const endedPromise = new Promise<void>((resolve) => {
      resolveEnded = resolve;
    });

    const session: DictationAdapter.Session = {
      status: { type: "starting" },
      stop: async () => {
        await finalize();
        await endedPromise;
      },
      cancel: () => {
        teardown();
        finish("cancelled");
      },
      onSpeechStart: (cb) => {
        speechStartCallbacks.add(cb);
        return () => speechStartCallbacks.delete(cb);
      },
      onSpeechEnd: (cb) => {
        speechEndCallbacks.add(cb);
        return () => speechEndCallbacks.delete(cb);
      },
      onSpeech: (cb) => {
        speechCallbacks.add(cb);
        return () => speechCallbacks.delete(cb);
      },
    };
    openSession = session;
    const emitSpeech = (transcript: string, isFinal: boolean) => {
      voiceBoxText = transcript;
      for (const cb of speechCallbacks) cb({ transcript, isFinal });
    };

    const teardown = () => {
      useChatRuntimeStore.getState().setVoiceHearing(false);
      if (processor) {
        processor.onaudioprocess = null;
        processor.disconnect();
        processor = null;
      }
      source?.disconnect();
      source = null;
      stream = null;
      void audioCtx?.close().catch(() => {});
      audioCtx = null;
    };

    const handOver = () => {
      if (stream && audioCtx && source && processor && !switchedOff()) {
        carryCapture({ stream, audioCtx, source, processor });
        stream = null;
        audioCtx = null;
        source = null;
        processor = null;
      }
      teardown();
    };

    const finish = (
      reason: "stopped" | "cancelled" | "error",
      transcript?: string,
    ) => {
      if (ended) return;
      ended = true;
      if (bargePaused && !bargedIn) requestVoiceBargeAbort();
      if (openSession === session) openSession = null;
      session.status = { type: "ended", reason };
      if (transcript) {
        for (const cb of speechEndCallbacks) cb({ transcript });
      }
      resolveEnded?.();
    };

    const clipHasSpeech = async (
      blob: Blob,
      minSpeechMs: number = VAD_MIN_SPEECH_MS,
    ): Promise<boolean | null> => {
      if (!vadReady || vadDisabled()) return null;
      const model = vadModel();
      try {
        const result = await detectSpeech(blob, model);
        return result.speech_ms >= minSpeechMs;
      } catch (error) {
        if (error instanceof VadUnavailableError) disableVad(model);
        return null;
      }
    };

    const endWithoutSpeech = () => {
      if (bargedIn) requestVoiceBargeAbort();
      if (heldTurn) {
        const text = heldTurn.text;
        heldTurn = null;
        finishAndSubmit(text);
        return;
      }
      finish("stopped");
      setTimeout(() => requestVoiceResume(), 0);
    };

    let finalizing = false;
    const finalize = async () => {
      if (finalizing || ended) return;
      finalizing = true;
      handOver();
      utterancesPending += 1;
      try {
        await finalizeHeard();
      } finally {
        utterancesPending -= 1;
      }
    };
    const finalizeHeard = async () => {
      // A barge-in already passed its own bar: a quick "stop" is shorter than a turn.
      const minMs = bargedIn ? BARGE_CONFIRMED_MS : MIN_SPEECH_MS;
      if (!heardSpeech || chunks.length === 0 || voicedMs < minMs) {
        endWithoutSpeech();
        return;
      }

      const frameMs = chunks[0] ? (chunks[0].length / sampleRate) * 1000 : 0;
      const padFrames = frameMs > 0 ? Math.ceil(SILENCE_PAD_MS / frameMs) : 0;
      const firstVoiced = chunkVoiced.indexOf(true);
      const lastVoiced = chunkVoiced.lastIndexOf(true);
      const start = Math.max(0, firstVoiced - padFrames);
      const end = Math.min(chunks.length - 1, lastVoiced + padFrames);
      const span = chunks.slice(start, end + 1);

      const total = span.reduce((n, c) => n + c.length, 0);
      const merged = new Float32Array(total);
      let offset = 0;
      for (const c of span) {
        merged.set(c, offset);
        offset += c.length;
      }
      const wav = new Blob([encodeWav(merged, sampleRate)], { type: "audio/wav" });

      if (switchedOff()) {
        dropSwitched();
        return;
      }
      if ((await clipHasSpeech(wav, bargedIn ? BARGE_VAD_MIN_SPEECH_MS : VAD_MIN_SPEECH_MS)) === false) {
        if (ended) return;
        endWithoutSpeech();
        return;
      }
      if (ended) return;
      if (switchedOff()) {
        dropSwitched();
        return;
      }

      try {
        const modelId =
          useChatRuntimeStore.getState().selectedSttModelId ?? undefined;
        const ggufVariant = useChatRuntimeStore.getState().selectedSttVariant || undefined;
        const store = useChatRuntimeStore.getState();
        store.setVoiceTranscribing(true);
        let transcript = "";
        try {
          transcript = (
            await transcribeAudioBlob(wav, { model: modelId, ggufVariant })
          ).trim();
          if (ended) return;
        } catch (error) {
          forgetSessionLoad(
            `stt:${modelId ?? useVoiceSettingsStore.getState().sttModel}:${ggufVariant ?? ""}`,
          );
          if (error instanceof SttModelNotDownloadedError && !switchedOff()) {
            requestSttDownload(
              modelId ?? useVoiceSettingsStore.getState().sttModel,
              { ggufVariant },
            );
          }
          throw error;
        } finally {
          store.setVoiceTranscribing(false);
        }
        if (switchedOff()) {
          dropSwitched();
          return;
        }
        if (transcript && isHallucinatedTranscript(transcript)) {
          transcript = "";
        }
        if (transcript && isBackchannel(transcript)) {
          if (bargedIn) requestVoiceBargeAbort();
          finish("stopped");
          setTimeout(() => requestVoiceResume(), 0);
          return;
        }
        if (transcript && heldTurn) {
          transcript = joinTurn(heldTurn.text, transcript);
        }
        if (
          transcript &&
          looksUnfinished(transcript) &&
          performance.now() - (heldTurn?.at ?? performance.now()) <
            CONTINUATION_MAX_MS
        ) {
          heldTurn = {
            text: transcript,
            at: heldTurn?.at ?? performance.now(),
          };
          heldFromBarge = bargedIn;
          emitSpeech(transcript, false);
          finish("stopped");
          setTimeout(() => requestVoiceResume(), 0);
          return;
        }
        // An empty continuation keeps the held phrase: the next silence still flushes it.
        if (transcript) heldTurn = null;
        if (transcript) {
          const total = transcript.length;
          const stepChars = Math.max(
            1,
            Math.ceil(total / Math.max(1, REVEAL_MAX_MS / REVEAL_CHAR_MS)),
          );
          for (let i = stepChars; i < total; i += stepChars) {
            if (ended) return;
            // Voice turned off mid-reveal: the rest would land in whatever the user types next.
            if (switchedOff()) {
              dropSwitched();
              return;
            }
            const partial = transcript.slice(0, i);
            emitSpeech(partial, false);
            await new Promise<void>((r) => setTimeout(r, REVEAL_CHAR_MS));
          }
          if (ended) return;
          if (switchedOff()) {
            dropSwitched();
            return;
          }
          finishAndSubmit(transcript);
        } else {
          if (bargedIn) requestVoiceBargeAbort();
          finish("stopped");
          setTimeout(() => requestVoiceResume(), 0);
        }
      } catch (error) {
        if (ended) return;
        if (switchedOff()) {
          dropSwitched();
          return;
        }
        console.error("Voice transcription error:", error);
        toast.error("Transcription failed.");
        if (bargedIn) requestVoiceBargeAbort();
        finish("error");
        setTimeout(() => requestVoiceResume(), 0);
      }
    };

    void (async () => {
      try {
        stream = await acquireVoiceMic();
        if (ended) {
          teardown();
          return;
        }
        const resumed = takeCarried(stream);
        if (resumed) {
          ({ audioCtx, source, processor } = resumed);
        } else {
          audioCtx = new AudioCtx();
          // Created outside the user gesture: a suspended context never fires audioprocess.
          await audioCtx.resume();
          source = audioCtx.createMediaStreamSource(stream);
          processor = audioCtx.createScriptProcessor(4096, 1, 1);
        }
        sampleRate = audioCtx.sampleRate;
        const backlog = resumed?.frames ?? [];
        startedAt = backlog[0]?.at ?? performance.now();
        lastVoiceAt = startedAt;
        session.status = { type: "running" };

        const sttModel =
          useChatRuntimeStore.getState().selectedSttModelId ??
          useVoiceSettingsStore.getState().sttModel;
        const sttVariant = useChatRuntimeStore.getState().selectedSttVariant || undefined;
        const setSttLoaded = (loaded: boolean) => {
          const store = useChatRuntimeStore.getState();
          if (store.selectedSttModelId !== sttModel) return;
          if ((store.selectedSttVariant || undefined) === sttVariant) store.setSttSlotLoaded(loaded);
        };
        void loadOncePerSession(`stt:${sttModel}:${sttVariant ?? ""}`, () =>
          loadSttModel(sttModel, undefined, undefined, undefined, sttVariant),
        )
          .then(() => setSttLoaded(true))
          .catch((error: unknown) => {
            setSttLoaded(false);
            // Asked now, not after the first question: that one could not be transcribed.
            if (
              error instanceof SttModelNotDownloadedError &&
              !switchedOff() &&
              (promptedStt?.epoch !== offAtOpen || promptedStt.model !== sttModel)
            ) {
              promptedStt = { epoch: offAtOpen, model: sttModel };
              requestSttDownload(sttModel, { ggufVariant: sttVariant });
            }
          });
        if (!vadDisabled()) {
          const model = vadModel();
          void loadOncePerSession(`vad:${model}`, () => loadVadModel(model))
            .then(() => {
              vadReady = true;
              useChatRuntimeStore.getState().setVadSlotLoaded(true);
            })
            .catch((error: unknown) => {
              if (error instanceof VadUnavailableError) disableVad(model);
              useChatRuntimeStore.getState().setVadSlotLoaded(false);
            });
        }

        const onFrame = (input: Float32Array, now: number) => {
          if (ended || finalizing) return;

          let sumSquares = 0;
          for (let i = 0; i < input.length; i++)
            sumSquares += input[i] * input[i];
          const rms = Math.sqrt(sumSquares / input.length);

          const frameMs = (input.length / sampleRate) * 1000;
          // Speech already underway when the reply starts playing barges in: never cut down to the louder bar.
          if (heardSpeech && !bargedIn && isVoicePlaybackActive()) {
            bargedIn = true;
            requestVoiceBargeIn();
          }
          // A probe still pending keeps collecting here, so its frames stay ahead of the ones after them.
          if (!bargedIn && (isVoicePlaybackActive() || bargeConfirming)) {
            preroll.push(new Float32Array(input));
            // While the detector is asked, keep every frame: the probe's audio opens the utterance.
            if (!bargeConfirming) while (preroll.length * frameMs > BARGE_PREROLL_MS) preroll.shift();
            startedAt = now;
            lastVoiceAt = now;
            const cut = stepBargeGate(bargeGate, rms, frameMs);
            if (bargeConfirming) bargePeakMs = Math.max(bargePeakMs, bargeGate.loudMs);
            if (!cut) return;
            const commitBarge = () => {
              bargedIn = true;
              requestVoiceBargeIn();
              for (const frame of preroll.splice(0)) {
                chunks.push(frame);
                chunkVoiced.push(true);
              }
              voicedMs = Math.max(bargeGate.loudMs, bargePeakMs);
              bargePeakMs = 0;
              heardSpeech = true;
              useChatRuntimeStore.getState().setVoiceHearing(true);
              for (const cb of speechStartCallbacks) cb();
            };
            if (!vadReady || vadDisabled()) {
              if (bargeGate.loudMs < BARGE_UNCONFIRMED_MS) return;
              commitBarge();
              return;
            }
            if (bargeConfirming) return;
            bargeConfirming = true;
            bargePaused = true;
            requestVoiceBargeIn();
            bargePeakMs = bargeGate.loudMs;
            const total = preroll.reduce((n, c) => n + c.length, 0);
            const probe = new Float32Array(total);
            let at = 0;
            for (const c of preroll) {
              probe.set(c, at);
              at += c.length;
            }
            let answered = false;
            const answer = (voiced: boolean | null) => {
              if (answered) return;
              answered = true;
              clearTimeout(slow);
              bargeConfirming = false;
              if (ended || bargedIn) return;
              if (voiced === false) {
                bargePaused = false;
                requestVoiceBargeAbort();
                resetBargeGate(bargeGate);
                bargePeakMs = 0;
                return;
              }
              commitBarge();
            };
            const slow = setTimeout(() => answer(true), BARGE_VAD_WAIT_MS);
            void clipHasSpeech(
              new Blob([encodeWav(probe, sampleRate)], { type: "audio/wav" }),
              BARGE_VAD_MIN_SPEECH_MS,
            ).then(answer);
            return;
          }
          // Playback ended before the barge-in gate fired: the preroll is this utterance's opening.
          for (const frame of preroll.splice(0)) {
            let sq = 0;
            for (let i = 0; i < frame.length; i++) sq += frame[i] * frame[i];
            const loud = Math.sqrt(sq / frame.length) >= SPEECH_RMS;
            chunks.push(frame);
            chunkVoiced.push(loud);
            // Counted only once live speech follows: echo left after the reply must not become a turn.
            if (loud) prerollVoicedMs += frameMs;
          }
          chunks.push(new Float32Array(input));
          const notSilent = rms >= SILENCE_RMS;
          const speech = rms >= SPEECH_RMS;
          chunkVoiced.push(speech);
          if (notSilent) lastVoiceAt = now;
          if (speech) {
            voicedMs += frameMs;
            if (!heardSpeech) {
              voicedMs += prerollVoicedMs;
              prerollVoicedMs = 0;
              heardSpeech = true;
              useChatRuntimeStore.getState().setVoiceHearing(true);
              for (const cb of speechStartCallbacks) cb();
            }
          }
          const sinceVoice = now - lastVoiceAt;
          const elapsed = now - startedAt;
          if (
            (heardSpeech &&
              sinceVoice >=
                (heldTurn ? CONTINUATION_HANG_MS : SILENCE_HANG_MS)) ||
            elapsed >= MAX_UTTERANCE_MS ||
            (!heardSpeech &&
              elapsed >=
                (heldTurn ? CONTINUATION_FLUSH_MS : NO_SPEECH_TIMEOUT_MS))
          ) {
            void finalize();
          }
        };

        processor.onaudioprocess = (event) =>
          onFrame(event.inputBuffer.getChannelData(0), performance.now());
        for (const [i, frame] of backlog.entries()) {
          if (finalizing) {
            // A whole phrase was in the backlog: the rest belongs to the session after this one.
            carried?.frames.push(...backlog.slice(i));
            break;
          }
          onFrame(frame.data, frame.at);
        }
        if (resumed) return;

        // onaudioprocess only fires while the processor reaches a destination.
        const sink = audioCtx.createGain();
        sink.gain.value = 0;
        source.connect(processor);
        processor.connect(sink);
        sink.connect(audioCtx.destination);
      } catch (error) {
        teardown();
        // Stopped or voice off while the mic was starting: the closed context or the abort threw, not the mic.
        if (ended || switchedOff()) {
          finish("cancelled");
          return;
        }
        console.error("Voice mic error:", error);
        toast.error("Could not access the microphone for dictation.");
        finish("error");
      }
    })();

    return session;
  }
}
