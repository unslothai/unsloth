// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { encodeWav } from "@/features/chat/adapters/pcm-recorder";
import {
  bargeOnset,
  createBargeGate,
  resetBargeGate,
  stepBargeGate,
} from "@/features/chat/voice/barge-gate";
import {
  createClipSpeculation,
  SPECULATE_AFTER_MS,
  utteranceSpan,
} from "@/features/chat/voice/clip-speculation";
import { createHearingHint } from "@/features/chat/voice/hearing-hint";
import { createHeldEdit } from "@/features/chat/voice/held-edit";
import type { LiveTranscript } from "@/features/chat/voice/live-transcript";
import { QUICK_CONTINUE_MS } from "@/features/chat/voice/laya-outcomes";
import {
  createReacquireBackoff,
  createSilenceWatch,
  createSingleFlight,
} from "@/features/chat/voice/mic-health";
import {
  isAcknowledgement,
  isBackchannel,
  answersClosingQuestion,
  isReplyEcho,
  isSttNoise,
  joinTurn,
} from "@/features/chat/voice/turn-complete";
import {
  VadUnavailableError,
  detectSpeech,
  loadVadModel,
  minSpeechMs,
  vadFallback,
  markVadUnavailable,
  vadUnavailable,
} from "@/features/chat/voice/vad-client";
import {
  publishSttDecision,
  publishVadDecision,
} from "@/features/chat/voice/voice-decisions";
import { endsEarlyOnQuestion, turnCheck } from "@/features/chat/voice/voice-mode-options";
import {
  getVoiceParkedText,
  getVoiceReplyText,
  getVoiceMode,
  voiceOffEpoch,
  isVoicePlaybackActive,
  onVoiceOff,
  requestVoiceBargeAbort,
  requestVoiceBargeIn,
  requestVoiceEarlyInterject,
  requestVoiceResume,
  requestVoiceOff,
  registerVoiceSessionEnd,
  requestVoiceSubmit,
  getVoiceCaptureContext,
  voiceLoopSupported,
} from "@/features/chat/voice/voice-loop-bridge";
import {
  judgeTurnComplete,
  warmTurnModel,
  reportLayaOutcome,
} from "@/features/chat/voice/voice-models-client";
import { createTurnAudio } from "@/features/chat/voice/turn-audio";
import { fuseTurn } from "@/features/chat/voice/turn-fuser";
import {
  TURN_ASK_AFTER_MS,
  TURN_END_AFTER_MS,
  askTurnEnd,
  createTurnEndCheck,
  hasClosingMark,
  readsAsQuestion,
  loadTurnModel,
  readsUnfinished,
  turnClipSpan,
  turnClipTail,
} from "@/features/chat/voice/turn-end";
import type { VoiceLoopPorts } from "../voice/voice-loop-ports";
import { voiceHearsAudio, voiceRef } from "@/features/chat/voice/voice-models";
import { attachInputSpectrum, detachInputSpectrum } from "@/features/chat/voice/voice-spectrum";
import { voiceTrace } from "@/features/chat/voice/voice-trace";
import { isTrackingSttDownload } from "@/features/settings/lib/stt-download-mirror";
import { requestSttDownload } from "@/features/settings/stores/stt-download-prompt-store";
import { translate } from "@/i18n";
import { isTauri } from "@/lib/api-base";
import { toast } from "@/lib/toast";
import type { DictationAdapter } from "@assistant-ui/react";
import { SttModelNotDownloadedError } from "./stt-errors";
import {
  loadSttModel,
  openSttLive,
  transcribeAudioBlob,
} from "./studio-model-dictation-adapter";
import { isMissingDeviceError } from "./studio-web-speech-dictation-adapter";

const wavBlob = (samples: Float32Array, rate: number) =>
  new Blob([encodeWav(samples, rate)], { type: "audio/wav" });

// Thresholds follow the room's ambient RMS; only frames over the speech bar count toward MIN_SPEECH_MS,
// so room noise between the two bars keeps an utterance alive but cannot accumulate into a fake one.
const SILENCE_RMS_MIN = 0.006;
const SPEECH_RMS_MIN = 0.011;
const SILENCE_OVER_FLOOR = 1.6;
const SPEECH_OVER_FLOOR = 2.6;
const SILENCE_HANG_MS = 1000;
// A transcript that reads cut off is held, and the next window gets this longer hang for the rest.
const CONTINUATION_HANG_MS = 1800;
const CONTINUATION_FLUSH_MS = 4000;
const CONTINUATION_MAX_MS = 20000;
const MAX_UTTERANCE_MS = 30000;
const NO_SPEECH_TIMEOUT_MS = 8000;
const MIN_SPEECH_MS = 350;
const ZERO_RUN_TRACE_MS = 200;
const AUDIO_START_TIMEOUT_MS = 3000;
const AUDIO_NOT_STARTED = "AudioNotStarted";
// Audio kept from before a barge-in fires, so the first word of what cut in still reaches STT.
const BARGE_PREROLL_MS = 600;
const BARGE_LOOKBACK_MS = 2500;
const BARGE_GAP_MS = 350;
const BARGE_UNCONFIRMED_MS = 450;
const BARGE_CONFIRMED_MS = 250;
// The reply pauses before the detector answers; one slower than this counts as speech.
const BARGE_VAD_WAIT_MS = 300;
// STT hallucinates on long leading/trailing silence, so the clip is trimmed to the voiced span plus this.
const SILENCE_PAD_MS = 200;
const REVEAL_CHAR_MS = 12;
const REVEAL_MAX_MS = 250;
let reveal: { shown: string; rush: boolean } | null = null;

export function voiceRevealText(): string | null {
  return reveal?.shown ?? null;
}

export function rushVoiceReveal(): void {
  if (reveal) reveal.rush = true;
}

type AudioContextCtor = typeof AudioContext;

const vadModel = () => loopPorts().runtime().selectedVadModelId;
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

let heldTurn: { text: string; at: number; turnId: string | null } | null = null;
// randomUUID alone fails on LAN addresses (not a secure context).
const newTurnId = (): string =>
  globalThis.crypto?.randomUUID?.() ?? `t${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
// Resumes as a barge-in; the paused reply's gate never records or times out.
let heldFromBarge = false;
// The last transcript this loop put in the composer: the re-arm clears only that, never a typed draft.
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

/** Take a draft typed ahead of the loop's own text: it starts the spoken turn, so the box is the turn's now. */
export function takeTypedDraft(box: string): string {
  const own = voiceBoxText.trim();
  const text = box.trim();
  if (!own || text === own || !text.endsWith(own)) return "";
  voiceBoxText = text;
  return text.slice(0, text.length - own.length).trim();
}
// Bumped by clearHeldTurn (voice off, thread switch, stop, typed send): a transcript still
// in STT or the turn judge when it runs belongs to the cleared turn and must not be held.
let heldEpoch = 0;

let micMuted = false;

// A new listen() cancels the old one, or an orphan holds the mic.
let liveSession: { cancel: () => void; reacquire: (reason: string) => void } | null = null;
export function setMicMuted(muted: boolean): void {
  micMuted = muted;
}

const reacquireBackoff = createReacquireBackoff();

// WebKit may leave the track open but silent after the floating orb, so a fresh one is opened.
export function reacquireMic(reason: string): void {
  liveSession?.reacquire(reason);
}

let heldJudgeId: string | null = null;
let finishedJudge: {
  id: string;
  at: number;
  quick: boolean;
  timer: ReturnType<typeof setTimeout> | null;
} | null = null;

function watchFinished(id: string): void {
  if (finishedJudge?.timer) clearTimeout(finishedJudge.timer);
  const entry = { id, at: performance.now(), quick: false, timer: null as ReturnType<typeof setTimeout> | null };
  entry.timer = setTimeout(() => {
    if (finishedJudge === entry) finishedJudge = null;
    reportLayaOutcome(id, "sent");
  }, QUICK_CONTINUE_MS);
  finishedJudge = entry;
}

// A cough clears the gate too, so the continuation report waits for the transcript.
function noteSpeechStart(): void {
  const f = finishedJudge;
  if (!f || f.quick || !f.timer) return;
  clearTimeout(f.timer);
  f.timer = null;
  f.quick = true;
}

function settleFinished(realSpeech: boolean): void {
  const f = finishedJudge;
  if (!f?.quick) return;
  finishedJudge = null;
  const gapMs = Math.round(performance.now() - f.at);
  reportLayaOutcome(f.id, realSpeech ? "continued_quickly" : "sent", { gap_ms: gapMs });
}

// Missing punctuation means something only for a punctuating transcriber.
let punctuatingStt: string | null = null;
const sttKey = (modelId: string | undefined) => modelId ?? "";
const readsCutOff = (text: string, modelId: string | undefined) =>
  readsUnfinished(text, punctuatingStt === sttKey(modelId));

async function turnUnfinished(
  text: string,
  modelId: string | undefined,
  sounded: { audioFinished: boolean; judgeBar: number } | null = null,
): Promise<boolean> {
  const r = await judgeTurnComplete(text, sounded?.judgeBar);
  if (r === null) return readsCutOff(text, modelId);
  const unfinished =
    sounded === null
      ? !r.finished
      : fuseTurn({ pText: r.p, audioFinished: sounded.audioFinished }, sounded.judgeBar) !== "confirmed";
  heldJudgeId = unfinished ? (r?.id ?? null) : null;
  if (r?.id && !unfinished) watchFinished(r.id);
  return unfinished;
}

export function getHeldTurnText(): string {
  return heldTurn?.text ?? "";
}

let utterancesPending = 0;
// Hearing ends before VAD and STT run: the coalesced reply must still wait for this phrase.
export function voiceUtterancePending(): boolean {
  // A fragment held for its continuation ("... and") is still this turn.
  return utterancesPending > 0 || heldTurn !== null;
}

registerVoiceSessionEnd(() => liveSession?.cancel());

const turnAudio = createTurnAudio();

export function takeVoiceTurnAudio(): string | null {
  return turnAudio.take();
}

export function parkVoiceTurnAudio(): void {
  turnAudio.park();
}

export function dropVoiceUtteranceAudio(): void {
  turnAudio.dropCurrent();
}

// One mic stream per voice session: reopening it each turn re-ran the device fallback and reloaded VAD and STT.
let voiceMic: { stream: MediaStream; epoch: number; wanted: string } | null = null;
let micOpening: {
  epoch: number;
  wanted: string;
  promise: Promise<MediaStream>;
} | null = null;
// A saved mic that was missing this session: later opens go straight to the default.
let missingMic: { id: string; epoch: number } | null = null;

// A switch can start an open while the last one is still in getUserMedia: racing opens returned a dead track.
const openMicOnce = createSingleFlight();

const micLive = (stream: MediaStream) =>
  stream.getAudioTracks().some((track) => track.readyState === "live");

// Mic graph kept between sessions: words said during VAD and STT open the next one.
type Capture = {
  stream: MediaStream;
  audioCtx: AudioContext;
  ownsCtx: boolean;
  source: MediaStreamAudioSourceNode;
  processor: ScriptProcessorNode;
  sink: GainNode;
};
type CarriedCapture = Capture & { frames: { data: Float32Array; at: number }[] };
let carried: CarriedCapture | null = null;

function dropCarried(): void {
  if (!carried) return;
  const { processor, source, sink, audioCtx, ownsCtx } = carried;
  carried = null;
  processor.onaudioprocess = null;
  processor.disconnect();
  source.disconnect();
  sink.disconnect();
  if (ownsCtx) void audioCtx.close().catch(() => {});
}

function carryCapture(capture: Capture): void {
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
    else if (!micMuted && !capture.stream.getAudioTracks()[0]?.muted)
      frames.push({ data: new Float32Array(event.inputBuffer.getChannelData(0)), at });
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
  const wanted = loopPorts().settings().micDeviceId;
  const stale =
    voiceMic &&
    (voiceMic.epoch !== epoch || voiceMic.wanted !== wanted || !micLive(voiceMic.stream));
  if (stale) releaseVoiceMic();
  if (voiceMic) return Promise.resolve(voiceMic.stream);
  if (micOpening?.epoch === epoch && micOpening.wanted === wanted) return micOpening.promise;
  const opening = {
    epoch,
    wanted,
    promise: openMicOnce(() => openVoiceMic(wanted, epoch)).then(
      (stream) => {
        if (voiceOffEpoch() !== epoch) {
          stream.getTracks().forEach((t) => t.stop());
          throw new DOMException("Voice mode ended", "AbortError");
        }
        // Another mic was picked while this one was starting: hand over the newer open.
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

// Loads already sent this voice session: the backend load is idempotent, the round trip and load notice are not.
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

function forgetSessionLoad(key: string): void {
  sessionLoads.byKey.delete(key);
}

// The session (epoch and STT model) whose STT and turn model have settled: frames flow from then on.
let inputsReadyKey: string | null = null;
// The key the newest session waits on: an older model finishing late must not take the gate back.
let inputsWantedKey: string | null = null;

onVoiceOff(() => {
  releaseVoiceMic();
  inputsReadyKey = null;
  configuredPorts?.setVoiceInputsLoading(false);
  missingMic = null;
  sessionLoads = { epoch: -1, byKey: new Map() };
});

export function clearHeldTurn(): void {
  dropCarried();
  turnAudio.clear();
  heldEpoch += 1;
  heldTurn = null;
  heldJudgeId = null;
  heldEdit.reset();
}

let configuredPorts: VoiceLoopPorts | null = null;
export function setVoiceLoopPorts(next: VoiceLoopPorts): void {
  configuredPorts = next;
}
function loopPorts(): VoiceLoopPorts {
  if (!configuredPorts) throw new Error("Voice loop ports are not set.");
  return configuredPorts;
}

let readComposerText: () => string = () => "";
export function registerComposerTextReader(read: (() => string) | null): void {
  readComposerText = read ?? (() => "");
}

const heldEdit = createHeldEdit({
  readBox: () => readComposerText(),
  onChange: (owned) => configuredPorts?.setHeldForEdit(owned),
  onCleared: () => turnAudio.clear(),
  trace: voiceTrace,
});

export function claimHeldTurnForEdit(): boolean {
  if (!heldTurn || !heldEdit.claim(heldTurn.text)) return false;
  heldTurn = null;
  heldJudgeId = null;
  heldFromBarge = false;
  return true;
}

export function isComposerHeldForEdit(): boolean {
  return !heldEdit.autoSend();
}

// Thread switch or voice off: the box it named belongs to the chat being left, so a matching draft in
// the next one is the user's. (Not in clearHeldTurn: a stop or typed send keeps this chat's box.)
export function forgetVoiceBox(): void {
  voiceBoxText = "";
}

export function cancelVoiceSession(): void {
  turnAudio.clear();
  liveSession?.cancel();
}

export function endHeldEdit(): void {
  heldEdit.sent();
}

// True until the session emits its transcript, so a mic cycle elsewhere can wait instead of losing the turn.
let utteranceInFlight = false;
export function isUtteranceInFlight(): boolean {
  return utteranceInFlight;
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

    const ports = loopPorts();
    const speechStartCallbacks = new Set<() => void>();
    const speechEndCallbacks = new Set<
      (result: DictationAdapter.Result) => void
    >();
    const speechCallbacks = new Set<
      (result: DictationAdapter.Result) => void
    >();

    let stream: MediaStream | null = null;
    let audioCtx: AudioContext | null = null;
    // After getUserMedia succeeds, NotAllowedError is not a mic permission.
    let micGranted = false;
    let processor: ScriptProcessorNode | null = null;
    let source: MediaStreamAudioSourceNode | null = null;
    let sink: GainNode | null = null;
    // Shared context from the Start click; closed when voice mode ends.
    let ownsCtx = false;
    const chunks: Float32Array[] = [];
    const chunkVoiced: boolean[] = [];
    // The STT clip starts at the first of these before the first loud frame, so a soft opening word is kept.
    const chunkNotSilent: boolean[] = [];
    let voicedMs = 0;
    const offAtOpen = voiceOffEpoch();
    // Off now, or off and back on since this recording opened: either way its words are dropped.
    const switchedOff = () => getVoiceMode() === "off" || voiceOffEpoch() !== offAtOpen;
    // Taken as the session opens: a clear while it still records drops what it hears.
    const epoch = heldEpoch;
    let noiseFloor = 0;
    let noiseFrames = 0;
    // A thread switch or Stop queued behind finish() resets the turn: the old words never submit into it.
    // A re-arm may have given up while this clip was in STT: voice still on listens again.
    const dropSwitched = () => {
      finish("cancelled");
      if (getVoiceMode() === "active") setTimeout(() => requestVoiceResume(), 0);
    };
    const submitLater = (text: string, meta?: { turnId?: string; confirmedEarly?: boolean }) =>
      setTimeout(() => {
        if (!switchedOff() && epoch === heldEpoch) requestVoiceSubmit(text, meta);
      }, 0);
    let prerollVoicedMs = 0;
    const bargeGate = createBargeGate(
      vadDisabled() ? BARGE_UNCONFIRMED_MS : BARGE_CONFIRMED_MS,
    );
    let vadReady = false;
    let turnReady = false;
    let soundedFinished = false;
    let questionKey: string | null = null;
    let questionReadKey: string | null = null;
    let turnHeardEnd = false;
    let turnId: string | null = null;
    const startTurn = () => {
      turnId ??= heldTurn?.turnId ?? newTurnId();
    };
    let bargeConfirming = false;
    // Paused on the gate alone: a session ending before the detector said yes lets the reply go on.
    let bargePaused = false;
    // The longest loud run while the detector was asked: the gate can reset meanwhile.
    let bargePeakMs = 0;
    const preroll: Float32Array[] = [];
    const prerollLoud: boolean[] = [];
    let live: { session: LiveTranscript; pick: string; fed: number } | null = null;
    // A pause took the live transcript; only more speech starts another.
    let liveTaken = false;
    let liveOff = false;
    let liveShown = "";
    let bargedIn = heldTurn !== null && heldFromBarge;
    let peakRms = 0;
    let zeroMs = 0;
    let zeroRunMs = 0;
    let speechBarSeen = 0;
    const endZeroRun = () => {
      if (zeroRunMs >= ZERO_RUN_TRACE_MS)
        voiceTrace("mic.zeros", { ms: Math.round(zeroRunMs), device: trackLabel });
      zeroRunMs = 0;
    };
    let trackLabel = "";
    let watchFrame: (now: number, live: boolean) => void = () => {};
    let trackMutedAt = 0;
    let sampleRate = 16000;
    let heardSpeech = false;
    const markSpeechStarted = () => {
      heardSpeech = true;
      startTurn();
      utteranceInFlight = true;
      noteSpeechStart();
      ports.setHearing(true);
      for (const cb of speechStartCallbacks) cb();
    };
    const hearingHint = createHearingHint();
    let lastVoiceAt = 0;
    let startedAt = 0;
    let ended = false;
    let resolveEnded: (() => void) | null = null;
    const endedPromise = new Promise<void>((resolve) => {
      resolveEnded = resolve;
    });

    const shown = (transcript: string): string => {
      const parked = getVoiceParkedText();
      return parked && transcript ? `${parked} ${transcript}` : parked || transcript;
    };
    const emitSpeech = (transcript: string, isFinal: boolean) => {
      voiceBoxText = shown(transcript);
      for (const cb of speechCallbacks) cb({ transcript: voiceBoxText, isFinal });
    };

    const session: DictationAdapter.Session = {
      status: { type: "starting" },
      stop: async () => {
        await finalize();
        await endedPromise;
      },
      cancel: () => {
        teardown();
        early.clear();
        turnEnd.clear();
        // A clip already taken out of the speculation cache is out of early.clear()'s reach.
        activeAnalysis?.cancel();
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
        // Each emitted transcript is the whole turn, so parked turns and the held fragment go through it (pre-filling doubled it).
        const lead = shown(heldTurn?.text ?? "");
        if (lead) {
          voiceBoxText = lead;
          cb({ transcript: lead, isFinal: false });
        }
        return () => speechCallbacks.delete(cb);
      },
    };
    if (liveSession) {
      voiceTrace("session.supersede", {});
      liveSession.cancel();
    }
    const handle = {
      cancel: () => session.cancel(),
      reacquire: (reason: string) => {
        voiceTrace("mic.reacquire", { reason });
        reacquireBackoff.tried(performance.now());
        reopen(reason);
      },
    };
    liveSession = handle;
    voiceTrace("session.start", { playback: isVoicePlaybackActive() });
    const reopen = (why: string, detail?: Record<string, unknown>) => {
      if (ended) return;
      // The shared stream is the bad one (dead, muted, a gone device): the next listen opens a fresh one.
      releaseVoiceMic();
      // Mid-utterance the dead mic may deliver no frame to end it: send what was heard, then re-arm.
      if (utteranceInFlight) {
        voiceTrace("session.reopenFinalize", { why, ...detail });
        void finalize();
        return;
      }
      voiceTrace("session.reopen", { why, ...detail });
      teardown();
      finish("stopped");
      setTimeout(() => requestVoiceResume(), 0);
    };
    let unsubMic: (() => void) | null = ports.onMicDeviceChange((to) => reopen("micSwitch", { to }));
    // Output routes change too (macOS fires this when a reply plays): only a changed set of inputs reopens.
    let inputIds: string | null = null;
    const audioInputIds = async () => {
      const devices = await navigator.mediaDevices.enumerateDevices?.();
      return (devices ?? [])
        .filter((d) => d.kind === "audioinput")
        .map((d) => d.deviceId)
        .sort()
        .join(",");
    };
    void audioInputIds().then((ids) => {
      if (inputIds === null) inputIds = ids;
    });
    const onDevicesChanged = () => {
      void audioInputIds().then((ids) => {
        if (inputIds !== null && ids === inputIds) return;
        inputIds = ids;
        reopen("deviceChange");
      });
    };
    navigator.mediaDevices.addEventListener?.("devicechange", onDevicesChanged);
    // WebKit mutes a capture track while the window is away and may never unmute it: reopen it on focus.
    const onFocus = () => {
      const t = stream?.getAudioTracks()[0];
      if (t?.muted) reopen("mutedOnFocus", { mutedMs: Math.round(performance.now() - trackMutedAt) });
    };
    window.addEventListener("focus", onFocus);

    let silenceTimer: ReturnType<typeof setInterval> | null = null;
    // The track outlives this session (one stream per voice session): its listeners go with the session.
    let trackListeners: AbortController | null = null;
    const teardown = () => {
      trackListeners?.abort();
      trackListeners = null;
      if (silenceTimer) clearInterval(silenceTimer);
      silenceTimer = null;
      unsubMic?.();
      unsubMic = null;
      navigator.mediaDevices.removeEventListener?.("devicechange", onDevicesChanged);
      window.removeEventListener("focus", onFocus);
      ports.setHearing(false);
      if (processor) {
        processor.onaudioprocess = null;
        processor.disconnect();
        processor = null;
      }
      source?.disconnect();
      source = null;
      stream = null;
      detachInputSpectrum();
      sink?.disconnect();
      sink = null;
      if (ownsCtx) void audioCtx?.close().catch(() => {});
      audioCtx = null;
    };

    // The next session takes the graph over; one whose stream was dropped or replaced goes.
    const handOver = () => {
      if (
        stream && audioCtx && source && processor && sink &&
        !switchedOff() && epoch === heldEpoch && voiceMic?.stream === stream && micLive(stream)
      ) {
        carryCapture({ stream, audioCtx, ownsCtx, source, processor, sink });
        source = null;
        processor = null;
        sink = null;
        ownsCtx = false;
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
      utteranceInFlight = false;
      void live?.session.drop();
      live = null;
      if (!transcript && liveShown) emitSpeech(heldTurn?.text ?? "", false);
      if (liveSession === handle) liveSession = null;
      endZeroRun();
      voiceTrace("session.finish", {
        reason,
        transcript: transcript ?? null,
        bargedIn,
        peakRms: Number(peakRms.toFixed(4)),
        voicedMs: Math.round(voicedMs),
        speechBar: Number(speechBarSeen.toFixed(4)),
        zeroMs: Math.round(zeroMs),
        device: trackLabel,
      });
      session.status = { type: "ended", reason };
      if (transcript) {
        for (const cb of speechEndCallbacks) cb({ transcript });
      }
      resolveEnded?.();
    };

    const detectClip = async (
      blob: Blob,
      barge: boolean,
    ): Promise<{ kept: boolean; speech_ms: number } | null> => {
      if (!vadReady || vadDisabled()) return null;
      const vadPick = vadModel();
      try {
        const { speech_ms, bars } = await detectSpeech(blob, vadPick);
        return { kept: speech_ms >= minSpeechMs(bars, barge), speech_ms };
      } catch (error) {
        if (error instanceof VadUnavailableError) disableVad(vadPick);
        return null;
      }
    };
    const publishVad = (vad: { kept: boolean; speech_ms: number } | null): boolean | null => {
      if (!vad) return null;
      publishVadDecision(vad.kept);
      voiceTrace("vad", { ...vad, bargedIn, bargeConfirming });
      return vad.kept;
    };
    const clipHasSpeech = async (blob: Blob, barge: boolean) =>
      publishVad(await detectClip(blob, barge));

    type ClipAnalysis = {
      modelId: string | undefined;
      ggufVariant: string | undefined;
      samples: Float32Array;
      vad: Promise<{ kept: boolean; speech_ms: number } | null>;
      text: Promise<string>;
      cancel(): void;
    };
    const padFrames = () => {
      const frameMs = chunks[0] ? (chunks[0].length / sampleRate) * 1000 : 0;
      return frameMs > 0 ? Math.ceil(SILENCE_PAD_MS / frameMs) : 0;
    };
    const clipKey = (span: { start: number; end: number }) => {
      const rt = ports.runtime();
      const vad = vadReady && !vadDisabled() ? rt.selectedVadModelId : "off";
      return `${span.start}:${span.end}:${rt.selectedSttModelId ?? ""}:${rt.selectedSttVariant ?? ""}:${vad}`;
    };
    const spanSamples = (span: { start: number; end: number }): Float32Array => {
      const total = chunks.slice(span.start, span.end + 1).reduce((n, c) => n + c.length, 0);
      const merged = new Float32Array(total);
      let offset = 0;
      for (let i = span.start; i <= span.end; i++) {
        merged.set(chunks[i], offset);
        offset += chunks[i].length;
      }
      return merged;
    };
    const pickedStt = () => {
      const rt = ports.runtime();
      const modelId = rt.selectedSttModelId ?? undefined;
      const ggufVariant = rt.selectedSttVariant || undefined;
      return { modelId, ggufVariant, pick: voiceRef(modelId ?? "", ggufVariant ?? "") };
    };
    const feedLive = () => {
      if (!live) return;
      while (live.fed < chunks.length) live.session.feed(chunks[live.fed++]);
    };
    const startLive = () => {
      const span = utteranceSpan(chunkVoiced, chunkNotSilent, padFrames());
      if (!span) return;
      const { modelId, ggufVariant, pick } = pickedStt();
      const session = openSttLive(sampleRate, modelId, (text) => {
        // Words over a reply may be its echo or an "mm-hm".
        if (ended || bargedIn || !heldEdit.autoSend()) return;
        if (text.length < liveShown.length) return;
        liveShown = text;
        emitSpeech(heldTurn ? joinTurn(heldTurn.text, text) : text, false);
      }, ggufVariant);
      liveTaken = false;
      if (!session) {
        liveOff = true;
        return;
      }
      voiceTrace("stt.live", { from: span.start, frames: chunks.length - span.start });
      live = { session, pick, fed: span.start };
      feedLive();
    };
    const turnEnd = createTurnEndCheck(
      (wav, signal) => askTurnEnd(wav, signal, ports.settings().dictationLanguage),
      (answer, ms) => {
        turnHeardEnd = answer.p !== null && answer.finished;
        voiceTrace("turn.end", { ...answer, ms, turnId });
      },
    );
    const nothingToActOn = (text: string): boolean => {
      const reply = getVoiceReplyText();
      return (
        !text ||
        isBackchannel(text) ||
        isSttNoise(text) ||
        isReplyEcho(text, reply) ||
        isAcknowledgement(text, reply)
      );
    };
    let bargeNothingKey: string | null = null;
    let bargeReadingKey: string | null = null;
    const analyseClip = (span: { start: number; end: number }): ClipAnalysis => {
      const merged = spanSamples(span);
      const wav = wavBlob(merged, sampleRate);
      const { modelId, ggufVariant, pick } = pickedStt();
      let dropped = false;
      const abort = new AbortController();
      const vad = detectClip(wav, bargedIn);
      let heard: Promise<string> | null = null;
      let released: Promise<void> | null = null;
      if (live && live.pick !== pick) {
        // The sidecar refuses to load another model while a live session is open.
        released = live.session.drop();
        live = null;
      }
      if (live) {
        feedLive();
        heard = live.session.finish();
        heard.catch(() => {});
        live = null;
        liveTaken = true;
      }
      const text = vad.then(async (v) => {
        if (v?.kept === false || dropped) return "";
        if (heard) {
          try {
            return await heard;
          } catch (error) {
            voiceTrace("stt.liveFailed", { message: error instanceof Error ? error.message : String(error) });
          }
        }
        await released;
        return (await transcribeAudioBlob(wav, { model: modelId, ggufVariant, signal: abort.signal })).trim();
      });
      text.catch(() => {});
      return {
        modelId,
        ggufVariant,
        samples: merged,
        vad,
        text,
        cancel: () => {
          dropped = true;
          abort.abort();
        },
      };
    };
    const early = createClipSpeculation<ClipAnalysis>();
    let activeAnalysis: ClipAnalysis | null = null;

    const endWithoutSpeech = () => {
      voiceTrace("session.noSpeech", { bargedIn });
      settleFinished(false);
      if (heldTurn) {
        const text = heldTurn.text;
        const heldId = heldTurn.turnId ?? undefined;
        heldTurn = null;
        reportLayaOutcome(heldJudgeId, "flushed", { text });
        heldJudgeId = null;
        emitSpeech(text, true);
        finish("stopped", text);
        voiceTrace("turn.confirmed", { turnId: heldId, flushed: true });
        submitLater(text, { turnId: heldId });
        return;
      }
      if (bargedIn) requestVoiceBargeAbort();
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
      voiceTrace("turn.speechEnd", { turnId, silenceMs: Math.round(performance.now() - lastVoiceAt) });
      turnEnd.clear();

      // A barge-in already passed its own bar: a quick "stop" is shorter than a turn.
      const minMs = bargedIn ? BARGE_CONFIRMED_MS : MIN_SPEECH_MS;
      if (!heardSpeech || chunks.length === 0 || voicedMs < minMs) {
        endWithoutSpeech();
        return;
      }

      const span = utteranceSpan(chunkVoiced, chunkNotSilent, padFrames());
      if (!span) {
        endWithoutSpeech();
        return;
      }
      voiceTrace("session.finalize", {
        why: soundedFinished ? "sounded finished" : "silence",
        trailingMs: Math.round((chunks.length - 1 - chunkVoiced.lastIndexOf(true)) * (chunks[0].length / sampleRate) * 1000),
      });
      const key = clipKey(span);
      // Words heard across a voice off or reset are dropped anyway: no VAD or STT run for them.
      if (switchedOff()) {
        early.clear();
        dropSwitched();
        return;
      }
      const ready = early.take(key);
      const analysis = ready ?? analyseClip(span);
      activeAnalysis = analysis;
      voiceTrace("stt.clip", { early: ready !== null });
      const vadResult = await analysis.vad;
      voiceTrace("turn.vadDone", { turnId, kept: vadResult?.kept ?? null });
      if (publishVad(vadResult) === false) {
        if (ended) return;
        endWithoutSpeech();
        return;
      }
      if (ended) return;
      if (switchedOff()) {
        analysis.cancel();
        dropSwitched();
        return;
      }

      try {
        const modelId = analysis.modelId;
        ports.setTranscribing(true);
        let transcript = "";
        try {
          transcript = await analysis.text;
          if (ended) return;
        } catch (error) {
          // The model may have been unloaded elsewhere: the next turn loads it again.
          forgetSessionLoad(`stt:${voiceRef(modelId ?? ports.settings().sttModel, analysis.ggufVariant ?? "")}`);
          if (error instanceof SttModelNotDownloadedError && !switchedOff()) {
            const missing = modelId ?? ports.settings().sttModel;
            const downloading = isTrackingSttDownload(missing);
            if (!downloading) requestSttDownload(missing, { ggufVariant: analysis.ggufVariant, voice: true });
            // Not a failed transcription: the voice waits for the transcriber, then listens again.
            if (ports.runtime().selectedSttModelId === missing) {
              ports.setSttSlotDownload(downloading ? "downloading" : "needed");
            }
            voiceTrace("stt.notDownloaded", { model: missing, downloading });
            if (bargedIn) requestVoiceBargeAbort();
            finish("cancelled");
            return;
          }
          throw error;
        } finally {
          ports.setTranscribing(false);
        }
        if (switchedOff()) {
          dropSwitched();
          return;
        }
        if (transcript && isHallucinatedTranscript(transcript)) {
          publishSttDecision(false, "repeat");
          transcript = "";
        }
        if (hasClosingMark(transcript)) punctuatingStt = sttKey(modelId);
        voiceTrace("stt", { transcript, bargedIn, heldTurn: heldTurn?.text ?? null });
        if (transcript && bargedIn && isReplyEcho(transcript, getVoiceReplyText())) {
          voiceTrace("barge.abort", { why: "echo" });
          settleFinished(false);
          publishSttDecision(false, "echo");
          requestVoiceBargeAbort();
          finish("stopped");
          setTimeout(() => requestVoiceResume(), 0);
          return;
        }
        const acknowledged =
          Boolean(transcript) && bargedIn && isAcknowledgement(transcript, getVoiceReplyText());
        // A noise word that continues a held turn ("Translate the phrase" + "thank you") or answers the
        // reply's question ("you or me?" + "you") is speech, not a hallucination.
        const noise =
          isSttNoise(transcript) && !heldTurn && !answersClosingQuestion(transcript, getVoiceReplyText());
        if (transcript && (acknowledged || isBackchannel(transcript) || noise)) {
          voiceTrace("stt.drop", { transcript, why: acknowledged ? "acknowledgement" : "noise" });
          settleFinished(false);
          publishSttDecision(false, acknowledged || isBackchannel(transcript) ? "backchannel" : "noise");
          if (bargedIn) {
            voiceTrace("barge.abort", { why: "backchannel" });
            requestVoiceBargeAbort();
          }
          finish("stopped");
          setTimeout(() => requestVoiceResume(), 0);
          return;
        }
        settleFinished(Boolean(transcript));
        let editing = !heldEdit.autoSend();
        const spokenNow = transcript;
        const rt = ports.runtime();
        // A clear during STT already emptied the buffer; do not refill it.
        if (
          transcript &&
          epoch === heldEpoch &&
          voiceHearsAudio(rt, ports.settings().micTarget)
        ) {
          turnAudio.add(analysis.samples, sampleRate);
        }
        if (transcript && heldTurn) {
          transcript = joinTurn(heldTurn.text, transcript);
          reportLayaOutcome(heldJudgeId, "continued", { text: transcript });
          heldJudgeId = null;
        }
        voiceTrace("turn.transcript", { turnId, chars: transcript.length });
        const judged = Boolean(transcript) && !editing;
        const { turnEnding, turnJudgeBar } = ports.settings();
        const check = judged ? turnCheck(turnEnding, soundedFinished) : "none";
        const unfinished =
          check === "fused"
            ? await turnUnfinished(transcript, modelId, { audioFinished: turnHeardEnd, judgeBar: turnJudgeBar })
            : check === "cutOff"
              ? readsCutOff(transcript, modelId)
              : check === "judge" && (await turnUnfinished(transcript, modelId));
        if (judged) voiceTrace("turn.judgeDone", { turnId, unfinished, soundedFinished });
        // The user may claim the held fragment while the judge decides: their edit is never auto-sent,
        // and the box already holds the fragment, so only the new words join it.
        if (!editing && !heldEdit.autoSend()) {
          editing = true;
          transcript = spokenNow;
        }
        if (epoch !== heldEpoch) {
          voiceTrace("stt.drop", { transcript, why: "cleared" });
          if (bargedIn) requestVoiceBargeAbort();
          finish("stopped");
          // The clear's re-arm skipped a still-live session.
          setTimeout(() => requestVoiceResume(), 0);
          return;
        }
        if (
          unfinished &&
          !editing &&
          performance.now() - (heldTurn?.at ?? performance.now()) <
            CONTINUATION_MAX_MS
        ) {
          heldTurn = {
            text: transcript,
            at: heldTurn?.at ?? performance.now(),
            turnId,
          };
          heldFromBarge = bargedIn;
          requestVoiceEarlyInterject(transcript);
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
          const mine = { shown: shown(transcript), rush: false };
          reveal = mine;
          try {
            if (liveShown) mine.rush = true;
            for (let i = stepChars; i < total && !mine.rush && !soundedFinished; i += stepChars) {
              if (ended || epoch !== heldEpoch) break;
              const partial = transcript.slice(0, i);
              emitSpeech(partial, false);
              await new Promise<void>((r) => setTimeout(r, REVEAL_CHAR_MS));
            }
          } finally {
            if (reveal === mine) reveal = null;
          }
          if (ended) return;
          if (epoch !== heldEpoch) {
            voiceTrace("stt.drop", { transcript, why: "cleared" });
            if (bargedIn) requestVoiceBargeAbort();
            finish("stopped");
            setTimeout(() => requestVoiceResume(), 0);
            return;
          }
          // Speech then finish land before the deferred submit; requestVoiceSubmit no-ops outside voice mode.
          emitSpeech(transcript, true);
          finish("stopped", transcript);
          if (editing || !heldEdit.autoSend()) {
            voiceTrace("hold.userEditAppend", { transcript });
            setTimeout(() => requestVoiceResume(), 0);
          } else {
            voiceTrace("turn.confirmed", { turnId, early: soundedFinished });
            submitLater(transcript, { turnId: turnId ?? undefined, confirmedEarly: soundedFinished });
          }
        } else {
          if (bargedIn) {
            voiceTrace("barge.abort", { why: "empty" });
            requestVoiceBargeAbort();
          }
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
        toast.error(translate("voiceControls.transcriptionFailed"));
        if (bargedIn) requestVoiceBargeAbort();
        finish("error");
        setTimeout(() => requestVoiceResume(), 0);
      }
    };

    void (async () => {
      try {
        // A stuck device's open must not hold a session that already ended.
        const acquired = await Promise.race([acquireVoiceMic(), endedPromise.then(() => null)]);
        if (ended || !acquired) {
          teardown();
          return;
        }
        stream = acquired;
        micGranted = true;
        const resumed = takeCarried(stream);
        if (resumed) {
          ({ audioCtx, ownsCtx, source, processor, sink } = resumed);
        } else {
          const primed = getVoiceCaptureContext();
          ownsCtx = !primed;
          audioCtx = primed ?? new AudioCtx();
        }
        // A suspended context never fires audioprocess; the resume wait is bounded.
        const started = await Promise.race([
          audioCtx.resume().then(
            () => true,
            () => false,
          ),
          new Promise<boolean>((resolve) =>
            setTimeout(() => resolve(false), AUDIO_START_TIMEOUT_MS),
          ),
        ]);
        if (ended || !audioCtx) {
          teardown();
          return;
        }
        if (!started || audioCtx.state !== "running") {
          throw Object.assign(
            new Error("The browser did not start audio for voice mode."),
            {
              name: AUDIO_NOT_STARTED,
            },
          );
        }
        sampleRate = audioCtx.sampleRate;
        trackListeners = new AbortController();
        const listening = { signal: trackListeners.signal };
        for (const track of stream.getAudioTracks()) {
          trackLabel = track.label;
          track.addEventListener("ended", () => reopen("trackEnded", { label: track.label }), listening);
          track.addEventListener("mute", () => {
            trackMutedAt = performance.now();
            // WebKit mutes capture while the window is in the background: barge-in is deaf then.
            voiceTrace("mic.muted", { label: track.label, playback: isVoicePlaybackActive() });
          }, listening);
          track.addEventListener("unmute", () => {
            voiceTrace("mic.unmuted", {
              label: track.label,
              mutedMs: Math.round(performance.now() - trackMutedAt),
              playback: isVoicePlaybackActive(),
            });
            const t = performance.now();
            startedAt = t;
            lastVoiceAt = t;
          }, listening);
        }
        voiceTrace("mic.open", { label: trackLabel, muted: stream.getAudioTracks()[0]?.muted ?? null });
        source ??= audioCtx.createMediaStreamSource(stream);
        attachInputSpectrum(audioCtx, source);
        processor ??= audioCtx.createScriptProcessor(4096, 1, 1);
        const backlog = resumed?.frames ?? [];
        startedAt = backlog[0]?.at ?? performance.now();
        lastVoiceAt = startedAt;
        session.status = { type: "running" };
        // An open track that never delivers a non-zero sample is a dead mic, not a quiet room.
        const silence = createSilenceWatch(startedAt);
        watchFrame = (now, live) => {
          silence.frame(now, live);
          if (live) reacquireBackoff.heard();
        };
        silenceTimer = setInterval(() => {
          const now = performance.now();
          if (ended || finalizing || micMuted || inputsReadyKey !== inputsKey) {
            silence.reset(now);
            return;
          }
          // Backoff first: due() fires once, so asking it while the backoff refuses would end recovery for good.
          if (!reacquireBackoff.allow(now) || !silence.due(now)) return;
          handle.reacquire("silent");
        }, 250);

        const sttPick = ports.runtime().selectedSttModelId ?? ports.settings().sttModel;
        const { ggufVariant: sttVariant, pick } = pickedStt();
        const sttRef = voiceRef(sttPick, sttVariant ?? "");
        const sttPicked = () => pickedStt().pick === pick;
        // Missing transcriber is not reloaded until its download ends (409 otherwise).
        const sttLoad: Promise<unknown> =
          ports.runtime().sttSlotDownload === null
            ? loadOncePerSession(`stt:${sttRef}`, () =>
                loadSttModel(sttPick, undefined, undefined, undefined, sttVariant, undefined, true),
              )
            : Promise.resolve();
        if (ports.runtime().sttSlotDownload === null) {
          void sttLoad
            .then(() => {
              if (sttPicked()) ports.setSttSlotLoaded(true);
            })
            .catch((error: unknown) => {
              if (!sttPicked()) return;
              ports.setSttSlotLoaded(false);
              if (!(error instanceof SttModelNotDownloadedError)) return;
              const downloading = isTrackingSttDownload(sttPick);
              ports.setSttSlotDownload(downloading ? "downloading" : "needed");
              // Asked at listen start, so the first utterance is not lost.
              if (!downloading) requestSttDownload(sttPick, { ggufVariant: sttVariant, voice: true });
            });
        }
        // Speech taken before STT (and the turn model) is up waited out the whole load: a 43 s first turn.
        const epoch = voiceOffEpoch();
        const inputsKey = `${epoch}:${sttRef}`;
        inputsWantedKey = inputsKey;
        if (inputsReadyKey === inputsKey) {
          ports.setVoiceInputsLoading(false);
        } else {
          ports.setVoiceInputsLoading(true);
          const turnWarm = loadOncePerSession("turn", () =>
            warmTurnModel(() => voiceOffEpoch() === epoch),
          );
          void Promise.allSettled([sttLoad, turnWarm]).then(() => {
            if (voiceOffEpoch() !== epoch || inputsWantedKey !== inputsKey) return;
            inputsReadyKey = inputsKey;
            ports.setVoiceInputsLoading(false);
          });
        }
        if (ports.settings().turnEnding !== "wait") {
          void loadTurnModel().then((ready) => {
            turnReady = ready;
          });
        }
        if (!vadDisabled()) {
          const vadPick = vadModel();
          void loadOncePerSession(`vad:${vadPick}`, () => loadVadModel(vadPick))
            .then(() => {
              vadReady = true;
              ports.setVadSlotLoaded(true);
            })
            .catch((error: unknown) => {
              ports.setVadSlotLoaded(false);
              if (!(error instanceof VadUnavailableError)) return;
              const fallback = vadFallback(vadPick);
              if (fallback) ports.useVadFallback(fallback);
              else disableVad(vadPick);
            });
        }

        const framesGated = () => micMuted || inputsReadyKey !== inputsKey;
        const dropBargePause = () => {
          resetBargeGate(bargeGate);
          bargePeakMs = 0;
          if (!bargePaused || bargedIn) return;
          bargePaused = false;
          requestVoiceBargeAbort();
        };
        let wasMuted = false;
        const onFrame = (read: () => Float32Array, now: number) => {
          if (ended || finalizing) return;
          if (framesGated() || stream?.getAudioTracks()[0]?.muted) {
            wasMuted = true;
            // A reply paused on the gate resumes: no barge-in is taken from a muted or still-loading mic.
            dropBargePause();
            return;
          }
          if (wasMuted) {
            wasMuted = false;
            startedAt = now;
            lastVoiceAt = now;
          }
          const input = read();

          let sumSquares = 0;
          for (let i = 0; i < input.length; i++)
            sumSquares += input[i] * input[i];
          const rms = Math.sqrt(sumSquares / input.length);
          if (rms > peakRms) peakRms = rms;
          watchFrame(now, sumSquares > 0);

          const frameMs = (input.length / sampleRate) * 1000;
          if (sumSquares === 0) {
            zeroMs += frameMs;
            zeroRunMs += frameMs;
          } else if (zeroRunMs > 0) {
            endZeroRun();
          }
          // Speech already underway when the reply starts playing barges in: never cut down to the louder bar.
          if (heardSpeech && !bargedIn && isVoicePlaybackActive()) {
            bargedIn = true;
            requestVoiceBargeIn();
          }
          // While the reply plays (or a barge-in probe is out, keeping frames in order) only a barge-in is listened for.
          if (!bargedIn && (isVoicePlaybackActive() || bargeConfirming)) {
            preroll.push(new Float32Array(input));
            // While the detector is asked, keep every frame: the probe's audio opens the utterance.
            if (!bargeConfirming) {
              while (preroll.length * frameMs > BARGE_LOOKBACK_MS) {
                preroll.shift();
                prerollLoud.shift();
              }
            }
            startedAt = now;
            lastVoiceAt = now;
            const cut = stepBargeGate(bargeGate, rms, frameMs);
            prerollLoud.push(bargeGate.wasLoud);
            if (bargeConfirming) bargePeakMs = Math.max(bargePeakMs, bargeGate.loudMs);
            const rt = ports.runtime();
            const hint = hearingHint.step(
              bargeGate.loudMs > 0,
              rt.voiceOrbState,
              now,
            );
            if (hint !== null) {
              voiceTrace("orb.hearingHint", {
                on: hint,
                orb: rt.voiceOrbState,
              });
              ports.setHearing(hint);
            }
            if (!cut) return;
            const commitBarge = () => {
              bargedIn = true;
              hearingHint.commit();
              voiceTrace("barge.commit", { loudMs: bargeGate.loudMs });
              requestVoiceBargeIn();
              const onset = bargeOnset(
                prerollLoud,
                Math.ceil(BARGE_GAP_MS / frameMs),
                Math.ceil(BARGE_PREROLL_MS / frameMs),
              );
              voiceTrace("barge.onset", {
                keptMs: Math.round((preroll.length - onset) * frameMs),
              });
              preroll.splice(0, onset);
              prerollLoud.length = 0;
              for (const frame of preroll.splice(0)) {
                chunks.push(frame);
                chunkVoiced.push(true);
                chunkNotSilent.push(true);
              }
              voicedMs = Math.max(bargeGate.loudMs, bargePeakMs);
              bargePeakMs = 0;
              markSpeechStarted();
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
            // The detector hears only the burst; older lookback is mostly echo.
            const recent = preroll.slice(
              -Math.ceil(BARGE_PREROLL_MS / frameMs),
            );
            const total = recent.reduce((n, c) => n + c.length, 0);
            const probe = new Float32Array(total);
            let at = 0;
            for (const c of recent) {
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
              // Muted or gated while the detector was asked (the pause already dropped): not a barge-in.
              if (voiced === false || framesGated() || !bargePaused) {
                dropBargePause();
                if (hearingHint.reject() === false)
                  ports.setHearing(false);
                return;
              }
              commitBarge();
            };
            const slow = setTimeout(() => answer(true), BARGE_VAD_WAIT_MS);
            void clipHasSpeech(wavBlob(probe, sampleRate), true).then(answer);
            return;
          }
          // Playback ended before the barge-in gate fired: the preroll is this utterance's opening.
          preroll.splice(
            0,
            Math.max(0, preroll.length - Math.ceil(BARGE_PREROLL_MS / frameMs)),
          );
          prerollLoud.length = 0;
          for (const frame of preroll.splice(0)) {
            let sq = 0;
            for (let i = 0; i < frame.length; i++) sq += frame[i] * frame[i];
            const level = Math.sqrt(sq / frame.length);
            const loud = level >= Math.max(SPEECH_RMS_MIN, noiseFloor * SPEECH_OVER_FLOOR);
            chunks.push(frame);
            chunkVoiced.push(loud);
            chunkNotSilent.push(level >= Math.max(SILENCE_RMS_MIN, noiseFloor * SILENCE_OVER_FLOOR));
            // Counted only once live speech follows: echo left after the reply must not become a turn.
            if (loud) prerollVoicedMs += frameMs;
          }
          chunks.push(new Float32Array(input));
          if (
            hearingHint.on &&
            !heardSpeech &&
            hearingHint.step(false, null, now) === false
          ) {
            ports.setHearing(false);
          }
          const speechBar = Math.max(SPEECH_RMS_MIN, noiseFloor * SPEECH_OVER_FLOOR);
          speechBarSeen = speechBar;
          const notSilent = rms >= Math.max(SILENCE_RMS_MIN, noiseFloor * SILENCE_OVER_FLOOR);
          const speech = rms >= speechBar;
          if (!heardSpeech && !speech) {
            // After the first quiet frames the floor drifts slowly, so a soft word does not lift it under itself.
            noiseFrames++;
            const w = noiseFrames <= 4 ? 1 / noiseFrames : 0.05;
            noiseFloor += (rms - noiseFloor) * w;
          }
          chunkVoiced.push(speech);
          chunkNotSilent.push(notSilent);
          if (notSilent) lastVoiceAt = now;
          if (speech) {
            voicedMs += frameMs;
            if (!heardSpeech) {
              voicedMs += prerollVoicedMs;
              prerollVoicedMs = 0;
              markSpeechStarted();
            }
          }
          if (heardSpeech) {
            if (live) feedLive();
            else if (!liveOff && (!liveTaken || speech)) startLive();
          }
          const sinceVoice = now - lastVoiceAt;
          const elapsed = now - startedAt;
          const enoughSpeech =
            heardSpeech && !finalizing && voicedMs >= (bargedIn ? BARGE_CONFIRMED_MS : MIN_SPEECH_MS);
          // The end-of-turn model is unreliable on a second or two of speech over a reply.
          const askTurn = turnReady && !bargedIn;
          if (enoughSpeech && sinceVoice >= (askTurn ? TURN_ASK_AFTER_MS : SPECULATE_AFTER_MS)) {
            const span = utteranceSpan(chunkVoiced, chunkNotSilent, padFrames());
            if (span) {
              const key = clipKey(span);
              const analysis = early.start(key, () => analyseClip(span));
              if (bargedIn && bargeNothingKey === key) {
                void finalize();
                return;
              }
              const onQuestion = !bargedIn && endsEarlyOnQuestion(ports.settings().turnEnding);
              if (onQuestion && questionKey === key && sinceVoice >= TURN_END_AFTER_MS) {
                voiceTrace("turn.endByQuestion", { turnId, sinceVoice: Math.round(sinceVoice) });
                soundedFinished = true;
                void finalize();
                return;
              }
              if (onQuestion && questionReadKey !== key) {
                questionReadKey = key;
                analysis.text.then(
                  (text) => {
                    if (questionReadKey === key && readsAsQuestion(text))
                      questionKey = key;
                  },
                  () => {},
                );
              }
              if (bargedIn && bargeReadingKey !== key) {
                bargeReadingKey = key;
                analysis.text.then(
                  (text) => {
                    if (nothingToActOn(text)) bargeNothingKey = key;
                  },
                  () => {},
                );
              }
            }
          }
          if (enoughSpeech && askTurn && sinceVoice >= TURN_ASK_AFTER_MS) {
            const span = turnClipSpan(chunkVoiced, chunkNotSilent);
            const key = span ? `${span.start}:${span.end}` : null;
            if (span && key) {
              turnEnd.ask(key, () => wavBlob(turnClipTail(spanSamples(span), sampleRate), sampleRate));
              if (turnEnd.finished(key) && sinceVoice >= TURN_END_AFTER_MS) {
                soundedFinished = true;
                void finalize();
                return;
              }
            }
          }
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
          onFrame(() => event.inputBuffer.getChannelData(0), performance.now());
        for (const [i, frame] of backlog.entries()) {
          if (finalizing) {
            // The backlog held a whole phrase: the rest goes to the session after this one.
            carried?.frames.push(...backlog.slice(i));
            break;
          }
          onFrame(() => frame.data, frame.at);
        }
        if (resumed) return;

        // onaudioprocess needs a destination, so it feeds a muted sink.
        sink = audioCtx.createGain();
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
        const name = error instanceof Error ? error.name : "";
        const message = error instanceof Error ? error.message : String(error);
        voiceTrace("session.error", { name, message, ended });
        if (!ended && name === AUDIO_NOT_STARTED) {
          toast.error(translate("settings.voice.dictation.audioNotStarted"), {
            id: "voice-audio-not-started",
            duration: Infinity,
          });
          finish("error");
          requestVoiceOff();
          return;
        }
        // Cancelled while the mic opened is not a mic fault; a late refusal is audio policy.
        if (
          !ended &&
          !micGranted &&
          (name === "NotAllowedError" || name === "SecurityError")
        ) {
          toast.error(
            translate(
              isTauri
                ? "settings.voice.dictation.micAccessBlockedDesktop"
                : "settings.voice.dictation.micAccessBlocked",
            ),
            { id: "voice-mic-blocked", duration: Infinity },
          );
          finish("error");
          requestVoiceOff();
          return;
        }
        if (!ended) {
          toast.error(translate("voiceControls.micAccessFailed"), {
            description: name ? `${name}: ${message}` : message,
          });
        }
        finish("error");
      }
    })();

    return session;
  }
}
