// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { AUDIO_CPP_REPO } from "@/features/audio/audio-cpp-catalog";
import { authFetch } from "@/features/auth";

// Mirrors DEFAULT_VAD_MODEL in vad_audiocpp_sidecar.py; runs on the CPU.
export const VOICE_DEFAULT_VAD_MODEL = "builtin/earshot-vad";
const HUB_VAD_MODEL = `${AUDIO_CPP_REPO}/PulseVAD-GGUF`;
const BUILTIN_PREFIX = "builtin/";

export interface VadDetector {
  id: string;
  label: string;
  available: boolean;
}

const isBuiltinVad = (id: string) => id.toLowerCase().startsWith(BUILTIN_PREFIX);

/** Fallback if `pick` cannot run: the Hub detector for the default (older runtimes), else the default; Hub picks get none. */
export function vadFallback(pick: string): string | null {
  if (!isBuiltinVad(pick)) return null;
  return pick.toLowerCase() === VOICE_DEFAULT_VAD_MODEL ? HUB_VAD_MODEL : VOICE_DEFAULT_VAD_MODEL;
}

export function vadDisplayName(id: string, detectors: readonly VadDetector[] = []): string {
  const known = detectors.find((d) => d.id === id.toLowerCase());
  if (known) return known.label;
  const leaf = id.split(/[\\/]/).filter(Boolean).pop() ?? id;
  if (!isBuiltinVad(id)) return leaf.replace(/-GGUF$/i, "");
  return leaf
    .split("-")
    .map((word) => (word === "vad" ? "VAD" : word.charAt(0).toUpperCase() + word.slice(1)))
    .join(" ");
}

export async function fetchVadDetectors(signal?: AbortSignal): Promise<VadDetector[]> {
  const response = await authFetch("/api/inference/audio/vad/status", { signal });
  if (!response.ok) return [];
  const data = (await response.json()) as { detectors?: VadDetector[] };
  return data.detectors ?? [];
}

export interface SpeechSegment {
  start_s: number;
  end_s: number;
  confidence: number;
}

export interface SpeechDetection {
  segments: SpeechSegment[];
  speech_ms: number;
  sample_rate: number;
  model: string;
  bars?: { utterance_ms: number; barge_ms: number };
}

// Hub fallback bars: a barge-in probe holds ~250 ms, so the full bar always failed.
const VAD_MIN_SPEECH_MS = 300;
const BARGE_VAD_MIN_SPEECH_MS = 200;

export function minSpeechMs(bars: SpeechDetection["bars"], barge: boolean): number {
  return barge
    ? (bars?.barge_ms ?? BARGE_VAD_MIN_SPEECH_MS)
    : (bars?.utterance_ms ?? VAD_MIN_SPEECH_MS);
}

export class VadUnavailableError extends Error {}

// Off for the model and voice session that answered 501/422: a new pick or session tries again.
let unavailable: { model: string; session: number } | null = null;

export function markVadUnavailable(model: string, session: number): void {
  unavailable = { model, session };
}

export function vadUnavailable(model: string, session: number): boolean {
  return unavailable?.model === model && unavailable.session === session;
}

async function detail(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body.detail === "string") return body.detail;
  } catch {
  }
  return response.statusText || `HTTP ${response.status}`;
}

// A load (or a detect, which loads too) still in flight would restart the detector after an unload.
const pendingLoads = new Set<Promise<unknown>>();

// 501 and 422 mean no VAD here: callers fall back instead of retrying.
async function assertOk(response: Response): Promise<void> {
  if (response.ok) return;
  const message = await detail(response);
  if (response.status === 501 || response.status === 422) throw new VadUnavailableError(message);
  throw new Error(message);
}

function track<T>(run: Promise<T>): Promise<T> {
  const tracked: Promise<unknown> = run
    .catch(() => {})
    .finally(() => pendingLoads.delete(tracked));
  pendingLoads.add(tracked);
  return run;
}

export function loadVadModel(model: string, signal?: AbortSignal): Promise<string> {
  return track(postVadLoad(model, signal));
}

async function postVadLoad(model: string, signal?: AbortSignal): Promise<string> {
  const response = await authFetch("/api/inference/audio/vad/load", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model }),
    signal,
  });
  await assertOk(response);
  const data = (await response.json()) as { loaded_model?: string };
  return data.loaded_model ?? model;
}

export async function unloadVadModel(): Promise<void> {
  await Promise.all([...pendingLoads]);
  await authFetch("/api/inference/audio/vad/unload", { method: "POST" }).catch(
    () => {},
  );
}

export function detectSpeech(
  wav: Blob,
  model: string,
  signal?: AbortSignal,
): Promise<SpeechDetection> {
  return track(runDetect(wav, model, signal));
}

async function runDetect(
  wav: Blob,
  model: string,
  signal?: AbortSignal,
): Promise<SpeechDetection> {
  const params = new URLSearchParams({ model });
  const response = await authFetch(
    `/api/inference/audio/vad/detect?${params}`,
    {
      method: "POST",
      headers: { "Content-Type": "audio/wav" },
      body: wav,
      signal,
    },
  );
  await assertOk(response);
  return (await response.json()) as SpeechDetection;
}
