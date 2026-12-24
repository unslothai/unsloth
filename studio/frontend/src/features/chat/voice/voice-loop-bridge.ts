// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { DictationAdapter } from "@assistant-ui/react";
import { useSyncExternalStore } from "react";

export type VoiceMode = "off" | "configuring" | "active";

let voiceMode: VoiceMode = "off";

let voiceToggle: (() => void) | null = null;
// Toggles clicked before the lazy loop mounted. Only the parity matters: two clicks cancel out.
let voiceTogglesPending = 0;
let voiceRequested = false;
const voiceRequestedListeners = new Set<() => void>();
let voicePlayCtx: AudioContext | null = null;
let voiceThreadReset: (() => void) | null = null;
let voiceResume: (() => void) | null = null;
let voiceBargeIn: (() => void) | null = null;
let voiceBargeAbort: (() => void) | null = null;
let voiceSubmit: (() => void) | null = null;
let voicePlayback: (() => boolean) | null = null;
let voiceListen: (() => DictationAdapter.Session | null) | null = null;

export const loadVoiceMode = () => import("./voice-engine");

export function useVoiceRequested(): boolean {
  return useSyncExternalStore(
    subscribeVoiceRequested,
    isVoiceRequested,
    isVoiceRequested,
  );
}

export function isVoiceRequested(): boolean {
  return voiceRequested;
}

export function subscribeVoiceRequested(listener: () => void): () => void {
  voiceRequestedListeners.add(listener);
  return () => voiceRequestedListeners.delete(listener);
}

export function getVoicePlayContext(): AudioContext | null {
  if (typeof window === "undefined") return null;
  const Ctor =
    window.AudioContext ??
    (window as unknown as { webkitAudioContext?: typeof AudioContext })
      .webkitAudioContext;
  if (!Ctor) return null;
  if (!voicePlayCtx) voicePlayCtx = new Ctor();
  return voicePlayCtx;
}

export function voiceLoopSupported(): boolean {
  return (
    typeof window !== "undefined" &&
    navigator.mediaDevices?.getUserMedia !== undefined &&
    (window.AudioContext ??
      (window as unknown as { webkitAudioContext?: unknown })
        .webkitAudioContext) !== undefined
  );
}

export function getVoiceMode(): VoiceMode {
  return voiceMode;
}

// Bumped on every switch to off: a recording that crossed one belongs to a session the user ended.
let offEpoch = 0;

export function voiceOffEpoch(): number {
  return offEpoch;
}

const voiceOffListeners = new Set<() => void>();
export function onVoiceOff(listener: () => void): () => void {
  voiceOffListeners.add(listener);
  return () => voiceOffListeners.delete(listener);
}

export function setLoopMode(next: VoiceMode): void {
  const turnedOff = next === "off" && voiceMode !== "off";
  if (turnedOff) offEpoch++;
  voiceMode = next;
  if (turnedOff) for (const listener of [...voiceOffListeners]) listener();
}

let voiceSessionEnd: (() => void) | null = null;
export function registerVoiceSessionEnd(fn: (() => void) | null): void {
  voiceSessionEnd = fn;
}

// Chat only unmounts on sign-out: the open recording stops now and voice is off for the next login.
export function endVoiceOnSignOut(): void {
  voiceSessionEnd?.();
  setLoopMode("off");
}

export function registerVoiceToggle(fn: (() => void) | null): void {
  voiceToggle = fn;
  if (!fn) return;
  const replay = voiceTogglesPending % 2 === 1;
  voiceTogglesPending = 0;
  if (replay) fn();
}

export function requestVoiceToggle(): void {
  if (voiceToggle) {
    voiceToggle();
    return;
  }
  voiceTogglesPending += 1;
  void getVoicePlayContext()?.resume().catch(() => {});
  if (!voiceRequested) {
    voiceRequested = true;
    for (const listener of voiceRequestedListeners) listener();
  }
  void loadVoiceMode().catch(() => {});
}

export function registerVoiceThreadReset(fn: (() => void) | null): void {
  voiceThreadReset = fn;
}

export function requestVoiceThreadReset(): void {
  voiceThreadReset?.();
}

export function registerVoiceResume(fn: (() => void) | null): void {
  voiceResume = fn;
}

export function requestVoiceResume(): void {
  voiceResume?.();
}

let voiceTypedSend: (() => void) | null = null;
export function registerVoiceTypedSend(fn: (() => void) | null): void {
  voiceTypedSend = fn;
}

// A message sent from the composer supersedes a voice fragment still waiting for its continuation.
export function noteTypedSend(): void {
  voiceTypedSend?.();
}

// Per chat, the text its run resumes ("" for a new reply): the reply repeats it before any new token.
const continuedTexts = new Map<string, string>();
export function noteContinuedText(threadId: string | null | undefined, text: string): void {
  if (!threadId) return;
  if (text) continuedTexts.set(threadId, text);
  else continuedTexts.delete(threadId);
}

export function getContinuedText(threadId: string | null | undefined): string {
  return (threadId && continuedTexts.get(threadId)) || "";
}

export function registerVoiceBargeIn(fn: (() => void) | null): void {
  voiceBargeIn = fn;
}

export function requestVoiceBargeIn(): void {
  voiceBargeIn?.();
}

export function registerVoiceBargeAbort(fn: (() => void) | null): void {
  voiceBargeAbort = fn;
}

export function requestVoiceBargeAbort(): void {
  voiceBargeAbort?.();
}

export function registerVoiceSubmit(fn: (() => void) | null): void {
  voiceSubmit = fn;
}

export function requestVoiceSubmit(): void {
  voiceSubmit?.();
}

export function registerVoicePlayback(fn: (() => boolean) | null): void {
  voicePlayback = fn;
}

export function isVoicePlaybackActive(): boolean {
  return voicePlayback?.() ?? false;
}

export function registerVoiceListen(
  fn: () => DictationAdapter.Session | null,
): void {
  voiceListen = fn;
}

export function startVoiceListen(): DictationAdapter.Session | null {
  return voiceListen?.() ?? null;
}
