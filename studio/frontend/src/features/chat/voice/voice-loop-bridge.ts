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
let voiceCaptureCtx: AudioContext | null = null;
let voiceThreadReset: ((prevThreadId: string | null) => void) | null = null;
let voiceResume: (() => void) | null = null;
let voiceBargeIn: (() => void) | null = null;
let voiceBargeAbort: (() => void) | null = null;
let voiceSubmit: ((text?: string, meta?: VoiceSubmitMeta) => void) | null = null;
let voicePlayback: (() => boolean) | null = null;
let voiceListen: (() => DictationAdapter.Session | null) | null = null;

export const loadVoiceMode = () => import("./voice-engine");

const HEARD_CUTS_KEPT = 64;

function setRecent<V>(map: Map<string, V>, key: string, value: V): void {
  map.delete(key);
  map.set(key, value);
  if (map.size > HEARD_CUTS_KEPT) map.delete(map.keys().next().value as string);
}

const pendingHeardCuts = new Map<string, { offset: number }>();

export function setPendingHeardCut(messageId: string, cut: { offset: number }): void {
  setRecent(pendingHeardCuts, messageId, cut);
}

export function pendingHeardCut(messageId: string): { offset: number } | null {
  return pendingHeardCuts.get(messageId) ?? null;
}

export function clearPendingHeardCut(messageId: string): void {
  pendingHeardCuts.delete(messageId);
}

// null marks a cleared cut; a missing key means none was written.
const writtenHeardCuts = new Map<string, { offset: number; at: number } | null>();

export function noteWrittenHeardCut(messageId: string, heard: { offset: number; at: number } | null): void {
  setRecent(writtenHeardCuts, messageId, heard);
}

export function writtenHeardMetadata(messageId: string): Record<string, unknown> | undefined {
  if (!writtenHeardCuts.has(messageId)) return undefined;
  const heard = writtenHeardCuts.get(messageId);
  return heard ? { voiceHeard: heard } : {};
}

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

/** Call inside the click that turns voice mode on: Safari and Firefox start audio only in a user gesture. */
export function primeVoiceCapture(): void {
  if (typeof window === "undefined") return;
  const Ctor =
    window.AudioContext ??
    (window as unknown as { webkitAudioContext?: typeof AudioContext })
      .webkitAudioContext;
  if (!Ctor) return;
  if (!voiceCaptureCtx || voiceCaptureCtx.state === "closed") {
    try {
      voiceCaptureCtx = new Ctor();
    } catch {
      voiceCaptureCtx = null;
      return;
    }
  }
  void voiceCaptureCtx.resume().catch(() => {});
}

export function getVoiceCaptureContext(): AudioContext | null {
  return voiceCaptureCtx && voiceCaptureCtx.state !== "closed" ? voiceCaptureCtx : null;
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
  if (next === "off" && voiceCaptureCtx) {
    void voiceCaptureCtx.close().catch(() => {});
    voiceCaptureCtx = null;
  }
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

// The orb's End control: the composer toggle's turn-off, never a turn-on.
export function requestVoiceEnd(): void {
  if (voiceMode !== "off") voiceToggle?.();
}

export function requestVoiceToggle(): void {
  if (voiceToggle) {
    voiceToggle();
    return;
  }
  voiceTogglesPending += 1;
  void getVoicePlayContext()?.resume().catch(() => {});
  primeVoiceCapture();
  if (!voiceRequested) {
    voiceRequested = true;
    for (const listener of voiceRequestedListeners) listener();
  }
  void loadVoiceMode().catch(() => {});
}

/** Also drops toggles queued while the engine loads, so none replays to turn voice on. */
export function requestVoiceOff(): void {
  voiceTogglesPending = 0;
  if (voiceMode === "off") return;
  if (voiceToggle) voiceToggle();
  else setLoopMode("off");
}

export function registerVoiceThreadReset(fn: ((prevThreadId: string | null) => void) | null): void {
  voiceThreadReset = fn;
}

// Must not call the plain toggle: that turned voice OFF on every new chat.
export function requestVoiceThreadReset(prevThreadId: string | null): void {
  voiceThreadReset?.(prevThreadId);
}

// Left going, the old run kept generating beside the new chat's run under the same voice.
export function voiceRunToStop(
  prevThreadId: string | null,
  voicedThreadId: string | null,
  runningByThreadId: Record<string, boolean>,
): string | null {
  if (!prevThreadId || prevThreadId !== voicedThreadId) return null;
  return runningByThreadId[prevThreadId] ? prevThreadId : null;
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

type ToolCallInfo = { toolName: string; args: unknown };
let toolCallDescriber: ((toolCallId: string) => ToolCallInfo | null) | null = null;

export function registerToolCallDescriber(
  fn: ((toolCallId: string) => ToolCallInfo | null) | null,
): void {
  toolCallDescriber = fn;
}

export function describeToolCall(toolCallId: string): ToolCallInfo | null {
  return toolCallDescriber?.(toolCallId) ?? null;
}

let voiceEarlyInterject: ((fragment: string) => void) | null = null;

export function registerVoiceEarlyInterject(fn: ((fragment: string) => void) | null): void {
  voiceEarlyInterject = fn;
}

export function requestVoiceEarlyInterject(fragment: string): void {
  voiceEarlyInterject?.(fragment);
}

// confirmedEarly: Smart Turn ended the turn, so no coalesce window is needed.
export type VoiceSubmitMeta = { turnId?: string; confirmedEarly?: boolean };

export function registerVoiceSubmit(fn: ((text?: string, meta?: VoiceSubmitMeta) => void) | null): void {
  voiceSubmit = fn;
}

// A no-op outside voice mode: that is what leaves the plain Dictate button filling the composer without sending.
export function requestVoiceSubmit(text?: string, meta?: VoiceSubmitMeta): void {
  voiceSubmit?.(text, meta);
}

// Unsent until its run starts; live until its first audio plays.
export type VoiceTurnEnd = "barged" | "cancelled" | "noTts" | "typed" | "superseded";
let unsentTurnId: string | null = null;
let liveTurnId: string | null = null;

export function noteVoiceTurn(turnId: string | undefined): void {
  if (turnId) unsentTurnId ??= turnId;
}

export function sendVoiceTurn(): string | null {
  if (!unsentTurnId) return null;
  liveTurnId = unsentTurnId;
  unsentTurnId = null;
  return liveTurnId;
}

export function liveVoiceTurn(): string | null {
  return liveTurnId;
}

export function settleVoiceTurn(turnId: string | null | undefined): void {
  if (turnId && liveTurnId === turnId) liveTurnId = null;
}

export function dropVoiceTurn(turnId: string | undefined): boolean {
  if (!turnId || unsentTurnId !== turnId) return false;
  unsentTurnId = null;
  return true;
}

export function dropUnsentVoiceTurn(): string | null {
  const turnId = unsentTurnId;
  unsentTurnId = null;
  return turnId;
}

export function endVoiceTurns(liveOnly = false): string[] {
  const ended = [liveTurnId, liveOnly ? null : unsentTurnId].filter((id): id is string => Boolean(id));
  liveTurnId = null;
  if (!liveOnly) unsentTurnId = null;
  return ended;
}

let voiceTypedSubmit: ((box: string) => boolean) | null = null;

export function registerVoiceTypedSubmit(fn: ((box: string) => boolean) | null): void {
  voiceTypedSubmit = fn;
}

// False means the box is only what voice put there, so the caller ends the spoken turn instead.
export function requestVoiceTypedSubmit(box: string): boolean {
  return voiceTypedSubmit?.(box) ?? false;
}

let voicePauseToggle: (() => void) | null = null;

export function registerVoicePauseToggle(fn: (() => void) | null): void {
  voicePauseToggle = fn;
}

export function requestVoicePauseToggle(): void {
  voicePauseToggle?.();
}

let voiceStopSpeaking: (() => void) | null = null;

export function registerVoiceStopSpeaking(fn: (() => void) | null): void {
  voiceStopSpeaking = fn;
}

export function requestVoiceStopSpeaking(): void {
  voiceStopSpeaking?.();
}

export function registerVoicePlayback(fn: (() => boolean) | null): void {
  voicePlayback = fn;
}

export function isVoicePlaybackActive(): boolean {
  return voicePlayback?.() ?? false;
}

let voiceReplyText: (() => string) | null = null;

export function registerVoiceReplyText(fn: (() => string) | null): void {
  voiceReplyText = fn;
}

/** The reply being spoken, so a transcript of its own leak is never a turn. */
export function getVoiceReplyText(): string {
  return voiceReplyText?.() ?? "";
}

let voiceParkedText: (() => string) | null = null;

export function registerVoiceParkedText(fn: (() => string) | null): void {
  voiceParkedText = fn;
}

export function getVoiceParkedText(): string {
  return voiceParkedText?.() ?? "";
}

export function registerVoiceListen(
  fn: () => DictationAdapter.Session | null,
): void {
  voiceListen = fn;
}

export function startVoiceListen(): DictationAdapter.Session | null {
  return voiceListen?.() ?? null;
}

let voiceSpokenAudio: ((threadId: string | null, wavBase64: string) => void) | null = null;

export function registerVoiceSpokenAudio(
  fn: ((threadId: string | null, wavBase64: string) => void) | null,
): void {
  voiceSpokenAudio = fn;
}

export function publishVoiceSpokenAudio(threadId: string | null, wavBase64: string): void {
  voiceSpokenAudio?.(threadId, wavBase64);
}
