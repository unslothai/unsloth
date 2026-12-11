// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Per-message voice for read aloud; unset fields fall back to Settings → Voice. */
export interface SpeechVoiceOverride {
  engine?: "system" | "studio" | "custom";
  studioModel?: string;
  studioModelVariant?: string;
  studioVoiceId?: string;
  systemVoiceURI?: string;
  providerVoice?: string;
  rate?: number;
  pitch?: number;
}

export interface RoutedSpeech {
  text: string;
  voice: SpeechVoiceOverride | null;
}

type SpeechRouter = (text: string) => RoutedSpeech | null;

const routers = new Set<SpeechRouter>();

/**
 * A mounted chat registers one so read aloud can pick the speaker's voice: the speech
 * adapter is handed only the message text. Returns the unregister function.
 */
export function registerSpeechRouter(router: SpeechRouter): () => void {
  routers.add(router);
  return () => {
    routers.delete(router);
  };
}

/** The first router that recognises the text decides its voice and what is spoken. */
export function routeSpeech(text: string): RoutedSpeech | null {
  for (const router of routers) {
    const routed = router(text);
    if (routed) return routed;
  }
  return null;
}

let automatic = false;

/** Speech started by auto read rather than a play click: it may not load a model. assistant-ui
 *  hands speak() to the adapter synchronously, so the flag covers exactly that call. */
export function speakAutomatically(speak: () => void): void {
  automatic = true;
  try {
    speak();
  } finally {
    automatic = false;
  }
}

export function speechIsAutomatic(): boolean {
  return automatic;
}

// Chats that read each finished reply aloud even with the global Read replies aloud off.
const autoReadThreads = new Set<string>();

export function setThreadAutoRead(threadId: string): () => void {
  autoReadThreads.add(threadId);
  return () => {
    autoReadThreads.delete(threadId);
  };
}

export function threadAutoReads(...threadIds: (string | null | undefined)[]): boolean {
  return threadIds.some((id) => Boolean(id && autoReadThreads.has(id)));
}
