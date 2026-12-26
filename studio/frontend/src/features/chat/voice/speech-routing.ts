// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface SpeechVoiceOverride {
  engine?: "system" | "studio" | "custom";
  studioModel?: string;
  studioModelVariant?: string;
  studioVoiceId?: string;
  systemVoiceURI?: string;
  providerVoice?: string;
  providerId?: string;
  providerModel?: string;
  providerInstructions?: string;
  rate?: number;
  pitch?: number;
}

export interface RoutedSpeech {
  text: string;
  voice: SpeechVoiceOverride | null;
}

type SpeechRouter = (text: string) => RoutedSpeech | null;

const routers = new Set<SpeechRouter>();

export function registerSpeechRouter(router: SpeechRouter): () => void {
  routers.add(router);
  return () => {
    routers.delete(router);
  };
}

export function routeSpeech(text: string): RoutedSpeech | null {
  for (const router of routers) {
    const routed = router(text);
    if (routed) return routed;
  }
  return null;
}

let automatic = false;

/** Auto read may not load a model; the flag covers only the synchronous speak(). */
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
