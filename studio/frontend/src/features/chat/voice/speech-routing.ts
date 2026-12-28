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

const routers = new Map<SpeechRouter, string | undefined>();

export function registerSpeechRouter(router: SpeechRouter, threadId?: string): () => void {
  routers.set(router, threadId);
  return () => {
    routers.delete(router);
  };
}

export function routeSpeech(text: string, threadId?: string): RoutedSpeech | null {
  for (const [router, owner] of routers) {
    if (owner !== threadId) continue;
    const routed = router(text);
    if (routed) return routed;
  }
  return null;
}

let automatic = false;

/** Auto read may not load models; flag covers only synchronous speak(). */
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

const autoReadThreads = new Set<{ threadId: string }>();

export function setThreadAutoRead(threadId: string): () => void {
  const registration = { threadId };
  autoReadThreads.add(registration);
  return () => {
    autoReadThreads.delete(registration);
  };
}

export function threadAutoReads(...threadIds: (string | null | undefined)[]): boolean {
  for (const { threadId } of autoReadThreads) {
    if (threadId && threadIds.includes(threadId)) return true;
  }
  return false;
}
