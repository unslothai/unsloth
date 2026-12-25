// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { VoiceMode } from "./voice-loop-bridge";

export type VoiceOrbState =
  | "waiting"
  | "listening"
  | "transcribing"
  | "thinking"
  | "generating"
  | "synthesizing"
  | "speaking"
  | "hearing"
  | "loading"
  | "paused"
  | "switching"
  | "downloading"
  | "needsDownload";

export type VoiceOrbInputs = {
  voiceMode: VoiceMode;
  hasChatModel: boolean;
  voiceSlotLoading: boolean;
  voiceInputsLoading?: boolean;
  voiceHearing: boolean;
  isPlaying: boolean;
  voiceTranscribing: boolean;
  isThreadRunning: boolean;
  isReasoning: boolean;
  isSpeaking: boolean;
  voicePaused?: boolean;
  chatSwitching?: boolean;
  sttDownload?: "needed" | "downloading" | null;
};

type VoiceOrbDecision =
  | { kind: "set"; state: VoiceOrbState | null }
  | { kind: "hold" };

const set = (state: VoiceOrbState | null): VoiceOrbDecision => ({
  kind: "set",
  state,
});

export function deriveOrbState(inputs: VoiceOrbInputs): VoiceOrbDecision {
  if (inputs.voiceMode !== "active") return set(null);
  if (!inputs.hasChatModel) return set(inputs.chatSwitching ? "switching" : "waiting");
  if (inputs.sttDownload === "downloading") return set("downloading");
  if (inputs.sttDownload === "needed") return set("needsDownload");
  if (inputs.voicePaused) return set("paused");
  // Grey-blue, not the lilac of TTS synthesis, so warming up never reads as ready or as speech.
  if (inputs.voiceSlotLoading || inputs.voiceInputsLoading) return set("loading");
  if (inputs.voiceHearing) return set("hearing");
  if (inputs.isPlaying) return set("speaking");
  if (inputs.voiceTranscribing) return set("transcribing");
  if (inputs.isThreadRunning && inputs.isReasoning) return set("thinking");
  if (inputs.isThreadRunning) return set("generating");
  if (inputs.isSpeaking) return { kind: "hold" };
  return set("listening");
}
