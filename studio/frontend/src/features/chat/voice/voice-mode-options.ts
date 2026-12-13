// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type VoiceRolloutSetting =
  | "clauseFirstChunk"
  | "speechNormalize"
  | "heardCut";

export const VOICE_ROLLOUT_DEFAULTS: Readonly<Record<VoiceRolloutSetting, boolean>> = {
  clauseFirstChunk: true,
  speechNormalize: true,
  heardCut: true,
};

export type VoiceReplyInstruction = "conversation" | "spoken" | "custom" | "none";
export const VOICE_REPLY_INSTRUCTIONS: readonly VoiceReplyInstruction[] = ["conversation", "spoken", "custom", "none"];
export const DEFAULT_VOICE_REPLY_INSTRUCTION: VoiceReplyInstruction = "conversation";
export const VOICE_CUSTOM_INSTRUCTION_MAX = 2000;

/** smartTurnJudge also needs the text judge to agree the turn is finished. */
export type VoiceTurnEnding = "smartTurnJudge" | "smartTurn" | "wait";
export const VOICE_TURN_ENDINGS: readonly VoiceTurnEnding[] = ["smartTurn", "smartTurnJudge", "wait"];
export const DEFAULT_VOICE_TURN_ENDING: VoiceTurnEnding = "smartTurn";

/** How a transcribed turn is checked before it's sent. A fixed pause never holds a turn. */
// Fixed pause waits its full pause, question or not.
export function endsEarlyOnQuestion(turnEnding: VoiceTurnEnding): boolean {
  return turnEnding !== "wait";
}

export function turnCheck(turnEnding: VoiceTurnEnding, soundedFinished: boolean): "none" | "fused" | "cutOff" | "judge" {
  if (turnEnding === "wait") return "none";
  if (!soundedFinished) return "judge";
  return turnEnding === "smartTurnJudge" ? "fused" : "cutOff";
}
/** Text judge's confidence bar, 0 to 1. */
export const TURN_JUDGE_BAR = { min: 0.3, max: 0.95, step: 0.05, default: 0.65 } as const;
