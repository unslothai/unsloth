// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { PanelField } from "@/features/create";
import type { NativeAudioInstructionsKind } from "../audio-page-policy";


export function InstructionsField({
  instructionsKind,
  musicNeedsDescription,
  voiceRequired = false,
  cloning = false,
  disabled = false,
  audioInstructions,
  setAudioInstructions,
}: {
  instructionsKind: NativeAudioInstructionsKind;
  musicNeedsDescription: boolean;
  voiceRequired?: boolean;
  /** Clone's copy: the description shapes the cloned voice's delivery. */
  cloning?: boolean;
  disabled?: boolean;
  audioInstructions: string;
  setAudioInstructions: (value: string) => void;
}) {
  const label =
    instructionsKind === "music"
      ? "Music description"
      : instructionsKind === "scene"
        ? "Scene"
        : instructionsKind === "voice"
          ? "Voice and style"
          : "Style";
  return (
    <PanelField
      label={label}
      hint={
        instructionsKind === "music"
          ? musicNeedsDescription
            ? "Genre, tempo, mood, vocals and arrangement. This model needs it beside the lyrics."
            : "Genre, tempo, mood, vocals and arrangement. Without it, the text above is the prompt."
          : instructionsKind === "scene"
            ? "Where it was recorded: the room, the microphone, what is heard behind the voice."
            : instructionsKind === "voice"
              ? cloning
                ? "How the cloned voice should deliver the text, such as its mood, pace or tone."
                : voiceRequired
                  ? "This model makes a voice from your words. Describe its accent, age and delivery."
                  : "How the voice should sound: its accent, age, mood and pace."
              : "Speaking style, emotion, pace or delivery."
      }
    >
      <Textarea
        id="audio-instructions"
        aria-label={label}
        rows={2}
        value={audioInstructions}
        disabled={disabled}
        onChange={(event) => setAudioInstructions(event.target.value)}
        placeholder={
          instructionsKind === "music"
            ? "Acoustic pop, 96 BPM, warm female lead, fingerpicked guitar and soft piano"
            : instructionsKind === "scene"
              ? "Close microphone in a quiet, softly treated room"
              : instructionsKind === "voice"
                ? cloning
                  ? "Calm and warm, speaking a little slowly"
                  : "A warm, low female voice, speaking slowly and calmly"
                : "Warm, measured delivery with a calm, conversational tone"
        }
      />
    </PanelField>
  );
}

export function MossLanguageField({
  audioLanguage,
  setAudioLanguage,
}: {
  audioLanguage: string;
  setAudioLanguage: (value: string) => void;
}) {
  return (
    <PanelField
      label="Language"
      hint="A language tag helps this model, such as English, Arabic or French."
    >
      <Input
        id="audio-language"
        aria-label="Language"
        value={audioLanguage}
        onChange={(event) => setAudioLanguage(event.target.value)}
        placeholder="English"
      />
    </PanelField>
  );
}
