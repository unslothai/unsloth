// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ArrowReloadHorizontalIcon,
  ArrowRight04Icon,
  ArrowTurnBackwardIcon,
  BookOpen02Icon,
  ClosedCaptionIcon,
  Download01Icon,
  Edit03Icon,
  FloppyDiskIcon,
  QuillWrite01Icon,
  RepeatIcon,
  SlidersHorizontalIcon,
  SplitIcon,
  TextAlignLeft01Icon,
} from "@hugeicons/core-free-icons";

import { AiSpeechIcon } from "@/lib/hugeicons-derived";
import type { AudioGalleryClip } from "../api";
import { DESIGN_LINE } from "../simple/jobs";
import { clipWorkflow } from "../workflows";
import type { RecordStep } from "./record-page";

export interface StepActions {
  again: (clip: AudioGalleryClip) => void;
  sayMore: (clip: AudioGalleryClip) => void;
  send: (clip: AudioGalleryClip) => Partial<Record<string, () => void>>;
  longer: (clip: AudioGalleryClip) => void;
  saveVoice: (clip: AudioGalleryClip) => void;
  leave: () => void;
}

const nothing = () => undefined;

export function recordSteps(
  clip: AudioGalleryClip,
  actions: StepActions,
): RecordStep[] {
  const send = actions.send(clip);
  const then = (run: (() => void) | undefined) =>
    run &&
    (() => {
      actions.leave();
      run();
    });
  const step = (
    id: string,
    label: string,
    icon: RecordStep["icon"],
    run: (() => void) | undefined,
  ): RecordStep[] => {
    const go = then(run);
    return go ? [{ id, label, icon, run: go }] : [];
  };
  const sound: RecordStep = {
    id: "sound",
    label: "Trim and effects",
    icon: SlidersHorizontalIcon,
    run: nothing,
  };
  const keep = (label: string): RecordStep => ({
    id: "voice",
    label,
    icon: FloppyDiskIcon,
    run: () => actions.saveVoice(clip),
  });
  const workflow = clipWorkflow(clip);
  const mode = clip.settings?.mode;
  if (workflow === "music") {
    if (mode === "sfx")
      return [
        ...step("again", "Make another", RepeatIcon, () => actions.again(clip)),
        sound,
      ];
    return [
      ...step("split", "Split into parts", SplitIcon, send.separate),
      { id: "redo", label: "Redo a part", icon: Edit03Icon, run: nothing },
      ...step("longer", "Make it longer", ArrowRight04Icon, () =>
        actions.longer(clip),
      ),
      ...step("singer", "New singer", ArrowReloadHorizontalIcon, send.convert),
      ...step("again", "Change the lyrics", TextAlignLeft01Icon, () =>
        actions.again(clip),
      ),
      sound,
    ];
  }
  if (workflow === "separate") {
    return [
      ...step(
        "singer",
        clip.role === "vocals" ? "New singer" : "Another voice",
        ArrowReloadHorizontalIcon,
        send.convert,
      ),
      keep("Keep the voice"),
      ...step("words", "Write down the words", ClosedCaptionIcon, send.transcribe),
    ];
  }
  const read = { story: "Change the story", talk: "Change the podcast", long: "Change the text" }[clip.role ?? ""];
  if (read) return [...step("again", read, BookOpen02Icon, () => actions.again(clip)), sound];
  if (clip.prompt === DESIGN_LINE && clip.settings?.instructions)
    return [
      keep("Keep this voice"),
      ...step("again", "Change the description", QuillWrite01Icon, () =>
        actions.again(clip),
      ),
      sound,
    ];
  const voiced = workflow === "clone";
  return [
    ...(voiced
      ? step("more", "Say something new", AiSpeechIcon, () =>
          actions.sayMore(clip),
        )
      : step("again", "Use again", ArrowTurnBackwardIcon, () => actions.again(clip))),
    ...step("word", "Change a word", Edit03Icon, send.edit),
    ...step("other", "Another voice", ArrowReloadHorizontalIcon, send.convert),
    sound,
    ...(voiced
      ? []
      : [keep("Keep this voice")]),
  ];
}

export const partSteps = (
  download: () => void,
  save: () => void,
): RecordStep[] => [
  { id: "save", label: "Download", icon: Download01Icon, run: download },
  { id: "voice", label: "Keep as a voice", icon: FloppyDiskIcon, run: save },
];
