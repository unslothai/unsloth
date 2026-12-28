// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { CreateTool } from "@/features/create";
import { AiSpeechIcon } from "@/lib/hugeicons-derived";
import type { IconSvgElement } from "@hugeicons/react";
import {
  ArrowReloadHorizontalIcon,
  CleanIcon,
  ClosedCaptionIcon,
  Edit03Icon,
  MusicThreeIcon,
  SplitIcon,
  UserMultipleIcon,
  VolumeHighIcon,
} from "@hugeicons/core-free-icons";
import type { SimpleTool } from "./jobs";

export type PageTool = SimpleTool | "voices";

export const SIMPLE_TOOLS: readonly (CreateTool & {
  id: Exclude<PageTool, "clone" | "design" | "sounds" | "clean">;
})[] = [
  { id: "speak", label: "Create", icon: AiSpeechIcon, hint: "Text to speech" },
  {
    id: "voices",
    label: "Voices",
    icon: UserMultipleIcon,
    hint: "Hear, copy or describe a voice",
  },
  {
    id: "music",
    label: "Music",
    icon: MusicThreeIcon,
    hint: "Songs, tunes and sound effects",
  },
  {
    id: "convert",
    label: "Change voice",
    icon: ArrowReloadHorizontalIcon,
    hint: "The same words in another voice",
    gap: true,
  },
  {
    id: "edit",
    label: "Edit words",
    icon: Edit03Icon,
    hint: "Rewrite what a recording says",
  },
  {
    id: "separate",
    label: "Clean & split",
    icon: CleanIcon,
    hint: "Take the noise away, or a song apart",
  },
  {
    id: "transcribe",
    label: "Transcribe",
    icon: ClosedCaptionIcon,
    hint: "Turn talking into text",
    gap: true,
  },
];

interface Side {
  id: SimpleTool;
  label: string;
  icon: IconSvgElement;
}

export const PAIRS: Partial<Record<PageTool, readonly [Side, Side]>> = {
  music: [
    { id: "music", label: "Music", icon: MusicThreeIcon },
    { id: "sounds", label: "Sound", icon: VolumeHighIcon },
  ],
  separate: [
    { id: "clean", label: "Remove noise", icon: CleanIcon },
    { id: "separate", label: "Split into parts", icon: SplitIcon },
  ],
};

const TABS: Partial<Record<PageTool, PageTool>> = {
  clone: "speak",
  design: "voices",
  sounds: "music",
  clean: "separate",
};

export const tabOf = (tool: PageTool): PageTool => TABS[tool] ?? tool;

export const pairOf = (tool: PageTool) => PAIRS[tabOf(tool)] ?? null;

export const iconOf = (tool: PageTool): IconSvgElement | undefined =>
  (pairOf(tool)?.find(({ id }) => id === tool) ??
    SIMPLE_TOOLS.find(({ id }) => id === tabOf(tool)))?.icon;

export const VERBS: Record<SimpleTool, string> = {
  speak: "Speak",
  clone: "Speak",
  design: "Make the voice",
  edit: "Change it",
  convert: "Change the voice",
  music: "Make it",
  sounds: "Make it",
  separate: "Split it",
  clean: "Clean it",
  transcribe: "Write it down",
};

export const SEARCHES: Record<PageTool, string> = {
  speak: "Search your clips",
  clone: "Search your clips",
  design: "Search voices you made",
  edit: "Search your edits",
  convert: "Search your new voices",
  music: "Search your music",
  sounds: "Search your music",
  separate: "Search your recordings",
  clean: "Search your recordings",
  transcribe: "Search what was said",
  voices: "Search voices",
};
