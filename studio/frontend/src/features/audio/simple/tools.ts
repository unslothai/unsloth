// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { CreateTool } from "@/features/create";
import { AiSpeechIcon, UserVoiceIcon, VoiceIsolatorIcon } from "@/lib/hugeicons-derived";
import type { IconSvgElement } from "@hugeicons/react";
import {
  ArrowReloadHorizontalIcon,
  BookOpen02Icon,
  CleanIcon,
  ClosedCaptionIcon,
  Copy02Icon,
  Edit03Icon,
  MagicWand01Icon,
  MusicThreeIcon,
  PodcastIcon,
  QuillWrite01Icon,
  SplitIcon,
  VolumeHighIcon,
} from "@hugeicons/core-free-icons";
import type { SimpleTool } from "./jobs";

export type PageTool = SimpleTool | "voices";
export type AudioPillarId =
  | "speak"
  | "voices"
  | "music"
  | "sounds"
  | "convert"
  | "edit"
  | "separate"
  | "transcribe";
export type AudioIntentId = PageTool | "story" | "podcast" | "remix";

export const SIMPLE_TOOLS: readonly (CreateTool & {
  id: AudioPillarId;
})[] = [
  { id: "speak", label: "Speech", icon: AiSpeechIcon },
  {
    id: "voices",
    label: "Voices",
    icon: UserVoiceIcon,
  },
  {
    id: "music",
    label: "Music",
    icon: MusicThreeIcon,
  },
  {
    id: "sounds",
    label: "Sounds",
    icon: VolumeHighIcon,
  },
  {
    id: "convert",
    label: "Change voice",
    icon: ArrowReloadHorizontalIcon,
    gap: true,
  },
  {
    id: "edit",
    label: "Edit words",
    icon: Edit03Icon,
  },
  {
    id: "separate",
    label: "Clean & split",
    icon: VoiceIsolatorIcon,
  },
  {
    id: "transcribe",
    label: "Transcribe",
    icon: ClosedCaptionIcon,
    gap: true,
  },
];

export interface IntentOption {
  id: AudioIntentId;
  label: string;
  mobileLabel: string;
  name: string;
  description: string;
  icon: IconSvgElement;
  keywords?: string;
}

export const INTENTS: Partial<Record<AudioPillarId, readonly IntentOption[]>> = {
  speak: [
    {
      id: "speak",
      label: "Speak",
      mobileLabel: "Speak",
      name: "Text to speech",
      description: "Turn any text into a natural voice.",
      icon: AiSpeechIcon,
      keywords: "tts voice say talk speech",
    },
    {
      id: "story",
      label: "Read a story",
      mobileLabel: "Story",
      name: "Cast a story",
      description: "Give every character a voice. Opens PDF, EPUB, Word & text.",
      icon: BookOpen02Icon,
      keywords: "audiobook book chapter narration pdf epub docx multi-voice",
    },
    {
      id: "podcast",
      label: "Podcast",
      mobileLabel: "Podcast",
      name: "Make a podcast",
      description: "Multi-speaker conversation with a voice for each host.",
      icon: PodcastIcon,
      keywords: "dialogue interview hosts show conversation multi-speaker",
    },
    {
      id: "clone",
      label: "Clone voice",
      mobileLabel: "Clone",
      name: "Clone a voice",
      description: "Say anything in the voice from a short recording.",
      icon: Copy02Icon,
      keywords: "copy mimic sample reference voice cloning",
    },
  ],
  voices: [
    {
      id: "voices",
      label: "All voices",
      mobileLabel: "Voices",
      name: "Voice library",
      description: "Hear ready-made voices or manage your saved voices.",
      icon: UserVoiceIcon,
      keywords: "library speakers saved presets",
    },
    {
      id: "design",
      label: "Design voice",
      mobileLabel: "Design",
      name: "Create a voice",
      description: "Describe a voice, preview it, and save it for later.",
      icon: QuillWrite01Icon,
      keywords: "describe prompt new custom voice design",
    },
  ],
  music: [
    {
      id: "music",
      label: "New song",
      mobileLabel: "New song",
      name: "Create music",
      description: "Describe any song, mood, instruments, or lyrics.",
      icon: MusicThreeIcon,
      keywords: "song track melody lyrics instrumental compose",
    },
    {
      id: "remix",
      label: "Change song",
      mobileLabel: "Change song",
      name: "Change a song",
      description: "Upload a song and describe what should sound different.",
      icon: MagicWand01Icon,
      keywords: "remix edit cover style transfer song",
    },
  ],
  separate: [
    {
      id: "clean",
      label: "Remove noise",
      mobileLabel: "Remove noise",
      name: "Clean up audio",
      description: "Take background noise away and keep the voice.",
      icon: CleanIcon,
      keywords: "denoise enhance restore isolate voice",
    },
    {
      id: "separate",
      label: "Split stems",
      mobileLabel: "Split stems",
      name: "Split a song",
      description: "Separate vocals, drums, bass and other instruments.",
      icon: SplitIcon,
      keywords: "stems demucs vocals drums bass karaoke",
    },
  ],
};

export const ALL_AUDIO_TOOLS: readonly (IntentOption & { pillar: AudioPillarId })[] = [
  ...(INTENTS.speak ?? []).map((item) => ({ ...item, pillar: "speak" as const })),
  ...(INTENTS.voices ?? []).map((item) => ({ ...item, pillar: "voices" as const })),
  ...(INTENTS.music ?? []).map((item) => ({ ...item, pillar: "music" as const })),
  {
    id: "sounds",
    pillar: "sounds",
    label: "Sounds",
    mobileLabel: "Sounds",
    name: "Create sounds",
    description: "Describe any sound: rain, a door, footsteps, a crowd.",
    icon: VolumeHighIcon,
    keywords: "sfx foley ambient noise effect",
  },
  {
    id: "convert",
    pillar: "convert",
    label: "Change voice",
    mobileLabel: "Change voice",
    name: "Change a voice",
    description: "Keep the words and timing, give them a new voice.",
    icon: ArrowReloadHorizontalIcon,
    keywords: "voice conversion vc swap voice singing",
  },
  {
    id: "edit",
    pillar: "edit",
    label: "Edit words",
    mobileLabel: "Edit words",
    name: "Edit a recording",
    description: "Change the spoken words while keeping the same voice.",
    icon: Edit03Icon,
    keywords: "fix replace words speech edit transcript",
  },
  ...(INTENTS.separate ?? []).map((item) => ({ ...item, pillar: "separate" as const })),
  {
    id: "transcribe",
    pillar: "transcribe",
    label: "Transcribe",
    mobileLabel: "Transcribe",
    name: "Transcribe audio",
    description: "Turn a recording, or live microphone, into timed text.",
    icon: ClosedCaptionIcon,
    keywords: "stt speech to text captions subtitles dictating",
  },
];

const TABS: Partial<Record<AudioIntentId, AudioPillarId>> = {
  speak: "speak",
  story: "speak",
  podcast: "speak",
  clone: "speak",
  voices: "voices",
  design: "voices",
  music: "music",
  remix: "music",
  sounds: "sounds",
  convert: "convert",
  edit: "edit",
  clean: "separate",
  separate: "separate",
  transcribe: "transcribe",
};

export const tabOf = (tool: AudioIntentId): AudioPillarId =>
  TABS[tool] ?? "speak";

export const intentsFor = (tool: AudioIntentId): readonly IntentOption[] | null =>
  INTENTS[tabOf(tool)] ?? null;

/** Keeps clip lists scoped to each tool's natural output type. */
const CLIP_GROUPS: Partial<Record<PageTool, PageTool>> = {
  clone: "speak",
  clean: "separate",
};

export const clipGroupOf = (tool: PageTool): PageTool =>
  CLIP_GROUPS[tool] ?? tool;

/** Remembers the last active simple tool when moving between multi-tool pillars. */
export const pillarToolsOf = (pillar: AudioPillarId): readonly SimpleTool[] | null => {
  switch (pillar) {
    case "speak":
      return ["speak", "clone"];
    case "separate":
      return ["clean", "separate"];
    default:
      return null;
  }
};

export const iconOf = (tool: AudioIntentId): IconSvgElement | undefined =>
  ALL_AUDIO_TOOLS.find(({ id }) => id === tool)?.icon ??
  SIMPLE_TOOLS.find(({ id }) => id === tabOf(tool))?.icon;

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
  sounds: "Search your sounds",
  separate: "Search your recordings",
  clean: "Search your recordings",
  transcribe: "Search what was said",
  voices: "Search voices",
};
