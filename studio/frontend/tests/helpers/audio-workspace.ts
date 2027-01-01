// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { readSrc, registerBundlerResolver } from "./kit.ts";

registerBundlerResolver();
const { rowOnPage } = await import("../../src/features/audio/page-models.ts");

type PageRow = Parameters<typeof rowOnPage>[1];

export const listsOn = (
  row: Partial<PageRow>,
  page: Parameters<typeof rowOnPage>[0],
): boolean => rowOnPage(page, { ...row, id: row.id ?? "" }, { isMac: false });

export const AUDIO_WORKSPACE_FILES = [
  "features/audio/audio-page.tsx",
  "features/audio/hooks/use-stt-sidecar.ts",
  "features/audio/hooks/use-transcription.ts",
  "features/audio/hooks/use-audio-gallery.tsx",
  "features/audio/hooks/use-audio-model-slot.ts",
  "features/audio/hooks/use-speech-generation.ts",
  "features/audio/hooks/use-generation-run.ts",
  "features/audio/hooks/use-audio-handoff.ts",
  "features/audio/pages/transcribe-page.tsx",
  "features/audio/components/instructions-fields.tsx",
  "features/audio/tools/registry.tsx",
  "features/audio/audio-workspace-constants.ts",
  "features/audio/audio-workspace-utils.ts",
  "features/audio/components/field.tsx",
  "features/audio/components/clip-card.tsx",
  "features/audio/components/run-settings.tsx",
  "features/audio/simple/box.tsx",
  "features/audio/simple/options.tsx",
  "features/audio/simple/simple-page.tsx",
  "features/audio/simple/tool-boxes.tsx",
] as const;

export type AudioWorkspaceFile = (typeof AUDIO_WORKSPACE_FILES)[number];

export function readAudioWorkspaceSource(): string {
  return AUDIO_WORKSPACE_FILES.map((file) => readSrc(file)).join("\n");
}
