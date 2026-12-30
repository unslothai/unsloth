// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ModelSelectorChangeMeta } from "../../model-picker/components/model-selector/types.ts";
import type { SelectedModelView } from "../types";
import type { HubModelRunSelection } from "./model-run-selection.ts";

/** The folders whose models the Images, Video and Audio pages list themselves. */
const OWN_SOURCES: ReadonlySet<string> = new Set(["custom", "models_dir", "lmstudio"]);

export function isOwnFileModel(
  model: Pick<SelectedModelView, "kind" | "localSource">,
): boolean {
  return model.kind === "local" && OWN_SOURCES.has(model.localSource ?? "");
}

/** The pick as the page's own model menu sends it. */
export function ownMediaPickMeta(
  model: Pick<SelectedModelView, "isGguf" | "audioType">,
  task: string | null,
  selection: HubModelRunSelection,
): ModelSelectorChangeMeta {
  return {
    source: "local",
    isLora: false,
    isDownloaded: true,
    pipelineTag: task,
    audioType: model.audioType ?? null,
    familyOverrideRequired: false,
    ...(model.isGguf ? { isGguf: true } : {}),
    ...(selection.ggufVariant ? { ggufVariant: selection.ggufVariant } : {}),
    ...(selection.ggufFilename ? { ggufFilename: selection.ggufFilename } : {}),
    ...(selection.expectedBytes ? { expectedBytes: selection.expectedBytes } : {}),
  };
}

const UNSUPPORTED_TASK_TAGS: Readonly<Record<string, string>> = {
  // The inventory does not say which of the two.
  "image-diffusion-unsupported": "image-or-video",
  "speech-recognition-unsupported": "automatic-speech-recognition",
};

/** The Hub's tag, else what the file itself says: an own file has no Hub card. */
export function shownTaskTag(
  model: Pick<SelectedModelView, "pipelineTag" | "task">,
): string | undefined {
  if (model.pipelineTag) return model.pipelineTag;
  // The inventory calls any GGUF it cannot place text-generation.
  if (!model.task || model.task === "text-generation") return undefined;
  return UNSUPPORTED_TASK_TAGS[model.task] ?? model.task;
}
