// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  isChatTask,
  normalizePathId,
} from "@/components/assistant-ui/composer-model-picker/picker-model";
import type { LocalModelInfo } from "@/features/hub";
import type { LoraModelOption } from "@/features/model-picker";
import { isDiffusionTask } from "@/features/model-picker/components/model-selector/model-capabilities";
import { isOtherCacheSnapshot } from "@/features/model-picker/inventory/local-cache-snapshot";

/** Same set as `PICKER_LOCAL_SOURCES`. Ollama ids are resolved to a `.gguf` link by /load. */
const CHAT_LOCAL_SOURCES: ReadonlySet<LocalModelInfo["source"]> = new Set([
  "lmstudio",
  "omlx",
  "models_dir",
  "ollama",
  "hermes",
  "custom",
]);

function baseModelLabel(source: LocalModelInfo["source"]): string {
  switch (source) {
    case "lmstudio":
      return "LM Studio";
    case "omlx":
      return "oMLX";
    case "ollama":
      return "Ollama";
    case "hermes":
      return "Hermes";
    case "custom":
    case "hf_cache":
      return "Custom Folders";
    default:
      return "Local models";
  }
}

/** One option per `id`: GGUF and safetensors in one dir would otherwise collide on React keys. */
export function chatLocalModelOptions(
  rows: readonly LocalModelInfo[],
): LoraModelOption[] {
  const options: LoraModelOption[] = [];
  const seen = new Set<string>();
  for (const model of rows) {
    const isCustomHfCache =
      model.source === "hf_cache" && isOtherCacheSnapshot(model);
    const loadId = model.load_id ?? model.id;
    const seenKey = normalizePathId(loadId);
    // Image and video checkpoints belong to Images / Video.
    if (
      model.partial ||
      model.companion_prefetch === true ||
      (!model.audio_type && model.capabilities?.can_chat === false) ||
      (!CHAT_LOCAL_SOURCES.has(model.source) && !isCustomHfCache) ||
      (isCustomHfCache && !model.audio_type && !isChatTask(model.task)) ||
      seen.has(seenKey) ||
      isDiffusionTask(model.task)
    ) {
      continue;
    }
    seen.add(seenKey);
    // An Ollama tag is one GGUF file unless it is in Ollama's MLX format.
    const isDirectGguf =
      (model.source === "ollama" && model.model_format !== "safetensors") ||
      model.path.toLowerCase().endsWith(".gguf");
    options.push({
      id: loadId,
      name: model.display_name,
      baseModel: baseModelLabel(model.source),
      updatedAt: model.updated_at ?? undefined,
      source: "local" as const,
      // A GGUF directory needs no `gguf` in its name: the scan's format says so.
      isGguf: isDirectGguf || model.model_format === "gguf" ? true : undefined,
      ...(model.is_strata_ple && { isStrataPle: true }),
      isDirectGguf: isDirectGguf ? true : undefined,
      // An oMLX folder can have a plain name; its source is what marks it MLX.
      localSource: model.source,
      modelId: model.model_id ?? undefined,
      modelFormat: model.model_format ?? undefined,
      formatVariant: model.format_variant ?? undefined,
      audioType: model.audio_type ?? undefined,
    });
  }
  return options;
}
