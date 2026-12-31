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

/** Same set as PICKER_LOCAL_SOURCES. */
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

export function chatLocalModelOptions(
  rows: readonly LocalModelInfo[],
): LoraModelOption[] {
  const options: LoraModelOption[] = [];
  const seen = new Set<string>();
  const isCacheSnapshot = (model: LocalModelInfo) =>
    model.source === "hf_cache" && isOtherCacheSnapshot(model);
  // Directory loads pick GGUF before Transformers, so a mixed snapshot is GGUF only.
  const ggufSnapshots = new Set(
    rows
      .filter(
        (model) =>
          isCacheSnapshot(model) &&
          model.model_format === "gguf" &&
          !model.partial,
      )
      .map((model) => normalizePathId(model.load_id ?? model.id)),
  );
  const offersSnapshot = (model: LocalModelInfo, key: string) =>
    isCacheSnapshot(model) &&
    (model.model_format === "gguf" || !ggufSnapshots.has(key)) &&
    (Boolean(model.audio_type) ||
      (model.capabilities?.can_chat !== false && isChatTask(model.task)));
  for (const model of rows) {
    const loadId = model.load_id ?? model.id;
    const seenKey = normalizePathId(loadId);
    if (
      model.partial ||
      !(
        CHAT_LOCAL_SOURCES.has(model.source) || offersSnapshot(model, seenKey)
      ) ||
      seen.has(seenKey) ||
      isDiffusionTask(model.task)
    ) {
      continue;
    }
    seen.add(seenKey);
    // An Ollama tag is one GGUF file unless MLX format.
    const isDirectGguf =
      (model.source === "ollama" && model.model_format !== "safetensors") ||
      model.path.toLowerCase().endsWith(".gguf");
    options.push({
      id: loadId,
      name: model.display_name,
      baseModel: baseModelLabel(model.source),
      updatedAt: model.updated_at ?? undefined,
      source: "local" as const,
      isGguf: isDirectGguf || model.model_format === "gguf" ? true : undefined,
      ...(model.is_strata_ple && { isStrataPle: true }),
      isDirectGguf: isDirectGguf ? true : undefined,
      localSource: model.source,
      snapshotPath: isCacheSnapshot(model) ? model.path : undefined,
      modelId: model.model_id ?? undefined,
      modelFormat: model.model_format ?? undefined,
      formatVariant: model.format_variant ?? undefined,
      ...(model.capabilities?.requires_variant === true && {
        requiresVariant: true,
      }),
      audioType: model.audio_type ?? undefined,
    });
  }
  return options;
}
