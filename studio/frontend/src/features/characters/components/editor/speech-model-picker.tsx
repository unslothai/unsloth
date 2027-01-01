// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { usePlatformStore } from "@/config/env";
import { catalogModelOption, catalogMoreRows } from "@/features/audio/audio-catalog-rows";
import { audioModelsForTask } from "@/features/audio/catalog";
import { useAudioCatalog } from "@/features/audio/hooks/use-audio-catalog";
import { type PageModelPrefs, type PageModelRow, pageModels, rowOnPage } from "@/features/audio/page-models";
import { ModelSelector } from "@/features/model-picker/components/model-selector";
import type { ModelSelectorChangeMeta } from "@/features/model-picker/components/model-selector/types";
import { AUDIO_CATALOG } from "@/features/model-picker/components/model-selector/model-catalog";
import { useCallback, useMemo } from "react";

const SPEAK_MODELS = audioModelsForTask("tts");

type SpeechModelPickerProps = {
  value: string | undefined;
  residentId: string | undefined;
  placeholder: string;
  onPick: (modelPath: string, variant: string | undefined) => void;
};

/** The Audio page's speech model picker; a pick is only remembered, never loaded or downloaded here. */
export function SpeechModelPicker({ value, residentId, placeholder, onPick }: SpeechModelPickerProps) {
  const isMac = usePlatformStore((s) => s.deviceType) === "mac";
  const catalog = useAudioCatalog(true);
  const prefs = useMemo<PageModelPrefs>(() => ({ isMac, catalog: catalog.byId }), [isMac, catalog.byId]);
  const more = useMemo(
    () => ({
      label: "More models",
      models: pageModels("speak", catalogMoreRows(catalog.rows, catalog.runtimeSpecs).map(catalogModelOption), prefs),
    }),
    [catalog.rows, catalog.runtimeSpecs, prefs],
  );
  const rowFilter = useCallback((row: PageModelRow) => rowOnPage("speak", row, prefs), [prefs]);
  const pick = (id: string, meta: ModelSelectorChangeMeta) => onPick(meta.loadId || id, meta.ggufFilename ?? meta.ggufVariant);

  return (
    <ModelSelector
      models={pageModels("speak", SPEAK_MODELS, prefs)}
      moreModels={more}
      rowFilter={rowFilter}
      value={value ?? ""}
      loadedModelIdOverride={residentId ?? ""}
      loaded={Boolean(value && residentId?.toLowerCase() === value.toLowerCase())}
      onValueChange={pick}
      variant="muted"
      className="h-9 max-w-72 rounded-full"
      audioTool="speak"
      task={["text-to-speech", "text-to-audio"]}
      catalog={AUDIO_CATALOG}
      communityModelPolicy="search-only"
      hubCapability="audio"
      placeholder={placeholder}
    />
  );
}
