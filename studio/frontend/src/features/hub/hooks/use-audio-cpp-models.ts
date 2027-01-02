// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useMemo } from "react";
import {
  searchAudioAgain,
  useAudioCatalog,
  useAudioSearch,
} from "../../audio/hooks/use-audio-catalog";
import type { AudioTool } from "../../audio/model-tools";
import { type AudioCppCatalog, audioCppResults } from "../lib/audio-cpp-models";
import type { HfModelResult } from "./use-hub-model-search";

const NONE: HfModelResult[] = [];

export function useAudioCppModels({
  active,
  audioFilter,
  query,
  tool,
}: {
  active: boolean;
  audioFilter: boolean;
  query: string;
  tool: AudioTool | null;
}): {
  results: HfModelResult[];
  searching: boolean;
  error: string | null;
  retry: () => void;
  catalog: AudioCppCatalog;
} {
  const catalog = useAudioCatalog(true);
  const text = query.trim();
  const asks = active && audioFilter;
  const search = useAudioSearch(asks ? text : null);
  const results = useMemo(
    () =>
      active && (audioFilter || text)
        ? audioCppResults(catalog.rows, audioFilter ? search.settledRows : [], { query: text, tool })
        : NONE,
    [active, audioFilter, text, tool, catalog.rows, search.settledRows],
  );
  const retry = useCallback(() => {
    if (asks) searchAudioAgain(text);
  }, [asks, text]);
  return {
    results,
    searching: asks && search.searching,
    error: asks ? search.error : null,
    retry,
    catalog: catalog.byId,
  };
}
