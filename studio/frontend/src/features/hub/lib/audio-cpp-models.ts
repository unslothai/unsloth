// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isAudioCppFolderId } from "../../audio/audio-cpp-catalog";
import type { AudioCatalogEntry, AudioCatalogRow } from "../../audio/audio-catalog-rows";
import { type AudioTool, catalogKey, servesTool, toolsOf } from "../../audio/model-tools";
import { compactHaystackHasTerms, compactSearchHaystack } from "../../../lib/search-match";
import type { HfModelResult } from "../hooks/use-hub-model-search";
import type { SelectedModelView } from "../types";
import { modelSearchTermsFor } from "./search-text";

export type AudioCppCatalog = ReadonlyMap<string, AudioCatalogEntry>;

const HUB_TASK: Readonly<Record<string, string>> = {
  tts: "text-to-speech",
  music: "text-to-audio",
  asr: "automatic-speech-recognition",
  sep: "audio-to-audio",
};

const haystack = (row: AudioCatalogRow) =>
  compactSearchHaystack(row.id, row.display_name, row.family ?? "");

export function audioCppResult(row: AudioCatalogRow): HfModelResult {
  return {
    id: row.id,
    downloads: row.downloads ?? 0,
    likes: row.likes ?? 0,
    statsUnknown: row.downloads == null,
    gated: row.gated ? "manual" : false,
    isGguf: true,
    pipelineTag: HUB_TASK[row.task],
    tags: ["gguf", "audio.cpp"],
    updatedAt: row.last_modified ?? undefined,
    estimatedSizeBytes: row.size_bytes ?? undefined,
    estimatedResidentGb: row.estimated_resident_gb ?? undefined,
    smallestResidentGb: row.smallest_estimated_resident_gb ?? undefined,
  };
}

export function audioCppResults(
  listed: readonly AudioCatalogRow[],
  found: readonly AudioCatalogRow[],
  { query, tool }: { query: string; tool: AudioTool | null },
): HfModelResult[] {
  const offered = (row: AudioCatalogRow) =>
    row.unsupported_reason == null &&
    (tool === null ? Object.keys(row.tools).length > 0 : tool in row.tools);
  const terms = modelSearchTermsFor(query, listed, haystack);
  const rows = [
    ...listed.filter((row) => !terms.length || compactHaystackHasTerms(haystack(row), terms)),
    ...found,
  ].filter(offered);
  return [...new Map(rows.map((row) => [catalogKey(row.id), audioCppResult(row)])).values()];
}

export function withAudioCppResults(
  results: HfModelResult[],
  audio: readonly HfModelResult[],
): HfModelResult[] {
  const ids = new Set(results.map(({ id }) => catalogKey(id)));
  const extra = audio.filter(({ id }) => !ids.has(catalogKey(id)));
  if (extra.length === 0) return results;
  const other = results.findIndex(({ id }) => !/^unsloth(ai)?\//i.test(id));
  const at = other < 0 ? results.length : other;
  return [...results.slice(0, at), ...extra, ...results.slice(at)];
}

export function resultServesTool(
  { id, pipelineTag, tags }: Pick<HfModelResult, "id" | "pipelineTag" | "tags">,
  tool: AudioTool,
  catalog: AudioCppCatalog,
): boolean {
  return servesTool({ id, task: pipelineTag, tags }, tool, catalog);
}

export function audioCppUnknown(
  view: Pick<SelectedModelView, "hubRepoId" | "isGguf" | "tags">,
  catalog: AudioCppCatalog,
): string | null {
  const id = view.hubRepoId;
  if (!id || !view.isGguf || isAudioCppFolderId(id) || catalog.has(catalogKey(id))) return null;
  return toolsOf({ id, tags: view.tags }, catalog) === null &&
    [id, ...(view.tags ?? [])].some((name) => /audio[-_.]?cpp/i.test(name))
    ? id
    : null;
}

export function withAudioFacts(
  view: SelectedModelView,
  onDevice: readonly string[] | null | undefined,
  catalog: AudioCppCatalog,
  tool: AudioTool | null = null,
): SelectedModelView {
  const entry = view.hubRepoId ? catalog.get(catalogKey(view.hubRepoId)) : undefined;
  const tools = onDevice?.length ? onDevice : entry?.supported ? Object.keys(entry.tools) : null;
  if (!entry && !tools) return view;
  return {
    ...view,
    pipelineTag:
      entry && isAudioCppFolderId(entry.id) ? HUB_TASK[entry.task] : view.pipelineTag,
    audioTools: tools,
    audioUnsupported:
      tools || (view.isDownloaded && view.runtimeCanChat)
        ? null
        : (entry?.unsupported_reason ?? null),
    audioAbout: entry?.description ?? null,
    audioStartQuant: (tool && entry?.tools[tool]) ?? null,
    audioStartTool: tool,
  };
}
