// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Pure helpers for model-row presentation: owner/name split, lora trigger label, format pills,
// param chip, tabular size. No React/DOM deps so they stay easy to test.

import {
  audioCppDisplayName,
  isAudioCppFolderId,
} from "../../../audio/audio-cpp-catalog.ts";
import type { LoraModelOption } from "./types";

export type FormatTone = "gguf" | "mlx" | "checkpoint" | "adapter" | "npu";

// Looked up by full token and by first word, so "Full finetune" resolves via "full".
export const FORMAT_TONE: Record<string, FormatTone> = {
  gguf: "gguf",
  mlx: "mlx",
  npu: "npu",
  local: "checkpoint",
  safetensors: "checkpoint",
  checkpoint: "checkpoint",
  lora: "adapter",
  merged: "adapter",
  adapter: "adapter",
  exported: "adapter",
  full: "adapter",
};

export function splitRepoLabel(label: string): {
  owner: string | null;
  name: string;
} {
  const slash = label.lastIndexOf("/");
  if (slash <= 0 || slash === label.length - 1) {
    return { owner: null, name: label };
  }
  return { owner: label.slice(0, slash), name: label.slice(slash + 1) };
}

export function isUnslothOwner(owner: string | null | undefined): boolean {
  const normalized = owner?.toLowerCase();
  return normalized === "unsloth" || normalized === "unslothai";
}

/** On Device label: an audio.cpp umbrella folder reads as its folder, any other id as itself. */
export function onDeviceRepoLabel(id: string): string {
  return isAudioCppFolderId(id) ? audioCppDisplayName(id) : id;
}

/** On Device rows grouped with Unsloth's: our Hub owners and the audio.cpp catalog folders. */
export function isFeaturedOnDeviceRepoId(id: string): boolean {
  return isUnslothOwner(splitRepoLabel(id).owner) || isAudioCppFolderId(id);
}

/** Selector trigger label. Training and exported runs are named "<run>/<model>", so the run is the
 *  label; local inventory rows keep theirs, since an Ollama repo name carries real slashes. */
export function loraOptionLabel(
  option: Pick<LoraModelOption, "name" | "source">,
): string {
  if (option.source === "local" || !option.name.includes("/")) {
    return option.name;
  }
  return option.name.split("/")[0].trim();
}

const RUN_SEPARATOR_RE = /^[-_.\s]+/;

/** Names each export of a run that has several, by id: its folder, minus the run name it repeats. */
export function exportVariantLabels(
  options: readonly Pick<LoraModelOption, "id" | "name" | "source">[],
): Map<string, string> {
  const byRun = new Map<string, { id: string; folder: string }[]>();
  for (const option of options) {
    const slash = option.name.indexOf("/");
    if (option.source !== "exported" || slash < 0) {
      continue;
    }
    const run = option.name.slice(0, slash).trim();
    const folder = option.name.slice(slash + 1).trim();
    const rest = folder.startsWith(run)
      ? folder.slice(run.length).replace(RUN_SEPARATOR_RE, "")
      : "";
    const exports = byRun.get(run) ?? [];
    exports.push({ id: option.id, folder: rest || folder });
    byRun.set(run, exports);
  }
  const labels = new Map<string, string>();
  for (const exports of byRun.values()) {
    if (exports.length > 1) {
      for (const { id, folder } of exports) {
        labels.set(id, folder);
      }
    }
  }
  return labels;
}

export type MetaToken =
  | { kind: "format"; label: string; tone: FormatTone }
  | { kind: "size"; label: string }
  | { kind: "param"; label: string }
  | { kind: "resident"; label: string }
  | { kind: "text"; label: string };

const META_SIZE_RE = /(?:KB|MB|GB|TB)\b/i;
const META_APPROX_RE = /^~/;
const META_RUN_RE = /\bto run$/i;
const META_PARAM_RE = /^\d+(?:\.\d+)?[MB]$/i;
const META_WHITESPACE_RE = /\s+/;

/** Classify a meta token: size (has KB/MB/GB/TB or leading "~"), param (bare "<n>B" or "<n>M";
 *  never "<n>K", which is a context length), format keyword, or plain text. */
export function classifyMetaToken(raw: string): MetaToken | null {
  const t = raw.trim();
  if (!t) return null;
  // Before the size test, which "12.2 GB to run" (an audio.cpp estimate) also matches.
  if (META_RUN_RE.test(t)) {
    return { kind: "resident", label: t.replace(META_RUN_RE, "").trim() };
  }
  if (META_SIZE_RE.test(t) || META_APPROX_RE.test(t)) {
    return { kind: "size", label: t };
  }
  if (META_PARAM_RE.test(t)) {
    return { kind: "param", label: t.toUpperCase() };
  }
  const lower = t.toLowerCase();
  const tone =
    FORMAT_TONE[lower] ?? FORMAT_TONE[lower.split(META_WHITESPACE_RE)[0]];
  if (tone) {
    return { kind: "format", label: t, tone };
  }
  return { kind: "text", label: t };
}

export function parseMetaTokens(meta?: string | null): {
  formats: { label: string; tone: FormatTone }[];
  param?: string;
  size?: string;
  resident?: string;
  texts: string[];
} {
  const formats: { label: string; tone: FormatTone }[] = [];
  const texts: string[] = [];
  let param: string | undefined;
  let size: string | undefined;
  let resident: string | undefined;
  if (!meta) return { formats, texts };
  for (const part of meta.split("·")) {
    const token = classifyMetaToken(part);
    if (!token) continue;
    if (token.kind === "format") {
      formats.push({ label: token.label, tone: token.tone });
    } else if (token.kind === "size") {
      size ??= token.label;
    } else if (token.kind === "param") {
      param ??= token.label;
    } else if (token.kind === "resident") {
      resident ??= token.label;
    } else {
      texts.push(token.label);
    }
  }
  return { formats, param, size, resident, texts };
}
