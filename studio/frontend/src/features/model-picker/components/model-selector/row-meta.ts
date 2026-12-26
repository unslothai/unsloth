// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  audioCppDisplayName,
  isAudioCppFolderId,
} from "../../../audio/audio-cpp-catalog.ts";
import type { LoraModelOption } from "./types";

export type FormatTone = "gguf" | "mlx" | "checkpoint" | "adapter" | "npu";

// Matched by full token or first word: "Full finetune" uses "full".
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

export function onDeviceRepoLabel(id: string): string {
  return isAudioCppFolderId(id) ? audioCppDisplayName(id) : id;
}

export function isFeaturedOnDeviceRepoId(id: string): boolean {
  return isUnslothOwner(splitRepoLabel(id).owner) || isAudioCppFolderId(id);
}

/** Local names stay whole: Ollama repo names contain slashes. */
export function loraOptionLabel(
  option: Pick<LoraModelOption, "name" | "source">,
): string {
  if (option.source === "local" || !option.name.includes("/")) {
    return option.name;
  }
  return option.name.split("/")[0].trim();
}

const RUN_SEPARATOR_RE = /^[-_.\s]+/;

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

/** "<n>K" is a context length, not a param count. */
export function classifyMetaToken(raw: string): MetaToken | null {
  const t = raw.trim();
  if (!t) return null;
  // Test before size, which "12.2 GB to run" also matches.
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
