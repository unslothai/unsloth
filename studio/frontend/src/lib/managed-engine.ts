// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type ManagedEngineId = string;
export type InferenceEngineId = "auto" | ManagedEngineId;

const STACK_ENGINES: readonly string[] = ["vllm", "sglang"];
const FALLBACK_NAMES: Record<string, string> = {
  vllm: "vLLM",
  sglang: "SGLang",
};

export function isManagedEngineId(value: unknown): value is ManagedEngineId {
  return typeof value === "string" && value.trim() !== "" && value !== "auto";
}

export function isStackEngine(value: unknown): boolean {
  return typeof value === "string" && STACK_ENGINES.includes(value);
}

type EngineNameRow = { engine: string; name?: string | null };
let knownEngines: readonly EngineNameRow[] = [];

export function rememberEngineNames(engines: readonly EngineNameRow[]): void {
  knownEngines = engines;
}

export function engineDisplayName(
  id: ManagedEngineId,
  engines: readonly EngineNameRow[] = knownEngines,
): string {
  const name = engines.find((row) => row.engine === id)?.name?.trim();
  if (name) return name;
  return Object.hasOwn(FALLBACK_NAMES, id) ? FALLBACK_NAMES[id] : id;
}

// A `.basalt` pack, or a Hub repository of them named as Basalt names its own (`org/Model-Basalt`).
const BASALT_MODEL = /(?:\.basalt$|(?:^|[-_/.\\])basalt(?:[-_/.\\]|$))/i;

export function isBasaltModel(id: string | null | undefined): boolean {
  return typeof id === "string" && BASALT_MODEL.test(id.trim());
}

export function engineLoadsModel(
  row: { formats?: readonly string[] | null },
  model: { isGguf: boolean; isBasalt?: boolean },
): boolean {
  const formats = row.formats?.length ? row.formats : ["safetensors"];
  // Only Basalt reads its packs, and Basalt reads nothing else.
  if (model.isBasalt) return formats.includes("basalt");
  return model.isGguf
    ? formats.includes("gguf")
    : formats.includes("safetensors") || formats.includes("exl3");
}

/** vLLM / SGLang never load GGUF, so a stale pick falls back to Default. */
export function engineForModel(
  engine: unknown,
  isGguf: boolean,
): InferenceEngineId {
  if (!isManagedEngineId(engine)) return "auto";
  return isGguf && isStackEngine(engine) ? "auto" : engine;
}

export function ggufOnManagedEngine(isGguf: boolean, engine: unknown): boolean {
  return isGguf && engineForModel(engine, true) !== "auto";
}

export function templateOverrideForEngine(
  engine: unknown,
  override: string | null,
): string | null {
  return isManagedEngineId(engine) ? null : override;
}
