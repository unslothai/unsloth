// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** An engine id from GET /api/engines; the backend owns the set. */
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

/** vLLM / SGLang: the engines that take precision, parallelism, KV cache, seed and memory options. */
export function isStackEngine(value: unknown): boolean {
  return typeof value === "string" && STACK_ENGINES.includes(value);
}

type EngineNameRow = { engine: string; name?: string | null };
let knownEngines: readonly EngineNameRow[] = [];

/** Keeps the last /api/engines rows so callers without the list still get display names. */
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

/** Whether the engine's `formats` cover the model; a row without them is a safetensors engine. */
export function engineLoadsModel(
  row: { formats?: readonly string[] | null },
  model: { isGguf: boolean },
): boolean {
  const formats = row.formats?.length ? row.formats : ["safetensors"];
  return model.isGguf
    ? formats.includes("gguf")
    : formats.includes("safetensors") || formats.includes("exl3");
}

/** The engine a load sends: vLLM / SGLang never load GGUF, so a stale pick falls back to Default. */
export function engineForModel(
  engine: unknown,
  isGguf: boolean,
): InferenceEngineId {
  if (!isManagedEngineId(engine)) return "auto";
  return isGguf && isStackEngine(engine) ? "auto" : engine;
}

/** A GGUF model on an engine other than llama.cpp: the llama.cpp launch controls do not apply. */
export function ggufOnManagedEngine(isGguf: boolean, engine: unknown): boolean {
  return isGguf && engineForModel(engine, true) !== "auto";
}
