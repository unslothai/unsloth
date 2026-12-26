// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type ManagedEngineId = string;
export type InferenceEngineId = "auto" | ManagedEngineId;

const STACK_ENGINES: readonly string[] = ["vllm", "sglang"];
const FALLBACK_NAMES: Record<string, string> = {
  vllm: "vLLM",
  sglang: "SGLang",
};

const ENGINE_STAGES: Record<string, "alpha" | "beta"> = {
  strata: "alpha",
  tabbyapi: "alpha",
  vllm: "beta",
  sglang: "beta",
};

export function engineStage(id: ManagedEngineId): "alpha" | "beta" | undefined {
  return Object.hasOwn(ENGINE_STAGES, id) ? ENGINE_STAGES[id] : undefined;
}

export function isManagedEngineId(value: unknown): value is ManagedEngineId {
  return typeof value === "string" && value.trim() !== "" && value !== "auto";
}

export function isStackEngine(value: unknown): boolean {
  return typeof value === "string" && STACK_ENGINES.includes(value);
}

/** Strata loads GGUF files in its own server, so the backend reports `is_gguf: false` for them. */
export function isGgufEngine(value: unknown): boolean {
  return value === "strata";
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

export function engineLoadsModel(
  row: { formats?: readonly string[] | null },
  model: { isGguf: boolean },
): boolean {
  const formats = row.formats?.length ? row.formats : ["safetensors"];
  return model.isGguf
    ? formats.includes("gguf")
    : formats.includes("safetensors") || formats.includes("exl3");
}

const STRATA_CATALOG_REPO = "unsloth/qwen4-35b-a3b-gguf";

/** Strata refuses local copies of its Qwen4 catalog builds, so their cached rows load by repo id. */
export function loadPathForEngine(
  engine: unknown,
  modelId: string,
  loadPath: string,
): string {
  return engine === "strata" && modelId.toLowerCase() === STRATA_CATALOG_REPO
    ? modelId
    : loadPath;
}

/** Longest context for a model Strata extends past its trained 256K. It adds YaRN there by itself, for Flash-Next only. */
export function strataExtendedContext(
  engine: unknown,
  modelId: string,
  nativeContext: number | null,
): number | null {
  return engine === "strata" &&
    nativeContext === 262144 &&
    /qwen3\.8-flash-next/i.test(modelId)
    ? 524288
    : null;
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

/** A GGUF pick is checked against llama.cpp's cards: a Vulkan build numbers them differently, and a CPU-only build pins none. */
export function engineGpusPickable(
  isGguf: boolean,
  system: {
    gpu?: { gguf_gpu_ids_supported?: boolean } | null;
    inference_gpu?: { backend?: string | null } | null;
  },
): boolean {
  return (
    !isGguf ||
    (system.inference_gpu?.backend !== "vulkan" &&
      system.gpu?.gguf_gpu_ids_supported !== false)
  );
}

export function templateOverrideForEngine(
  engine: unknown,
  override: string | null,
): string | null {
  return isManagedEngineId(engine) ? null : override;
}
