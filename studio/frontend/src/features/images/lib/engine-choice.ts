// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { PrecisionOptions } from "../../../lib/precision-denials.ts";

export type UnusedSettings = Record<string, PrecisionOptions> | null;

export type EngineChoice = "auto" | "diffusers" | "sd_cpp";
export type PickedEngine = Exclude<EngineChoice, "auto">;

export const ENGINE_OPTIONS: Array<[EngineChoice, string]> = [
  ["auto", "Auto"],
  ["diffusers", "Diffusers"],
  ["sd_cpp", "Native (sd.cpp)"],
];

export const ENGINE_HINT =
  "Which engine runs this GGUF. Auto keeps the host's choice: diffusers on a GPU, native sd.cpp on CPU and for models too large for diffusers on a Mac or on a Radeon that shares the RAM. Native usually needs less VRAM, but has no torch.compile or quantised fast paths and is often slower on CUDA. Applies on the next load (Reapply).";

export const ENGINE_HINT_CPU_ONLY =
  "Which engine runs this GGUF. This device has no GPU PyTorch can use, so GGUF image models run on the native sd.cpp engine only. Applies on the next load (Reapply).";

export const ENGINE_HINT_NO_PYTORCH =
  "Which engine runs this GGUF. This install has no PyTorch, so image models run on the native sd.cpp engine. The full install adds Diffusers. Applies on the next load (Reapply).";

const KEY = "unsloth:images:engine-by-model";

export function engineModelKey(repoId: string | null | undefined, filename: string | null | undefined): string {
  return repoId && filename ? `${repoId}|${filename}` : "";
}

function isPick(value: unknown): value is PickedEngine {
  return value === "diffusers" || value === "sd_cpp";
}

export function readEngineChoices(): Record<string, PickedEngine> {
  try {
    const value = JSON.parse(localStorage.getItem(KEY) ?? "{}");
    if (!value || typeof value !== "object" || Array.isArray(value)) return {};
    const out: Record<string, PickedEngine> = {};
    for (const [k, v] of Object.entries(value)) if (isPick(v)) out[k] = v;
    return out;
  } catch {
    return {};
  }
}

export function pickedEngine(repoId: string, filename: string | null | undefined): PickedEngine | undefined {
  return readEngineChoices()[engineModelKey(repoId, filename)];
}

export function withEngineChoice(
  choices: Record<string, PickedEngine>,
  modelKey: string,
  choice: EngineChoice,
): Record<string, PickedEngine> {
  if (!modelKey) return choices;
  const next = { ...choices };
  if (isPick(choice)) next[modelKey] = choice;
  else delete next[modelKey];
  try {
    localStorage.setItem(KEY, JSON.stringify(next));
  } catch {
    // storage may be blocked
  }
  return next;
}

export function sendsEngine(kind: string | null | undefined, filename: string | null | undefined): boolean {
  if (kind) return kind === "gguf";
  return (filename ?? "").toLowerCase().endsWith(".gguf");
}

export function engineRequestField(choice: EngineChoice | undefined): PickedEngine | undefined {
  return isPick(choice) ? choice : undefined;
}

const OTHER_ENGINE = { diffusers: "sd_cpp", sd_cpp: "diffusers" } as const;
const OTHER_ENGINE_WAIT_MS = 5_000;

/** The same file planned for the other engine; null where that engine cannot run it. */
export async function otherEnginePlan<
  T extends { plan: { engine?: string | null; plan_failed?: boolean; incompatible_reason?: string | null } },
>(
  planned: string | null | undefined,
  ask: (engine: PickedEngine) => Promise<T>,
  waitMs = OTHER_ENGINE_WAIT_MS,
): Promise<T | null> {
  if (!isPick(planned)) return null;
  const engine = OTHER_ENGINE[planned];
  let timer: ReturnType<typeof setTimeout> | undefined;
  const late = new Promise<null>((resolve) => {
    timer = setTimeout(() => resolve(null), waitMs);
  });
  const found = await Promise.race([ask(engine).catch(() => null), late]);
  clearTimeout(timer);
  // A server that pins the engine answers with its own.
  if (!found || found.plan.engine !== engine) return null;
  return found.plan.plan_failed || found.plan.incompatible_reason ? null : found;
}

interface SizedPlan {
  engine?: string | null;
  plan_failed?: boolean;
  incompatible_reason?: string | null;
  required_bytes?: number;
}

/** Files this much larger need that much more RAM, which outweighs 70 s against 84 s a picture. */
const MUCH_LARGER = 1.5;

export function nativeLeads(diffusers: SizedPlan | null | undefined, native: SizedPlan | null | undefined): boolean {
  if (diffusers?.engine !== "diffusers" || native?.engine !== "sd_cpp") return false;
  const [larger, smaller] = [diffusers.required_bytes ?? 0, native.required_bytes ?? 0];
  return smaller > 0 && larger >= MUCH_LARGER * smaller;
}

export async function leadingEnginePlan<T extends { plan: SizedPlan }>(
  auto: T,
  ask: (engine: PickedEngine) => Promise<T>,
): Promise<T> {
  const native = auto.plan.engine === "diffusers" ? await otherEnginePlan(auto.plan.engine, ask, 60_000) : null;
  return native && nativeLeads(auto.plan, native.plan) ? native : auto;
}

interface EngineStatus {
  loaded: boolean;
  engine?: string | null;
  engine_forced?: string | null;
  native_engine_eligible?: boolean;
  /** False on CPU-only torch: GGUF runs on sd.cpp only. */
  gguf_diffusers_allowed?: boolean;
  lora_via_native?: boolean;
  supports_lora?: boolean;
  lora_unavailable_reason?: string | null;
  resolved?: Record<string, { source: string; requested?: string | boolean | null }> | null;
}

/** The values that the next load would not use: null when it may run on PyTorch. */
export function unusedOnNativeEngine(
  status: (EngineStatus & { native_unused_settings?: UnusedSettings }) | null | undefined,
  choice: EngineChoice | undefined,
  { withoutPyTorch = false, otherModel = false } = {},
): UnusedSettings {
  const unused = status?.native_unused_settings ?? null;
  // With nothing loaded the server sends the list only on an install without PyTorch.
  if (!status || !unused || withoutPyTorch || !status.loaded) return unused;
  // Another model waits for its load, and its engine is not known yet.
  if (otherModel) return null;
  if (status.engine_forced) return status.engine === "sd_cpp" ? unused : null;
  const next = hostEngineChoice(choice, status) ?? "auto";
  if (next !== "auto") return next === "sd_cpp" ? unused : null;
  // Back to Auto after a pick: the host chooses again, and only a host without a GPU is certain to choose native.
  const staysNative = status.engine === "sd_cpp" && loadedEngineChoice(status) === "auto";
  return staysNative || !diffusersEngineOffered(status) ? unused : null;
}

/** Older backends omitting the flag keep Diffusers. */
export function diffusersEngineOffered(status: EngineStatus | null | undefined): boolean {
  return status?.gguf_diffusers_allowed !== false;
}

export function engineOptionsFor(status: EngineStatus | null | undefined): Array<[EngineChoice, string]> {
  return diffusersEngineOffered(status) ? ENGINE_OPTIONS : ENGINE_OPTIONS.filter(([value]) => value !== "diffusers");
}

export function hostEngineChoice(choice: EngineChoice | undefined, status: EngineStatus | null | undefined): EngineChoice | undefined {
  return choice === "diffusers" && !diffusersEngineOffered(status) ? "auto" : choice;
}

export function engineSelectVisible(status: EngineStatus | null | undefined): boolean {
  return Boolean(status?.loaded && status.native_engine_eligible);
}

export function loadedEngineChoice(status: EngineStatus | null | undefined): EngineChoice {
  const record = status?.loaded ? status.resolved?.engine : undefined;
  if (record?.source === "explicit" && isPick(record.requested)) return record.requested;
  return "auto";
}

export function offersNativeLoraReload(status: EngineStatus | null | undefined): boolean {
  return Boolean(
    status?.loaded && status.lora_via_native && !status.supports_lora && !status.engine_forced,
  );
}

export function nativeReloadWorkflows(
  status: (EngineStatus & { workflows_via_native?: readonly string[] | null }) | null | undefined,
): readonly string[] | null {
  if (!status?.loaded || status.engine_forced || !status.workflows_via_native?.length) return null;
  return status.workflows_via_native;
}

export function loraUnavailableNote(status: EngineStatus | null | undefined): string | null {
  if (!status?.loaded || status.supports_lora) return null;
  if (offersNativeLoraReload(status)) return null;
  return status.lora_unavailable_reason || "LoRAs cannot be applied to this model on its current engine.";
}

interface ReloadStatus {
  loaded: boolean;
  repo_id?: string | null;
  model_kind?: string | null;
  gguf_filename?: string | null;
  display_repo_id?: string | null;
  base_repo?: string | null;
}

function baseRepoOf(status: ReloadStatus): { baseRepo?: string } {
  return status.base_repo ? { baseRepo: status.base_repo } : {};
}

function withResidentBase<T extends { kind?: string | null }>(last: T, status: ReloadStatus): T {
  if (last.kind !== "gguf" || (last as { baseRepo?: string }).baseRepo || !status.base_repo) return last;
  return { ...last, ...baseRepoOf(status) };
}

export function nativeReloadTarget<T extends { repoId: string; kind?: string | null; filename?: string | null }>(
  last: T | null | undefined,
  status: ReloadStatus | null | undefined,
): T | { repoId: string; kind: "gguf"; filename: string; displayRepoId?: string; baseRepo?: string } | null {
  if (!status?.loaded || status.model_kind !== "gguf" || !status.repo_id || !status.gguf_filename) return null;
  if (last && last.repoId === status.repo_id && last.kind === "gguf" && last.filename === status.gguf_filename) {
    return withResidentBase(last, status);
  }
  return {
    repoId: status.repo_id,
    kind: "gguf",
    filename: status.gguf_filename,
    displayRepoId: status.display_repo_id ?? undefined,
    ...baseRepoOf(status),
  };
}

interface EngineAdvanced {
  transformer_quant?: string;
  text_encoder_quant?: string;
  text_encoder_file?: string | string[];
  vae_file?: string;
}

/** An sd.cpp pick drops refused precision and TE/VAE files; server pins ignore it, so keep them. */
export function nativeLoadAdvanced<T extends EngineAdvanced>(
  advanced: T,
  engine: EngineChoice | undefined,
  forced?: string | null,
  gguf = true,
): T {
  if (!gguf || forced || engine !== "sd_cpp") return advanced;
  return { ...advanced, transformer_quant: undefined, text_encoder_quant: undefined, text_encoder_file: undefined, vae_file: undefined };
}

interface LoadedEngineStatus extends EngineStatus {
  model_kind?: string | null;
  repo_id?: string | null;
  gguf_filename?: string | null;
}

/** Any accepted status counts: off-page loads are never polled to ready. */
export function rememberLoadedEngine(
  choices: Record<string, PickedEngine>,
  status: LoadedEngineStatus | null | undefined,
): Record<string, PickedEngine> {
  if (!status?.loaded || status.model_kind !== "gguf") return choices;
  const key = engineModelKey(status.repo_id, status.gguf_filename);
  const choice = loadedEngineChoice(status);
  if (!key || (isPick(choice) ? choices[key] === choice : !(key in choices))) return choices;
  return withEngineChoice(choices, key, choice);
}

interface ResidentStatus extends ReloadStatus {
  component_files?: Record<string, string> | null;
}

/** None for GGUF with component files: reload would drop them. */
export function residentReloadTarget(
  status: ResidentStatus | null | undefined,
):
  | { repoId: string; kind: "pipeline"; filename?: undefined; displayRepoId?: string; baseRepo?: undefined }
  | { repoId: string; kind: "gguf"; filename: string; displayRepoId?: string; baseRepo?: string }
  | null {
  if (!status?.loaded || !status.repo_id) return null;
  const displayRepoId = status.display_repo_id ?? undefined;
  if (status.model_kind === "pipeline") return { repoId: status.repo_id, kind: "pipeline", displayRepoId };
  if (
    status.model_kind === "gguf" &&
    status.gguf_filename &&
    Object.keys(status.component_files ?? {}).length === 0
  ) {
    return { repoId: status.repo_id, kind: "gguf", filename: status.gguf_filename, displayRepoId, ...baseRepoOf(status) };
  }
  return null;
}

export function reapplyTarget<T extends { repoId: string; kind?: string | null; filename?: string | null }>(
  last: T | null | undefined,
  status: ResidentStatus | null | undefined,
): T | ReturnType<typeof residentReloadTarget> {
  if (!status?.loaded) return last ?? null;
  if (
    last &&
    last.repoId === status.repo_id &&
    last.kind === status.model_kind &&
    (last.kind === "pipeline" || last.filename === status.gguf_filename)
  ) {
    return withResidentBase(last, status);
  }
  return residentReloadTarget(status);
}

/** Engines read different companion files: switching needs the download plan. */
export function reapplyChangesEngine(choice: EngineChoice, status: EngineStatus & { model_kind?: string | null } | null | undefined): boolean {
  if (!status?.loaded || status.model_kind !== "gguf" || status.engine_forced) return false;
  return choice !== loadedEngineChoice(status);
}

export function reloadSource(repoId: string): "hub" | "local" {
  return /^(\/|~|[A-Za-z]:[\\/]|\\\\)/.test(repoId) ? "local" : "hub";
}
