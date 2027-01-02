// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Runs a sweep against this backend: per variant, reload the loaded GGUF with the
// variant's overrides, then stream timed completions and keep llama-server's own
// timings. Everything goes through the public load / status / chat routes.

import type { ThreadMessage } from "@assistant-ui/react";
import { benchmarkAccountActive, benchmarkFetch, requireBenchmarkAccount } from "../lib/benchmark-account";
import {
  type InferenceStatusResponse,
  deleteChatThreads,
  getInferenceStatus,
  loadModel,
  unloadModel,
  useChatRuntimeStore,
} from "@/features/chat";
import { pinnedCheckpoint } from "@/features/hub";
import { isUnderKeepaliveBudget } from "@/lib/keepalive-budget";
import { ggufOnManagedEngine } from "@/lib/managed-engine";
import type { SystemInfoResponse } from "@/hooks/use-system";
import {
  assistantMessage,
  createReplyRecorder,
  type ReplyRecorder,
  sessionTurnFields,
  snapshotChatTurn,
  userMessage,
} from "./chat-session";
import { holdChatSettings } from "../lib/chat-hold";
import { machineGpus } from "../lib/machine-gpus";
import {
  type ChatSampling,
  adoptLoadedModel,
  chatBaseLoad,
  chatSampling,
  chatSettings,
  getChatModelStatus,
  loadedModelKey,
} from "./chat-base";
import {
  type BenchConfig,
  type BenchRun,
  type RunMeta,
  type RunResult,
  type VariantLoad,
  type VariantOutcome,
  generationStop,
  lanePromptIndex,
  looksOutOfMemory,
  looksOutOfVram,
  offloadDemand,
  canonicalSpec,
  completionTokens,
  repRate,
  spilled,
  tooSlowReason,
  heldFromChat,
  heldMismatch,
  pinFromServed,
  promptsFor,
  SESSION_PROMPT_ID,
  SESSION_THREADS,
  SESSION_TURNS,
  servedMismatch,
  switchVariant,
  variantLoad,
  withPin,
  withSessionPermissions,
} from "../lib/bench-math";

export interface RunnerEvents {
  /** The store's later pagehide listener checks whether the restore owns the release. */
  onCloseHandled?: (restoring: () => boolean) => void;
  onStart: (run: BenchRun) => void;
  onOutcome: (outcome: VariantOutcome) => void;
  onResult: (result: RunResult) => void;
  onProgress: (text: string) => void;
  /** Chat's model could not be put back after the sweep; the finished run is still kept. */
  onRestoreError?: (message: string) => void;
  /** False once another runner holds the lease: its loads own the server, so skip the restore. */
  ownsServer?: () => boolean;
  leaseHolder?: string;
}

export class BenchSetupError extends Error {}

function drafterKind(spec: string | null | undefined): "dspark" | "dflash" | null {
  const mode = canonicalSpec(spec ?? null);
  return mode === "dspark" || mode === "dflash" ? mode : null;
}

function drafterSkipReason(kind: string, reason: string | null): string {
  const name = kind === "dspark" ? "DSpark" : "DFlash";
  return reason === "binary"
    ? `this llama.cpp build has no ${name} support`
    : `this model ships no ${name} drafter`;
}

/** While a sweep holds the server, the backend only takes loads that carry its lease. */
function leaseHeaders(holder?: string): Record<string, string> {
  return holder ? { "X-Unsloth-Bench-Lease": holder } : {};
}

type LoadPayload = Parameters<typeof loadModel>[0];

/** A load that also stops on the server when aborted: dropping the request leaves it running. */
async function benchLoad(
  payload: LoadPayload,
  signal: AbortSignal,
  holder?: string,
): ReturnType<typeof loadModel> {
  const requestId = `bench-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
  const headers = leaseHeaders(holder);
  try {
    return await loadModel(
      { ...payload, load_request_id: requestId },
      { signal, runtime: "chat", headers, request: benchmarkFetch },
    );
  } catch (err) {
    if (signal.aborted && benchmarkAccountActive())
      await unloadModel(
        { model_path: payload.model_path, cancel_load_request_id: requestId },
        headers,
        benchmarkFetch,
      ).catch(() => undefined);
    throw err;
  }
}

function servedSubset(st: InferenceStatusResponse): Record<string, unknown> {
  const keys = [
    "speculative_type",
    "spec_draft_n_max",
    "speculative_type_served",
    "spec_draft_n_max_served",
    "spec_drafter_kind",
    "spec_fallback_reason",
    "cache_type_kv",
    "cache_type_kv_served",
    "spec_draft_cache_type_served",
    "context_length",
    "parallel_slots",
    "gguf_variant",
    "n_cpu_moe",
    "offloaded_layers",
  ] as const;
  const out: Record<string, unknown> = {};
  for (const k of keys) {
    const v = (st as unknown as Record<string, unknown>)[k];
    if (v !== null && v !== undefined) out[k] = v;
  }
  return out;
}

async function getJson(
  path: string,
  signal: AbortSignal,
): Promise<Record<string, unknown> | null> {
  try {
    const res = await benchmarkFetch(path, { signal });
    return res.ok ? ((await res.json()) as Record<string, unknown>) : null;
  } catch {
    return null;
  }
}

/** On Vulkan the cards holding the model, which need not be the one torch lists first. */
function vulkanCards(
  sys: Record<string, unknown> | null,
  held: InferenceStatusResponse["resident_vulkan_mib"],
): { name: string; gb: number } | null {
  const inventory = sys?.inference_gpu as SystemInfoResponse["inference_gpu"];
  const cards = (inventory?.devices ?? []).filter(
    (d) => (held?.[String(d.index)] ?? 0) > 0,
  );
  const names = cards.map((d) => d.name ?? "GPU");
  if (!names.length) return null;
  const same = names.every((n) => n === names[0]);
  return {
    name: same && names.length > 1 ? `${names.length}× ${names[0]}` : names.join(" + "),
    gb: cards.reduce((sum, d) => sum + (d.memory_total_gb ?? 0), 0),
  };
}

async function readMeta(
  status: InferenceStatusResponse,
  signal: AbortSignal,
): Promise<RunMeta> {
  const [llama, hw, health, sys] = await Promise.all([
    getJson("/api/llama/backend", signal),
    getJson("/api/system/hardware", signal),
    getJson("/api/health", signal),
    getJson("/api/system", signal),
  ]);
  const gpu = (hw?.gpu ?? null) as Record<string, unknown> | null;
  const held = status.resident_vulkan_mib;
  const cards = vulkanCards(sys, held);
  // Held on Vulkan by a card it couldn't look up: torch's name may be another card's.
  const unnamed = !cards && Object.values(held ?? {}).some((mib) => mib > 0);
  const versions = (hw?.versions ?? null) as Record<string, unknown> | null;
  const cpu = (sys?.cpu ?? null) as Record<string, unknown> | null;
  const memory = (sys?.memory ?? null) as Record<string, unknown> | null;
  const str = (v: unknown) => (typeof v === "string" && v ? v : null);
  const num = (v: unknown) =>
    typeof v === "number" && Number.isFinite(v) ? v : null;
  const runtime = str(versions?.rocm)
    ? `ROCm ${str(versions?.rocm)}`
    : str(versions?.cuda)
      ? `CUDA ${str(versions?.cuda)}`
      : null;
  return {
    gpu: cards?.name ?? (unnamed ? null : str(gpu?.gpu_name)),
    vramGb: cards ? cards.gb || null : unnamed ? null : num(gpu?.vram_total_gb),
    backend: str(llama?.backend),
    runtime,
    llamaTag: str(llama?.installed_tag),
    studioVersion: str(health?.studio_version) ?? str(health?.version),
    os: str(sys?.platform),
    cpuThreads: num(cpu?.logical_count) ?? num(sys?.cpu_count),
    ramGb: num(memory?.total_gb),
  };
}

interface Completion {
  ttftMs: number | null;
  wallMs: number;
  endedAt: number;
  /** The terminal usage chunk's completion_tokens; null when the server sent none. */
  usageTokens: number | null;
  timings: Record<string, unknown>;
  toolCalls: ToolCall[];
  reply: ReplyRecorder;
}

type ToolCall = { id: string; type: "function"; function: { name: string; arguments: string } };
type ChatMessage = {
  role: string;
  content: string;
  // biome-ignore lint/style/useNamingConvention: API schema
  reasoning_content?: string;
  // biome-ignore lint/style/useNamingConvention: API schema
  tool_calls?: ToolCall[];
  // biome-ignore lint/style/useNamingConvention: API schema
  tool_call_id?: string;
};

type Turn = { c: Completion; promptIndex: number; turn: number | null };

/** A load or a generation past its limit, or a row too slow to be anything but out of memory. */
class RowLimitError extends Error {}

// Out of VRAM, a row spills to system RAM and crawls (on Windows with the desktop) instead of failing.
const LOAD_LIMIT_MS = 8 * 60_000;
const MIN_GEN_LIMIT_MS = 90_000;

async function readVramUsedGb(signal: AbortSignal): Promise<number | null> {
  try {
    const res = await benchmarkFetch("/api/system?refresh_memory=true", { signal });
    if (!res.ok) return null;
    const sys = (await res.json()) as SystemInfoResponse;
    const gpu = sys.inference_gpu?.available ? sys.inference_gpu : sys.gpu;
    const { usedGb } = machineGpus(gpu);
    return usedGb === null ? null : Math.round(usedGb * 10) / 10;
  } catch {
    return null;
  }
}

function genLimitMs(maxTokens: number): number {
  return Math.max(MIN_GEN_LIMIT_MS, (maxTokens / 4) * 1000 + 30_000);
}

async function withLimit<T>(
  ms: number,
  signal: AbortSignal,
  what: string,
  fn: (s: AbortSignal) => Promise<T>,
): Promise<T> {
  // An abort from before this call is not replayed to a late listener.
  if (signal.aborted) throw signal.reason ?? abortError();
  const ctl = new AbortController();
  const onAbort = () => ctl.abort(signal.reason);
  signal.addEventListener("abort", onAbort, { once: true });
  let timedOut = false;
  const timer = window.setTimeout(() => {
    timedOut = true;
    ctl.abort(new DOMException(what, "TimeoutError"));
  }, ms);
  try {
    return await fn(ctl.signal);
  } catch (err) {
    // A reply that failed while its stream is still open would keep generating, and block the next load.
    ctl.abort(err);
    if (timedOut && !signal.aborted)
      throw new RowLimitError(
        `${what} took over ${Math.round(ms / 60_000) || 1} min, so it was stopped`,
      );
    throw err;
  } finally {
    window.clearTimeout(timer);
    signal.removeEventListener("abort", onAbort);
  }
}

async function streamOnce(
  model: string,
  messages: ChatMessage[] | null,
  config: BenchConfig,
  sampling: ChatSampling,
  signal: AbortSignal,
  leaseHolder?: string,
  chatFields?: Record<string, unknown>,
): Promise<Completion> {
  const started = performance.now();
  const session = chatFields
    ? withSessionPermissions(chatFields, useChatRuntimeStore.getState())
    : undefined;
  // Auth refresh and Desktop backoff can outlive the policy used to serialize this turn.
  // Recheck the sent fields after each wait. Never replay a less restricted body.
  const beforeRetry = () => {
    if (!session) return;
    const current = withSessionPermissions(session, useChatRuntimeStore.getState());
    if (
      current.permission_mode !== session.permission_mode ||
      current.sandbox_level !== session.sandbox_level ||
      current.bypass_permissions !== session.bypass_permissions ||
      current.confirm_tool_calls !== session.confirm_tool_calls
    ) {
      throw new Error("Chat permissions changed before the benchmark could retry. Run the sweep again.");
    }
  };
  const res = await benchmarkFetch("/v1/chat/completions", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...(chatFields ? { "X-Unsloth-Events": "1" } : {}),
      ...leaseHeaders(leaseHolder),
    },
    body: JSON.stringify({
      ...session,
      model,
      ...(messages ? { messages } : {}),
      stream: true,
      // biome-ignore lint/style/useNamingConvention: API schema
      stream_options: { include_usage: true },
      // biome-ignore lint/style/useNamingConvention: API schema
      max_tokens: config.maxTokens,
      ...sampling,
      // Chat's seed or none: a fixed seed turns llama-server's prompt cache off.
      ...(chatFields ? (chatFields.seed == null ? {} : { seed: chatFields.seed }) : { seed: config.seed }),
    }),
    signal,
  }, session ? { beforeRetry } : undefined);
  if (!res.ok || !res.body) {
    const text = await res.text().catch(() => "");
    throw new Error(
      `Chat completion answered ${res.status}${text ? `: ${text.slice(0, 300)}` : ""}`,
    );
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let ttftMs: number | null = null;
  // Only the server's counts are tokens: one SSE delta can carry several.
  let usageTokens: number | null = null;
  let timings: Record<string, unknown> = {};
  const calls: ToolCall[] = [];
  const reply = createReplyRecorder(chatFields);
  // A stream cut before [DONE] or a finish_reason measured only a prefix.
  let finished = false;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let cut = buffer.search(/\r?\n\r?\n/);
    while (cut >= 0) {
      const event = buffer.slice(0, cut);
      buffer = buffer.slice(cut + (buffer[cut] === "\r" ? 4 : 2));
      cut = buffer.search(/\r?\n\r?\n/);
      const data = event
        .split(/\r?\n/)
        .filter((l) => l.startsWith("data:"))
        .map((l) => l.slice(5).trim())
        .join("\n");
      if (data === "[DONE]") finished = true;
      if (!data || data === "[DONE]") continue;
      let chunk: Record<string, unknown>;
      try {
        chunk = JSON.parse(data) as Record<string, unknown>;
      } catch {
        continue;
      }
      const err = chunk.error as { message?: string } | undefined;
      if (err) throw new Error(err.message ?? "Stream error");
      if (chunk.type === "tool_start") {
        if (chunk.awaiting_confirmation === true)
          throw new Error(
            "A tool call is waiting for approval. Turn off the tool or choose a different prompt set and run again.",
          );
      }
      reply.add(chunk);
      if (chunk.timings && typeof chunk.timings === "object")
        timings = chunk.timings as Record<string, unknown>;
      const usage = chunk.usage as { completion_tokens?: unknown } | undefined;
      if (usage && typeof usage.completion_tokens === "number")
        usageTokens = usage.completion_tokens;
      const choices = Array.isArray(chunk.choices)
        ? (chunk.choices as Record<string, unknown>[])
        : [];
      for (const choice of choices) {
        if (choice.finish_reason) finished = true;
        const delta = (choice.delta ?? {}) as Record<string, unknown>;
        const piece = [
          delta.content,
          delta.reasoning_content,
          delta.reasoning,
        ].find((x) => typeof x === "string" && x.length > 0);
        const callDeltas = Array.isArray(delta.tool_calls)
          ? (delta.tool_calls as Record<string, unknown>[])
          : [];
        for (const d of callDeltas) {
          const i = typeof d.index === "number" ? d.index : calls.length;
          const fn = (d.function ?? {}) as Record<string, unknown>;
          calls[i] ??= { id: "", type: "function", function: { name: "", arguments: "" } };
          if (typeof d.id === "string") calls[i].id = d.id;
          if (typeof fn.name === "string") calls[i].function.name += fn.name;
          if (typeof fn.arguments === "string") calls[i].function.arguments += fn.arguments;
        }
        if (callDeltas.length && ttftMs === null) ttftMs = performance.now() - started;
        if (piece && ttftMs === null) ttftMs = performance.now() - started;
      }
    }
  }
  if (!finished) throw new Error("The stream closed before the reply finished");
  return {
    ttftMs,
    wallMs: performance.now() - started,
    // From the same clock as wallMs, which a system time change does not move.
    endedAt: Math.round(performance.timeOrigin + performance.now()),
    usageTokens,
    timings,
    toolCalls: calls.filter(Boolean),
    reply,
  };
}

const HOLD_AFTER_RESTORE_MS = 15_000;

function num(v: unknown): number | null {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

function abortError(): DOMException {
  return new DOMException("Benchmark cancelled", "AbortError");
}

/**
 * Run every variant in order. Resolves with the finished run; a cancelled run resolves
 * too, with the rows it reached, so partial results are never thrown away.
 */
export async function runBenchmark(
  config: BenchConfig,
  events: RunnerEvents,
  signal: AbortSignal,
): Promise<BenchRun> {
  let status = await getChatModelStatus(signal);
  // First: on a cold load of /benchmarks the store still holds its defaults.
  await adoptLoadedModel(status);
  const original = status;
  // Taken now: chat's status polling adopts each variant into the store chatBaseLoad reads.
  const originalLoad = restorePayload(original, await chatBaseLoad(original));
  const picksOther =
    Boolean(config.tuneModel) &&
    (config.tuneModel !== status.active_model ||
      (config.tuneVariant ?? null) !== (status.gguf_variant ?? null));
  // Its file grant lasts minutes and each load spends one, so its rows or its restore would fail.
  if (original.native_load_id && (!picksOther || config.restoreAfter))
    throw new BenchSetupError(
      "The loaded GGUF was opened with the file picker, which can't be reloaded for a sweep. Move it to a models folder and load it from the model list.",
    );
  const prompts = promptsFor(config.promptSet, config.customPrompt);
  const session = config.promptSet === SESSION_PROMPT_ID;
  if (prompts.length === 0)
    throw new BenchSetupError("The custom prompt is empty.");

  // Setup lives inside the restore scope below: a Stop during it must still put chat back.
  let run: BenchRun | null = null;
  let swapped = false;
  // One per conversation that could run tools, deleted with their files once the sweep ends.
  const sandboxes: string[] = [];
  let conversations = 0;
  const setOutcome = (o: VariantOutcome) => {
    if (!run) return;
    run.outcomes = run.outcomes.map((x) => (x.label === o.label ? o : x));
    events.onOutcome(o);
  };

  let fastest = 0;
  // Once a context size runs out of memory, every larger one will too.
  let failedContext: number | null = null;
  // Same for offload: a placement that ran out means every hungrier one will.
  let failedDemand: number | null = null;
  const relativeFloor = config.sweep !== "offload";
  const contextSweep = config.sweep === "context";
  // Chat adopts every load it sees, and a mid-reload status switches its tool pills off.
  const chatHold = holdChatSettings(useChatRuntimeStore, benchmarkAccountActive);
  const mayRestore = () =>
    benchmarkAccountActive() &&
    config.restoreAfter &&
    Boolean(original.active_model) &&
    (run !== null || swapped) &&
    events.ownsServer?.() !== false;
  // A closed or reloaded tab never reaches the restore below, so the request goes out as it closes.
  let restoringOnClose = false;
  const onPageHide = () => {
    restoringOnClose = mayRestore() && restoreOnClose(originalLoad, events.leaseHolder);
  };
  window.addEventListener("pagehide", onPageHide);
  events.onCloseHandled?.(() => restoringOnClose);
  try {
    if (config.tuneModel && picksOther) {
      // The restore sends llama.cpp settings, which would bring this model back in 4-bit or on another engine.
      if (config.restoreAfter && original.active_model && !onLlamaCpp(original))
        throw new BenchSetupError(
          "The model loaded in chat runs on another backend, so a sweep can't put it back afterwards. Unload it, or turn off \"Restore chat's settings after\", then run again.",
        );
      events.onProgress(`Loading ${config.tuneModel}`);
      // Set before the load: an aborted swap may already have switched the server, so restore covers it.
      swapped = true;
      const picked = {
        ...(await chatBaseLoad(
          {
            ...status,
            active_model: config.tuneModel,
            gguf_variant: config.tuneVariant ?? null,
          },
          false,
        )),
        // chatBaseLoad falls back to chat's quant, which belongs to another model here.
        gguf_variant: config.tuneVariant ?? null,
      };
      await benchLoad(
        variantLoad(picked, switchVariant(config.sweep, config.variants)),
        signal,
        events.leaseHolder,
      );
      status = await getInferenceStatus(signal, loadedModelKey(config.tuneModel, config.tuneVariant), benchmarkFetch);
    }
    if (!status.active_model)
      throw new BenchSetupError(
        "Load a GGUF model in chat first. Benchmarks measure the model that is loaded.",
      );
    if (!onLlamaCpp(status))
      throw new BenchSetupError(
        "Benchmarks run on GGUF models. The loaded model runs on another backend.",
      );

    const sameModel =
      Boolean(original.active_model) &&
      original.active_model === status.active_model &&
      (original.gguf_variant ?? null) === (status.gguf_variant ?? null);
    const base = await chatBaseLoad(status, sameModel);
    const benched = loadedModelKey(base.model_path, base.gguf_variant);
    const sampling = chatSampling(useChatRuntimeStore.getState());
    config = { ...config, temperature: sampling.temperature };
    requireBenchmarkAccount();
    const chatTurn = session ? await snapshotChatTurn() : null;
    requireBenchmarkAccount();
    run = {
      id: `run-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`,
      createdAt: Date.now(),
      finishedAt: null,
      model: status.active_model,
      ggufVariant: status.gguf_variant ?? null,
      kv: status.cache_type_kv ?? null,
      context: status.context_length ?? null,
      config,
      meta: { ...(await readMeta(status, signal)), ...(chatTurn ? { chat: chatTurn.features } : {}) },
      base: chatSettings(useChatRuntimeStore.getState(), sameModel, base),
      outcomes: config.variants.map((v) => ({ label: v.label, state: "queued" })),
      results: [],
    };
    const benchRun = run;
    events.onStart(run);
    const wantsDrafter = config.variants.some((v) => drafterKind(v.load.speculative_type) !== null);
    const caps =
      config.variants.some((v) => v.load.spec_draft_cache_type) || wantsDrafter || config.sweep === "ngram"
        ? await getJson(
            `/api/benchmarks/capabilities${wantsDrafter ? `?drafters=true&model=${encodeURIComponent(benched)}` : ""}`,
            signal,
          )
        : null;
    const draftCacheType = caps?.draft_cache_type ?? null;
    // Older builds drop the ngram floor beside MTP, so those rows would all run the same settings.
    const fixedCombined = config.sweep === "ngram" && caps?.ngram_mod_flavor === "legacy";
    const noDrafter = new Map<string, string>();
    const offered = (caps?.drafters ?? {}) as Record<string, { available?: boolean | null; reason?: string | null }>;
    for (const [kind, o] of Object.entries(offered))
      if (o?.available === false) noDrafter.set(kind, drafterSkipReason(kind, o.reason ?? null));
    // Held from what chat served when the sweep measures chat's own model, else from the first row.
    const chatHeld = sameModel ? heldFromChat(config.sweep, base, servedSubset(original)) : {};
    let pin: VariantLoad | null = Object.keys(chatHeld).length ? { ...chatHeld } : null;
    // What the first measured row ran: every later row must match it in all it doesn't vary.
    let firstServed: Record<string, unknown> | null = null;
    for (const variant of config.variants) {
      if (signal.aborted) throw abortError();
      const ctx = variant.load.max_seq_length;
      if (failedContext !== null && ctx !== undefined && ctx >= failedContext) {
        setOutcome({
          label: variant.label,
          state: "skipped",
          reason: `a smaller context already ran out of memory`,
        });
        continue;
      }
      const demand = offloadDemand(variant.load);
      if (failedDemand !== null && demand !== null && demand >= failedDemand) {
        setOutcome({
          label: variant.label,
          state: "skipped",
          reason: "a lighter placement already ran out of memory",
        });
        continue;
      }
      const kind = drafterKind(variant.load.speculative_type);
      if (kind && noDrafter.has(kind)) {
        setOutcome({ label: variant.label, state: "skipped", reason: noDrafter.get(kind) ?? "" });
        continue;
      }
      if (fixedCombined && variant.load.speculative_type === "mtp+ngram") {
        setOutcome({
          label: variant.label,
          state: "skipped",
          reason: "this llama.cpp build can't tune ngram while MTP is on. Update llama.cpp to compare these rows",
        });
        continue;
      }
      setOutcome({ label: variant.label, state: "loading" });
      events.onProgress(`Loading ${variant.label}`);
      const loadStarted = performance.now();
      let modelId: string;
      try {
        const loaded = await withLimit(LOAD_LIMIT_MS, signal, "Loading", (s) =>
          benchLoad(variantLoad(base, withPin(variant, pin), variant.load.speculative_type === undefined), s, events.leaseHolder),
        );
        // A bare repo id goes to whichever of its kept quants was used last.
        modelId = pinnedCheckpoint(loaded.model, base.gguf_variant);
      } catch (err) {
        if (signal.aborted) throw abortError();
        const message = err instanceof Error ? err.message : String(err);
        // A load past its time limit says nothing about memory: later rows still get their turn.
        const oom = looksOutOfMemory(message);
        if (oom && ctx !== undefined && demand === null && contextSweep)
          failedContext = Math.min(failedContext ?? ctx, ctx);
        if (demand !== null && looksOutOfVram(message))
          failedDemand = Math.min(failedDemand ?? demand, demand);
        setOutcome({
          label: variant.label,
          state: "error",
          reason: oom ? `out of memory: ${message}` : message,
        });
        continue;
      }
      requireBenchmarkAccount();
      const loadMs = performance.now() - loadStarted;
      let served: InferenceStatusResponse;
      try {
        served = await getInferenceStatus(signal, benched, benchmarkFetch);
      } catch (err) {
        if (signal.aborted) throw abortError();
        requireBenchmarkAccount();
        // This row cannot be verified, but the next row loads its own settings.
        setOutcome({
          label: variant.label,
          state: "error",
          reason: `Could not verify the loaded settings: ${err instanceof Error ? err.message : String(err)}`,
        });
        continue;
      }
      // Checked against the pinned row: a held KV or slot count the server couldn't keep skips it.
      const mismatch =
        servedMismatch(withPin(variant, pin), {
          ...served,
          draft_cache_type: typeof draftCacheType === "boolean" ? draftCacheType : null,
        }) ?? (firstServed ? heldMismatch(config.sweep, base, variant, firstServed, served) : null);
      if (mismatch) {
        if (kind && served.spec_fallback_reason === "drafter_not_found")
          noDrafter.set(kind, mismatch);
        setOutcome({
          label: variant.label,
          state: "skipped",
          reason: mismatch,
          served: servedSubset(served),
        });
        continue;
      }
      const vram = await readVramUsedGb(signal);
      const servedInfo = {
        ...servedSubset(served),
        ...(vram !== null ? { vram_used_gb: vram } : {}),
      };
      setOutcome({
        label: variant.label,
        state: "running",
        served: servedInfo,
      });
      if (!firstServed) {
        firstServed = servedInfo;
        pin = { ...pinFromServed(config.sweep, base, servedInfo), ...chatHeld };
      }
      const total = config.warmup + config.repetitions;
      // Slots only matter with requests in flight at once: a parallel row sends one stream per slot.
      const streams =
        config.sweep === "parallel" ? Math.max(1, variant.load.n_parallel ?? 1) : 1;
      let rowFailure: string | null = null;
      let rowFailureLimited = false;
      // Slow, not out of memory: experts in RAM run slow by design, so hungrier rows still get a turn.
      let rowFloorStop = false;
      for (let rep = 0; rep < total; rep++) {
        if (signal.aborted) throw abortError();
        const warmup = rep < config.warmup;
        events.onProgress(
          warmup
            ? `${variant.label} · warm-up ${rep + 1}/${config.warmup}`
            : `${variant.label} · run ${rep + 1 - config.warmup}/${config.repetitions}`,
        );
        // Every variant starts on the same prompt. A failing lane stops its siblings, and the row waits
        // for them, so no stray generation is on the server when the next row loads.
        const lanes = new AbortController();
        const stopLanes = () => lanes.abort(signal.reason);
        signal.addEventListener("abort", stopLanes, { once: true });
        const limit = (what: string, fn: (s: AbortSignal) => Promise<Completion>) =>
          withLimit(genLimitMs(config.maxTokens), lanes.signal, what, fn);
        const lane = async (k: number): Promise<Turn[]> => {
          const first = lanePromptIndex(config.rotatePrompts, rep, k, prompts.length);
          if (!chatTurn)
            return [
              {
                c: await limit("A generation", (s) =>
                  streamOnce(
                    modelId,
                    [{ role: "user", content: prompts[first] }],
                    config,
                    sampling,
                    s,
                    events.leaseHolder,
                  ),
                ),
                promptIndex: first,
                turn: null,
              },
            ];
          const thread = SESSION_THREADS[first % SESSION_THREADS.length];
          const turns: Turn[] = [];
          const history: ThreadMessage[] = [];
          const sandboxId = `${benchRun.id}-${++conversations}`;
          if (chatTurn.fields.enable_tools === true) sandboxes.push(sandboxId);
          for (let t = 0; t < Math.min(SESSION_TURNS, thread.length); t++) {
            history.push(userMessage(`bench-u${k}-${t}`, thread[t]));
            requireBenchmarkAccount();
            const fields = await sessionTurnFields(chatTurn, history, sandboxId);
            const c = await limit("A session turn", (s) =>
              streamOnce(modelId, null, config, sampling, s, events.leaseHolder, fields),
            );
            turns.push({ c, promptIndex: first % SESSION_THREADS.length, turn: t });
            history.push(assistantMessage(`bench-a${k}-${t}`, c.reply.content()));
          }
          return turns;
        };
        let batch: Turn[][];
        const settled = await Promise.allSettled(
          Array.from({ length: streams }, (_, k) =>
            lane(k).catch((err) => {
              lanes.abort(err);
              throw err;
            }),
          ),
        );
        signal.removeEventListener("abort", stopLanes);
        const failed = settled.find((x): x is PromiseRejectedResult => x.status === "rejected");
        if (failed) {
          if (signal.aborted) throw abortError();
          const err: unknown = lanes.signal.reason ?? failed.reason;
          rowFailure = err instanceof Error ? err.message : String(err);
          const stop = generationStop(err instanceof RowLimitError, rowFailure);
          rowFailureLimited = stop.limited;
          rowFloorStop = stop.slow;
          break;
        }
        batch = settled.map((x) => (x as PromiseFulfilledResult<Turn[]>).value);
        const repResults: RunResult[] = [];
        for (const [k, turns] of batch.entries()) {
          for (const { c, promptIndex: pi, turn } of turns) {
            const t = c.timings;
            const genTokens = completionTokens(t, c.usageTokens);
            const decodeMs = c.ttftMs === null ? null : c.wallMs - c.ttftMs;
            const result: RunResult = {
              variant: variant.label,
              rep,
              warmup,
              promptIndex: pi,
              tps: num(t.predicted_per_second),
              promptTps: num(t.prompt_per_second),
              promptTokens: num(t.prompt_n),
              genTokens,
              ttftMs: c.ttftMs,
              wallMs: c.wallMs,
              clientTps:
                genTokens !== null && decodeMs && decodeMs > 0
                  ? (genTokens / decodeMs) * 1000
                  : null,
              draftN: num(t.draft_n),
              draftAccepted: num(t.draft_n_accepted),
              loadMs: rep === 0 && k === 0 && !turn ? loadMs : null,
              at: c.endedAt,
              streams,
              stream: streams > 1 ? k : null,
              turn,
              tools: c.reply.toolNames().join(",") || null,
              cachedTokens: num(t.cache_n),
            };
            run.results.push(result);
            events.onResult(result);
            repResults.push(result);
          }
        }
        // Rows of a slots sweep, one slot included, compare on tokens over wall time. The fixed floor
        // takes decode speed, so a slow prompt alone never reads as a spill.
        const rates =
          config.sweep === "parallel"
            ? [
                {
                  rate: repRate(repResults, true) ?? 0,
                  decode: (repRate(repResults, false) ?? 0) * streams,
                },
              ]
            : repResults.map((r) => {
                const rate = r.tps ?? r.clientTps ?? 0;
                return { rate, decode: rate };
              });
        for (const { rate, decode } of rates) {
          if (!rowFailure && spilled(rate, warmup, relativeFloor ? fastest : 0, decode)) {
            rowFailure = tooSlowReason(rate, variant.load);
            rowFailureLimited = true;
            rowFloorStop = true;
          }
          if (!warmup) fastest = Math.max(fastest, rate);
        }
        if (rowFloorStop) break;
      }
      if (rowFailure) {
        if (rowFailureLimited) {
          if (ctx !== undefined && demand === null && contextSweep)
            failedContext = Math.min(failedContext ?? ctx, ctx);
          if (demand !== null && !rowFloorStop && looksOutOfVram(rowFailure))
            failedDemand = Math.min(failedDemand ?? demand, demand);
        }
        setOutcome({
          label: variant.label,
          state: "error",
          reason: rowFailure,
          served: servedInfo,
        });
        continue;
      }
      setOutcome({
        label: variant.label,
        state: "done",
        served: servedInfo,
      });
    }
  } catch (err) {
    if (!signal.aborted) throw err;
    if (run)
      for (const o of run.outcomes) {
        if (
          o.state === "queued" ||
          o.state === "loading" ||
          o.state === "running"
        )
          setOutcome({ ...o, state: "cancelled" });
      }
  } finally {
    window.removeEventListener("pagehide", onPageHide);
    if (run) run.finishedAt = Date.now();
    if (mayRestore()) {
      events.onProgress("Restoring your original settings");
      // The model chat had open, not the one a tuneModel run swapped in.
      await loadModel(originalLoad, {
        runtime: "chat",
        headers: leaseHeaders(events.leaseHolder),
        request: benchmarkFetch,
      }).catch((err) =>
        events.onRestoreError?.(
          err instanceof Error ? err.message : String(err),
        ),
      );
    }
    if (benchmarkAccountActive()) {
      void deleteChatThreads(sandboxes, { deleteFiles: true }, benchmarkFetch).catch(() => undefined);
    }
    // Chat's status poll can still adopt the restore a few seconds later.
    window.setTimeout(chatHold.release, HOLD_AFTER_RESTORE_MS);
  }
  // A Stop during setup, before any row: reject as a cancel, the restore above already ran.
  if (!run) throw abortError();
  return run;
}

function onLlamaCpp(status: InferenceStatusResponse): boolean {
  return status.is_gguf !== false && !ggufOnManagedEngine(true, status.engine);
}

function restorePayload(before: InferenceStatusResponse, base: LoadPayload): LoadPayload {
  return {
    ...base,
    llama_extra_args: before.requested_llama_extra_args ?? base.llama_extra_args,
    force_reload: true,
  };
}

/** The restore for a closing tab: keepalive outlives the page, and the server finishes the load. */
function restoreOnClose(payload: LoadPayload, holder?: string): boolean {
  const body = JSON.stringify(payload);
  const keepalive = isUnderKeepaliveBudget(body);
  const headers: Record<string, string> = { "Content-Type": "application/json", ...leaseHeaders(holder) };
  if (keepalive && holder) headers["X-Unsloth-Bench-Close"] = "1";
  void benchmarkFetch("/api/inference/load", {
    method: "POST",
    headers,
    body,
    keepalive,
  }).catch(() => undefined);
  return keepalive && Boolean(holder);
}
