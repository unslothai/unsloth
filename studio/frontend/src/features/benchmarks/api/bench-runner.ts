// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Runs a sweep against this backend: per variant, reload the loaded GGUF with the
// variant's overrides, then stream timed completions and keep llama-server's own
// timings. Everything goes through the public load / status / chat routes.

import type { ThreadMessage } from "@assistant-ui/react";
import { authFetch } from "@/features/auth";
import {
  type InferenceStatusResponse,
  getInferenceStatus,
  loadModel,
  unloadModel,
  useChatRuntimeStore,
} from "@/features/chat";
import { isUnderKeepaliveBudget } from "@/lib/keepalive-budget";
import { gpuMemoryDisplay } from "@/hooks/gpu-memory-display";
import { resolveGpuVramUsedGb } from "@/hooks/gpu-vram";
import type { SystemInfoResponse } from "@/hooks/use-system";
import {
  assistantMessage,
  chatSessionFields,
  type SessionToolCall,
  userMessage,
} from "./chat-session";
import { holdChatSettings } from "../lib/chat-hold";
import {
  type ChatSampling,
  adoptLoadedModel,
  chatBaseLoad,
  chatSampling,
  chatSettings,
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
  offloadDemand,
  canonicalSpec,
  completionTokens,
  repRate,
  spilled,
  heldFromChat,
  pinFromServed,
  promptsFor,
  SESSION_PROMPT_ID,
  SESSION_THREADS,
  SESSION_TURNS,
  servedMismatch,
  variantLoad,
  withPin,
} from "../lib/bench-math";

export interface RunnerEvents {
  /** The run as it will be saved, before its first row: model, settings and machine known. */
  onStart: (run: BenchRun) => void;
  onOutcome: (outcome: VariantOutcome) => void;
  onResult: (result: RunResult) => void;
  onProgress: (text: string) => void;
  /** Chat's model could not be put back after the sweep; the finished run is still kept. */
  onRestoreError?: (message: string) => void;
  /** False once another runner holds the lease: its loads own the server, so skip the restore. */
  ownsServer?: () => boolean;
  /** Sent with every generation so the server can tell the sweep's own traffic from anyone else's. */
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
      { signal, runtime: "chat", headers },
    );
  } catch (err) {
    if (signal.aborted)
      await unloadModel(
        { model_path: payload.model_path, cancel_load_request_id: requestId },
        headers,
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
    const res = await authFetch(path, { signal });
    return res.ok ? ((await res.json()) as Record<string, unknown>) : null;
  } catch {
    return null;
  }
}

async function readMeta(signal: AbortSignal): Promise<RunMeta> {
  const [llama, hw, health, sys] = await Promise.all([
    getJson("/api/llama/backend", signal),
    getJson("/api/system/hardware", signal),
    getJson("/api/health", signal),
    getJson("/api/system", signal),
  ]);
  const gpu = (hw?.gpu ?? null) as Record<string, unknown> | null;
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
    gpu: str(gpu?.gpu_name),
    vramGb: num(gpu?.vram_total_gb),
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
  /** The terminal usage chunk's completion_tokens; null when the server sent none. */
  usageTokens: number | null;
  timings: Record<string, unknown>;
  /** The reply, which a chat session sends back as history the way chat replays it. */
  text: string;
  reasoning: string;
  toolCalls: ToolCall[];
  /** Tools the server ran inside this turn (chat's own tool loop). */
  serverTools: SessionToolCall[];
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

// A row that ran out of VRAM spills to system RAM and crawls rather than failing, and on
// Windows that spill takes the desktop with it. These limits turn that into a skipped row.
const LOAD_LIMIT_MS = 8 * 60_000;
const MIN_GEN_LIMIT_MS = 90_000;

async function readVramUsedGb(signal: AbortSignal): Promise<number | null> {
  try {
    const res = await authFetch("/api/system?refresh_memory=true", { signal });
    if (!res.ok) return null;
    const sys = (await res.json()) as SystemInfoResponse;
    const gpu = sys.inference_gpu?.available ? sys.inference_gpu : sys.gpu;
    const used = resolveGpuVramUsedGb(gpuMemoryDisplay(gpu).usageGpu);
    return used === null ? null : Math.round(used * 10) / 10;
  } catch {
    return null;
  }
}

function genLimitMs(maxTokens: number): number {
  // Room for 4 tok/s plus a slow prompt; anything slower is caught by the floor anyway.
  return Math.max(MIN_GEN_LIMIT_MS, (maxTokens / 4) * 1000 + 30_000);
}

async function withLimit<T>(
  ms: number,
  signal: AbortSignal,
  what: string,
  fn: (s: AbortSignal) => Promise<T>,
): Promise<T> {
  // An abort that fired before this call (a Stop, or a sibling lane failing while a session turn
  // was still being built) is not replayed to a late listener, so the turn must not start.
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
  /** A chat-session turn: chat's own request fields, sent on chat's event channel. */
  chatFields?: Record<string, unknown>,
): Promise<Completion> {
  const started = performance.now();
  const res = await authFetch("/v1/chat/completions", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...(chatFields ? { "X-Unsloth-Events": "1" } : {}),
      ...leaseHeaders(leaseHolder),
    },
    body: JSON.stringify({
      ...chatFields,
      model,
      ...(messages ? { messages } : {}),
      stream: true,
      // biome-ignore lint/style/useNamingConvention: API schema
      stream_options: { include_usage: true },
      // biome-ignore lint/style/useNamingConvention: API schema
      max_tokens: config.maxTokens,
      ...sampling,
      // A chat-session turn sends chat's seed or none, as chat does: a fixed seed turns llama-server's
      // prompt cache off, and every turn would re-prefill the whole history.
      ...(chatFields ? (chatFields.seed == null ? {} : { seed: chatFields.seed }) : { seed: config.seed }),
    }),
    signal,
  });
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
  let text = "";
  let reasoning = "";
  const calls: ToolCall[] = [];
  const serverTools: SessionToolCall[] = [];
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
            "A tool call is waiting for approval because chat's tool permission is Ask. Set it to Auto or Full access, or turn the tools off, then run again",
          );
        const args =
          chunk.arguments && typeof chunk.arguments === "object"
            ? (chunk.arguments as Record<string, unknown>)
            : {};
        serverTools.push({
          id: String(chunk.tool_call_id ?? `tool-${serverTools.length}`),
          name: String(chunk.tool_name ?? ""),
          args,
          argsText: typeof chunk.arguments_text === "string" ? chunk.arguments_text : JSON.stringify(args),
          provenance: chunk.provenance,
        });
        continue;
      }
      if (chunk.type === "tool_end") {
        const call = serverTools.find((t) => t.id === chunk.tool_call_id);
        if (call) call.result = typeof chunk.result === "string" ? chunk.result : "";
        continue;
      }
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
        if (typeof delta.content === "string") text += delta.content;
        const think = delta.reasoning_content ?? delta.reasoning;
        if (typeof think === "string") reasoning += think;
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
    usageTokens,
    timings,
    text,
    reasoning,
    toolCalls: calls.filter(Boolean),
    serverTools,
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
  let status = await getInferenceStatus(signal);
  // Before the chatBaseLoad snapshot below: on a cold load of /benchmarks the store still holds
  // its defaults, and the sweep and the restore would run on those.
  await adoptLoadedModel(status);
  // Chat's model before the sweep; a run that names its own model still restores this one.
  const original = status;
  // Snapshot the original load now: chatBaseLoad reads the live chat store, and if the user
  // goes back to Chat mid-run its status polling adopts each variant's settings, so recomputing
  // it at restore time would put the original model back with the last variant's KV/context/etc.
  const originalLoad = restorePayload(original, chatBaseLoad(original));
  // Its file grant lasts minutes and each load spends one, so the sweep and the restore would fail.
  if (original.native_load_id)
    throw new BenchSetupError(
      "The loaded GGUF was opened with the file picker, which can't be reloaded for a sweep. Move it to a models folder and load it from the model list.",
    );
  const prompts = promptsFor(config.promptSet, config.customPrompt);
  // A chat session sends what chat would, turn by turn, over a history that grows.
  const session = config.promptSet === SESSION_PROMPT_ID;
  if (prompts.length === 0)
    throw new BenchSetupError("The custom prompt is empty.");

  // The initial model swap and setup live inside the restore scope below: a Stop during that
  // first load must still put chat back on its own model, not leave it on the benchmark target.
  let run: BenchRun | null = null;
  let swapped = false;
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
  // Offload rows are meant to differ a lot in speed; only the absolute floor applies.
  const relativeFloor = config.sweep !== "offload";
  // Only a context sweep can rule out larger contexts; offload rows all share one context.
  const contextSweep = config.sweep === "context";
  // Chat adopts every load the sweep makes and can switch its tool pills off on a mid-reload status;
  // the user's chat settings stay as they were until the restore has settled.
  const chatHold = holdChatSettings(useChatRuntimeStore);
  const mayRestore = () =>
    config.restoreAfter &&
    Boolean(original.active_model) &&
    (run !== null || swapped) &&
    events.ownsServer?.() !== false;
  // A closed or reloaded tab never reaches the restore below, so the request goes out as it closes.
  const onPageHide = () => {
    if (mayRestore()) restoreOnClose(originalLoad, events.leaseHolder);
  };
  window.addEventListener("pagehide", onPageHide);
  try {
    // A run can name a model of its own; it loads with chat's settings so the base is the same.
    if (
      config.tuneModel &&
      (config.tuneModel !== status.active_model ||
        (config.tuneVariant ?? null) !== (status.gguf_variant ?? null))
    ) {
      events.onProgress(`Loading ${config.tuneModel}`);
      // Set before the load: an aborted swap may already have switched the server, so restore covers it.
      swapped = true;
      await benchLoad(
        {
          ...chatBaseLoad(
            {
              ...status,
              active_model: config.tuneModel,
              gguf_variant: config.tuneVariant ?? null,
            },
            false,
          ),
          // chatBaseLoad falls back to chat's quant, which belongs to another model here.
          gguf_variant: config.tuneVariant ?? null,
          force_reload: true,
        },
        signal,
        events.leaseHolder,
      );
      status = await getInferenceStatus(signal);
    }
    if (!status.active_model)
      throw new BenchSetupError(
        "Load a GGUF model in chat first. Benchmarks measure the model that is loaded.",
      );
    if (status.is_gguf === false)
      throw new BenchSetupError(
        "Benchmarks run on GGUF models. The loaded model runs on another backend.",
      );

    const sameModel =
      Boolean(original.active_model) &&
      original.active_model === status.active_model &&
      (original.gguf_variant ?? null) === (status.gguf_variant ?? null);
    const base = chatBaseLoad(status, sameModel);
    const sampling = chatSampling(useChatRuntimeStore.getState());
    config = { ...config, temperature: sampling.temperature };
    run = {
      id: `run-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`,
      createdAt: Date.now(),
      finishedAt: null,
      model: status.active_model,
      ggufVariant: status.gguf_variant ?? null,
      kv: status.cache_type_kv ?? null,
      context: status.context_length ?? null,
      config,
      meta: await readMeta(signal),
      base: chatSettings(useChatRuntimeStore.getState()),
      outcomes: config.variants.map((v) => ({ label: v.label, state: "queued" })),
      results: [],
    };
    events.onStart(run);
    const wantsDrafter = config.variants.some((v) => drafterKind(v.load.speculative_type) !== null);
    const caps =
      config.variants.some((v) => v.load.spec_draft_cache_type) || wantsDrafter
        ? await getJson(`/api/benchmarks/capabilities${wantsDrafter ? "?drafters=true" : ""}`, signal)
        : null;
    const draftCacheType = caps?.draft_cache_type ?? null;
    // A drafter the build or the model can't offer is skipped before its row loads a server.
    const noDrafter = new Map<string, string>();
    const offered = (caps?.drafters ?? {}) as Record<string, { available?: boolean | null; reason?: string | null }>;
    for (const [kind, o] of Object.entries(offered))
      if (o?.available === false) noDrafter.set(kind, drafterSkipReason(kind, o.reason ?? null));
    // Slots and KV come from what chat served before the sweep when the sweep measures chat's own
    // model; the rest (and everything, for another model) from the first row that loads.
    const chatHeld = sameModel ? heldFromChat(config.sweep, base, servedSubset(original)) : {};
    let pin: VariantLoad | null = Object.keys(chatHeld).length ? { ...chatHeld } : null;
    let pinnedFromRow = false;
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
      setOutcome({ label: variant.label, state: "loading" });
      events.onProgress(`Loading ${variant.label}`);
      const loadStarted = performance.now();
      let modelId: string;
      try {
        const loaded = await withLimit(LOAD_LIMIT_MS, signal, "Loading", (s) =>
          benchLoad(variantLoad(base, withPin(variant, pin)), s, events.leaseHolder),
        );
        modelId = loaded.model;
      } catch (err) {
        if (signal.aborted) throw abortError();
        const message = err instanceof Error ? err.message : String(err);
        // A load past its time limit says nothing about memory: later rows still get their turn.
        const oom = looksOutOfMemory(message);
        if (oom && ctx !== undefined && demand === null && contextSweep)
          failedContext = Math.min(failedContext ?? ctx, ctx);
        if (oom && demand !== null)
          failedDemand = Math.min(failedDemand ?? demand, demand);
        setOutcome({
          label: variant.label,
          state: "error",
          reason: oom ? `out of memory: ${message}` : message,
        });
        continue;
      }
      const loadMs = performance.now() - loadStarted;
      const served = await getInferenceStatus(signal);
      // Checked against the pinned row: a held KV or slot count the server couldn't keep skips it.
      const mismatch = servedMismatch(withPin(variant, pin), {
        ...served,
        draft_cache_type: typeof draftCacheType === "boolean" ? draftCacheType : null,
      });
      if (mismatch) {
        // Found missing at load time: the mode's later rows skip without loading.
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
      // VRAM after the load, so offload rows can show what each placement costs.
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
      if (!pinnedFromRow) {
        pinnedFromRow = true;
        pin = { ...pinFromServed(config.sweep, base, servedInfo), ...chatHeld };
      }
      const total = config.warmup + config.repetitions;
      // Slots only matter with requests in flight at once, so a parallel row sends one stream per
      // slot; the other sweeps stay one user, which is what chat is and keeps their rows comparable.
      const streams =
        config.sweep === "parallel" ? Math.max(1, variant.load.n_parallel ?? 1) : 1;
      let rowFailure: string | null = null;
      // Only a genuine memory/limit/floor failure should skip the hungrier rows after it.
      let rowFailureLimited = false;
      // A slow row (under the speed floor or past the generation limit), not a real OOM: an offload
      // row with experts in RAM runs slow by design, so it must not skip the hungrier placements.
      let rowFloorStop = false;
      for (let rep = 0; rep < total; rep++) {
        if (signal.aborted) throw abortError();
        const warmup = rep < config.warmup;
        events.onProgress(
          warmup
            ? `${variant.label} · warm-up ${rep + 1}/${config.warmup}`
            : `${variant.label} · run ${rep + 1 - config.warmup}/${config.repetitions}`,
        );
        // Rotate within a variant, but start every variant on the same prompt so a
        // throughput gap reflects the setting, not a different prompt subset.
        // One lane failing stops its siblings, and the row waits for them, so no stray generation
        // is still on the server when the next row loads.
        const lanes = new AbortController();
        const stopLanes = () => lanes.abort(signal.reason);
        signal.addEventListener("abort", stopLanes, { once: true });
        const limit = (what: string, fn: (s: AbortSignal) => Promise<Completion>) =>
          withLimit(genLimitMs(config.maxTokens), lanes.signal, what, fn);
        // One lane is one user: a single prompt, or a whole chat session turn by turn.
        const lane = async (k: number): Promise<Turn[]> => {
          const first = lanePromptIndex(config.rotatePrompts, rep, k, prompts.length);
          if (!session)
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
          // Each lane and run starts a conversation; its turns go in order, as a person's would.
          const thread = SESSION_THREADS[first % SESSION_THREADS.length];
          const turns: Turn[] = [];
          const history: ThreadMessage[] = [];
          for (let t = 0; t < Math.min(SESSION_TURNS, thread.length); t++) {
            history.push(userMessage(`bench-u${k}-${t}`, thread[t]));
            const { fields, features } = await chatSessionFields(history);
            if (run && !run.meta.chat) run.meta.chat = features;
            const c = await limit("A session turn", (s) =>
              streamOnce(modelId, null, config, sampling, s, events.leaseHolder, fields),
            );
            turns.push({ c, promptIndex: first % SESSION_THREADS.length, turn: t });
            history.push(
              assistantMessage(`bench-a${k}-${t}`, c.text, c.reasoning, c.serverTools),
            );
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
              at: Date.now(),
              streams,
              stream: streams > 1 ? k : null,
              turn,
              tools: c.serverTools.length ? c.serverTools.map((x) => x.name).join(",") : null,
              cachedTokens: num(t.cache_n),
            };
            run.results.push(result);
            events.onResult(result);
            repResults.push(result);
          }
        }
        // A concurrent row is judged on its throughput across streams: one lane runs slower by design.
        const rates =
          streams > 1
            ? [repRate(repResults, true) ?? 0]
            : repResults.map((r) => r.tps ?? r.clientTps ?? 0);
        for (const rate of rates) {
          if (!rowFailure && spilled(rate, warmup, relativeFloor ? fastest : 0)) {
            rowFailure = `ran at ${rate.toFixed(1)} tok/s, far below the other rows, which means it spilled out of VRAM. Stopped to keep the machine responsive`;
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
          // A slow offload row is not out of memory, so it must not skip the GPU-heavier rows.
          if (demand !== null && !rowFloorStop)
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
    // Restore whenever chat's model may have changed: a variant ran, or the initial swap did.
    if (mayRestore()) {
      events.onProgress("Restoring your original settings");
      // Restore the model chat had open, not the one a tuneModel run swapped in.
      // Keep the finished run, but tell the user if chat was left on the benchmark model.
      await loadModel(originalLoad, {
        runtime: "chat",
        headers: leaseHeaders(events.leaseHolder),
      }).catch((err) =>
        events.onRestoreError?.(
          err instanceof Error ? err.message : String(err),
        ),
      );
    }
    // Chat's status poll can still adopt the restore a few seconds later.
    window.setTimeout(chatHold.release, HOLD_AFTER_RESTORE_MS);
  }
  // A Stop during setup, before any row: reject as a cancel, the restore above already ran.
  if (!run) throw abortError();
  return run;
}

/** The load that puts the model back the way chat had it before the sweep. */
function restorePayload(before: InferenceStatusResponse, base: LoadPayload): LoadPayload {
  return {
    ...base,
    llama_extra_args: before.requested_llama_extra_args ?? base.llama_extra_args,
    force_reload: true,
  };
}

/** The restore for a closing tab: keepalive outlives the page, and the server finishes the load. */
function restoreOnClose(payload: LoadPayload, holder?: string): void {
  const body = JSON.stringify(payload);
  void authFetch("/api/inference/load", {
    method: "POST",
    headers: { "Content-Type": "application/json", ...leaseHeaders(holder) },
    body,
    keepalive: isUnderKeepaliveBudget(body),
  }).catch(() => undefined);
}
