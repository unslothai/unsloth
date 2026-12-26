// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { GgufRunBase } from "../lib/gguf-run";
import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { openStreamResponse } from "@/lib/open-stream-response";
import { takeSseFrame } from "@/lib/sse-framing";

const readError = (r: Response): Promise<string> => readFastApiError(r);

export class ExportRequestError extends Error {
  status: number | null;
  constructor(message: string, status: number | null) {
    super(message);
    this.name = "ExportRequestError";
    this.status = status;
  }
}

async function parseJson<T>(response: Response): Promise<T> {
  if (!response.ok) {
    throw new ExportRequestError(await readError(response), response.status);
  }
  return (await response.json()) as T;
}

export function isRecoverableTransportError(err: unknown): boolean {
  if (err instanceof ExportRequestError) {
    return typeof err.status === "number" ? err.status >= 502 : true;
  }
  // No status means a network drop: recover by polling status.
  return err instanceof Error;
}

export interface CheckpointInfo {
  display_name: string;
  path: string;
  loss?: number | null;
}

export interface ModelCheckpoints {
  name: string;
  checkpoints: CheckpointInfo[];
  base_model?: string | null;
  peft_type?: string | null;
  lora_rank?: number | null;
  adapter_params?: number | null;
  adapter_bytes?: number | null;
  is_quantized?: boolean;
  adapter_features?: {
    dora?: boolean | null;
    full_state?: boolean | null;
    moe_target_parameters?: boolean | null;
    non_uniform?: boolean | null;
  } | null;
  gguf_base?: GgufRunBase | null;
  qat_scheme?: string | null;
}

export interface CheckpointListResponse {
  outputs_dir: string;
  models: ModelCheckpoints[];
}

export interface ExportSizeEstimate {
  fp16_bytes: number | null;
  total_params: number | null;
  source: string;
}

export interface ExportOperationResponse {
  success: boolean;
  message: string;
  /** Hub-only pushes leave `details.output_path` undefined. */
  details?: { output_path?: string | null } & Record<string, unknown>;
}

export interface ExportDrafterInfo {
  strategy: "mtp" | "eagle3" | "dspark";
  files?: string[];
  vllm_command?: string | null;
  llama_cpp_args?: string[] | string | null;
}

export interface DecisionExportInfo {
  is_decision: boolean;
  layout: "clef" | "laya";
  adapter_only: boolean;
  /** false: llama.cpp cannot serve it; null: only the export can tell. */
  eligible: boolean | null;
  reason: string | null;
  quantizations: string[];
  default_quantization: string;
  output_dir: string;
  existing_export: ({ quantizations?: string[] } & Record<string, unknown>) | null;
}

export interface DiffusionLmExportInfo {
  profile: string;
  disabled_methods: ("merged" | "lora" | "gguf")[];
  reason: string | null;
}

export interface CheckpointExportProbe {
  decision: DecisionExportInfo | null;
  diffusionLm: DiffusionLmExportInfo | null;
}

export async function fetchCheckpointExportProbe(
  checkpointPath: string,
  signal?: AbortSignal,
): Promise<CheckpointExportProbe> {
  const response = await authFetch(
    `/api/export/decision-info?checkpoint_path=${encodeURIComponent(checkpointPath)}`,
    { signal },
  );
  const body = await parseJson<{
    decision: DecisionExportInfo | null;
    diffusion_lm?: DiffusionLmExportInfo | null;
  }>(response);
  return {
    decision: body.decision ?? null,
    diffusionLm: body.diffusion_lm ?? null,
  };
}

export interface ReapOptions {
  /** Fraction of routed experts removed per MoE layer, e.g. 0.25. */
  sparsity: number;
  num_calibration_samples: number;
  /** Hugging Face dataset id; null uses the backend default. */
  dataset?: string | null;
}

export interface MoeInfo {
  num_experts: number;
  top_k: number;
  n_group?: number | null;
  topk_group?: number | null;
}

export async function fetchMoeInfo(
  model: string,
  hfToken?: string | null,
  signal?: AbortSignal,
): Promise<MoeInfo | null> {
  // Token in a header so it never lands in URLs or logs.
  const headers: Record<string, string> = {};
  if (hfToken) {
    headers["X-HF-Token"] = hfToken;
  }
  const response = await authFetch(
    `/api/export/moe-info?model=${encodeURIComponent(model)}`,
    { signal, headers },
  );
  const body = await parseJson<{
    num_experts: number | null;
    top_k: number | null;
    n_group?: number | null;
    topk_group?: number | null;
  }>(response);
  return body.num_experts && body.top_k
    ? {
        num_experts: body.num_experts,
        top_k: body.top_k,
        n_group: body.n_group ?? null,
        topk_group: body.topk_group ?? null,
      }
    : null;
}

export async function fetchCheckpoints(): Promise<CheckpointListResponse> {
  const response = await authFetch("/api/models/checkpoints");
  return parseJson<CheckpointListResponse>(response);
}

export async function fetchExportSize(
  modelId: string,
  hfToken?: string | null,
  signal?: AbortSignal,
): Promise<ExportSizeEstimate> {
  // Token in a header so it never lands in URLs or logs.
  const headers: Record<string, string> = {};
  if (hfToken) {
    headers["X-HF-Token"] = hfToken;
  }
  const response = await authFetch(
    `/api/models/export-size?model=${encodeURIComponent(modelId)}`,
    { signal, headers },
  );
  return parseJson<ExportSizeEstimate>(response);
}

export interface LoadCheckpointParams {
  checkpoint_path: string;
  max_seq_length?: number;
  load_in_4bit?: boolean;
  offload_layers?: number | "auto";
  /** Only enable for checkpoints you trust. */
  trust_remote_code?: boolean;
  approved_remote_code_fingerprint?: string | null;
  hf_token?: string | null;
}

export interface ExportMergedParams {
  save_directory: string;
  format_type?: string;
  /** Overrides format_type. */
  compressed_method?: string | null;
  push_to_hub?: boolean;
  repo_id?: string | null;
  hf_token?: string | null;
  private?: boolean;
  install_missing_dependencies?: boolean;
  reap?: ReapOptions | null;
}

export interface ExportGGUFParams {
  save_directory: string;
  quantization_method: string | string[];
  push_to_hub?: boolean;
  repo_id?: string | null;
  hf_token?: string | null;
  imatrix?: boolean;
  imatrix_path?: string | null;
  private?: boolean;
  npu_q4nx?: boolean;
  reap?: ReapOptions | null;
}

export async function convertGgufToQ4nx(params: {
  save_directory: string;
  gguf_path?: string | null;
  repo_id?: string | null;
  filename?: string | null;
  /** Non-GGUF source of config.json and tokenizer. */
  base_model: string;
  hf_token?: string | null;
}): Promise<ExportOperationResponse> {
  const response = await authFetch("/api/export/convert/q4nx", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  return parseJson<ExportOperationResponse>(response);
}

export async function exportDiffusionLora(params: {
  lora_id: string;
  save_directory: string;
}): Promise<ExportOperationResponse> {
  const response = await authFetch("/api/export/export/diffusion-lora", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  return parseJson<ExportOperationResponse>(response);
}

export interface ExportLoRAParams {
  save_directory: string;
  push_to_hub?: boolean;
  repo_id?: string | null;
  hf_token?: string | null;
  private?: boolean;
  gguf?: boolean;
  gguf_outtype?: string;
  adapter_format?: "mlx" | "peft";
}

export interface ExportRun {
  id: string;
  phase: "loading" | "exporting" | "success" | "error" | "cancelled";
  steps_done: number;
  steps_total: number;
  outputs: (ExportOperationResponse["details"] | null)[];
  error?: string | null;
  summary?: Record<string, unknown> | null;
}

/** The run continues if this page reloads or closes. */
export async function startExportRun(params: {
  op_id: string;
  load: LoadCheckpointParams;
  merged?: ExportMergedParams[];
  gguf?: ExportGGUFParams | null;
  lora?: ExportLoRAParams | null;
  summary?: object | null;
}): Promise<ExportRun> {
  // No retry: a resent POST queues a second run; recover a lost reply by op_id.
  const response = await authFetch(
    "/api/export/run",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    },
    { retryNetworkErrors: false },
  );
  return parseJson<ExportRun>(response);
}

/** Terminates the export worker only. */
export async function cancelExport(
  expectedOpId?: string | null,
): Promise<ExportOperationResponse> {
  const response = await authFetch("/api/export/cancel", {
    method: "POST",
    ...(expectedOpId
      ? {
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ expected_op_id: expectedOpId }),
        }
      : {}),
  });
  return parseJson<ExportOperationResponse>(response);
}

export interface ExportStatus {
  current_checkpoint: string | null;
  is_vision: boolean;
  is_peft: boolean;
  is_export_active: boolean;
  active_op_kind?: string | null;
  /** Counts finished ops; baseline to detect that mine finished. */
  last_op_seq?: number;
  last_op_id?: string | null;
  last_op_kind?: string | null;
  last_op_status?: "success" | "error" | "cancelled" | null;
  last_op_output_path?: string | null;
  last_op_error?: string | null;
  decision?: { layout: "clef" | "laya"; adapter_only: boolean } | null;
  run?: ExportRun | null;
}

export async function getExportStatus(runId?: string): Promise<ExportStatus> {
  const query = runId ? `?run_id=${encodeURIComponent(runId)}` : "";
  const response = await authFetch(`/api/export/status${query}`);
  return parseJson<ExportStatus>(response);
}

export type ExportLogStream = "stdout" | "stderr" | "status";

export interface ExportLogEntry {
  stream: ExportLogStream;
  line: string;
  ts: number | null;
}

export interface ExportLogPollEntry extends ExportLogEntry {
  seq: number;
}

export interface ExportLogsResponse {
  entries: ExportLogPollEntry[];
  cursor: number;
  active: boolean;
}

/** Fallback if a proxy drops or stalls SSE; dedupe by seq. */
export async function fetchExportLogs(
  since: number | null,
): Promise<ExportLogsResponse> {
  const url =
    typeof since === "number"
      ? `/api/export/logs?since=${since}`
      : "/api/export/logs";
  const response = await authFetch(url);
  return parseJson<ExportLogsResponse>(response);
}

export type ExportLogEventName = "log" | "heartbeat" | "complete" | "error";

export interface ExportLogEvent {
  event: ExportLogEventName;
  id: number | null;
  entry?: ExportLogEntry;
  error?: string;
}

interface ParsedSseMessage {
  event: string;
  id: number | null;
  data: string;
}

function parseSseMessage(raw: string): ParsedSseMessage | null {
  const lines = raw.split(/\r?\n/);
  let event = "message";
  let id: number | null = null;
  const dataLines: string[] = [];

  for (const line of lines) {
    if (!line) continue;
    if (line.startsWith("event:")) {
      event = line.slice(6).trim();
      continue;
    }
    if (line.startsWith("id:")) {
      const value = Number(line.slice(3).trim());
      id = Number.isFinite(value) ? value : null;
      continue;
    }
    if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trimStart());
      continue;
    }
  }

  if (dataLines.length === 0) return null;
  return { event, id, data: dataLines.join("\n") };
}

function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}

export async function streamExportLogs(options: {
  signal: AbortSignal;
  since?: number | null;
  onOpen?: () => void;
  onEvent: (event: ExportLogEvent) => void;
}): Promise<void> {
  const headers = new Headers();
  if (typeof options.since === "number") {
    headers.set("Last-Event-ID", String(options.since));
  }

  const url =
    typeof options.since === "number"
      ? `/api/export/logs/stream?since=${options.since}`
      : "/api/export/logs/stream";

  const response = await openStreamResponse(authFetch, url, {
    headers,
    signal: options.signal,
  });

  if (!response.ok) {
    throw new Error(await readError(response));
  }
  if (!response.body) {
    throw new Error("Export log stream unavailable");
  }

  options.onOpen?.();

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) return;

      buffer += decoder.decode(value, { stream: true });

      for (
        let frame = takeSseFrame(buffer);
        frame;
        frame = takeSseFrame(buffer)
      ) {
        const rawEvent = frame.event;
        buffer = frame.remainder;

        if (rawEvent.startsWith("retry:") || rawEvent.startsWith(":")) {
          continue;
        }

        const parsed = parseSseMessage(rawEvent);
        if (!parsed) {
          continue;
        }

        try {
          if (parsed.event === "log") {
            const payload = JSON.parse(parsed.data) as {
              stream?: ExportLogStream;
              line?: string;
              ts?: number | null;
            };
            options.onEvent({
              event: "log",
              id: parsed.id,
              entry: {
                stream: payload.stream ?? "stdout",
                line: payload.line ?? "",
                ts: payload.ts ?? null,
              },
            });
          } else if (parsed.event === "heartbeat") {
            options.onEvent({ event: "heartbeat", id: parsed.id });
          } else if (parsed.event === "complete") {
            options.onEvent({ event: "complete", id: parsed.id });
            return;
          } else if (parsed.event === "error") {
            let errorMessage = "Export log stream error";
            try {
              const payload = JSON.parse(parsed.data) as { error?: string };
              if (payload.error) errorMessage = payload.error;
            } catch {
              // fall through with default message
            }
            options.onEvent({
              event: "error",
              id: parsed.id,
              error: errorMessage,
            });
          }
        } catch (err) {
          if (isAbortError(err)) return;
        }
      }
    }
  } catch (err) {
    if (isAbortError(err)) return;
    throw err;
  } finally {
    try {
      await reader.cancel();
    } catch {
      // already closed
    }
  }
}
