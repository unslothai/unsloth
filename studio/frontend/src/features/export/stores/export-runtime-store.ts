// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import {
  cancelExport,
  getExportStatus,
  isRecoverableTransportError,
  startExportRun,
  type ExportDrafterInfo,
  type ExportLogEntry,
  type ExportLogPollEntry,
  type ExportOperationResponse,
  type ExportRun,
  type ExportStatus,
  type LoadCheckpointParams,
  type ReapOptions,
} from "../api/export-api";
import type { ExportMethod } from "../constants";

// Here, not in export-api: tests swap that module for a stub of its request functions.
function exportDrafterFrom(
  details: ExportOperationResponse["details"] | undefined,
): ExportDrafterInfo | null {
  const drafter = details?.drafter;
  if (typeof drafter !== "object" || drafter === null) return null;
  const strategy = (drafter as Record<string, unknown>).strategy;
  return strategy === "mtp" || strategy === "eagle3"
    ? (drafter as ExportDrafterInfo)
    : null;
}

/** Thrown by status recovery when the backend reports the op was cancelled. */
class ExportCanceledError extends Error {
  constructor() {
    super("Export canceled");
    this.name = "ExportCanceledError";
  }
}

// Recovery when a Cloudflare 524 cuts off the blocking run POST while the run keeps going.
const RECOVERY_POLL_INTERVAL_MS = 1500;
const RECOVERY_GRACE_MS = 15000; // wait this long for the run to appear on status
const RECOVERY_MAX_MS = 2 * 60 * 60 * 1000;
const RECOVERY_MAX_STATUS_FAILS = 5;

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/** Settle a run whose POST hit a tunnel timeout by polling for its id. */
async function recoverViaStatus(
  opId: string,
  isCurrent: () => boolean,
): Promise<ExportRun> {
  const start = Date.now();
  let statusFails = 0;

  while (Date.now() - start < RECOVERY_MAX_MS) {
    if (!isCurrent()) throw new Error("Export run superseded");
    await sleep(RECOVERY_POLL_INTERVAL_MS);

    let st: ExportStatus;
    try {
      st = await getExportStatus();
      statusFails = 0;
    } catch {
      statusFails += 1;
      if (
        Date.now() - start > RECOVERY_GRACE_MS &&
        statusFails >= RECOVERY_MAX_STATUS_FAILS
      ) {
        throw new Error("Lost connection to the export server.");
      }
      continue;
    }

    const run = st.run;
    if (run?.id === opId) {
      if (run.phase === "success") return run;
      if (run.phase === "cancelled") throw new ExportCanceledError();
      if (run.phase === "error") throw new Error(run.error || "Export failed");
      continue;
    }
    // Another export is ahead of this run.
    if (
      st.is_export_active ||
      run?.phase === "loading" ||
      run?.phase === "exporting"
    ) {
      continue;
    }

    if (Date.now() - start > RECOVERY_GRACE_MS) {
      throw new Error("Could not confirm the export operation on the server.");
    }
  }
  throw new Error("Timed out waiting for the export to finish.");
}

/** Every quant in the run folder's gguf/export.json, else the ones requested. */
export function decisionQuantizations(
  details: ExportOperationResponse["details"] | undefined,
  requested: string[],
): string[] {
  const reported = details?.quantizations;
  return Array.isArray(reported) && reported.length > 0
    ? reported.map(String)
    : requested.map((q) => q.toUpperCase());
}

/** quantIndex as a run moves it: one step per merged format, all at once for GGUF. */
function runQuantIndex(
  run: ExportRun,
  method: ExportMethod | null,
  quantTotal: number,
): number {
  if (method === "merged") return run.steps_done;
  return method === "gguf" && run.phase === "success" ? quantTotal : 0;
}

function runResult(
  run: ExportRun,
  summary: ExportRunSummary | null,
  ggufLabel?: (details: ExportOperationResponse["details"]) => string,
): NonNullable<ExportRuntimeState["result"]> {
  const outputs: { label: string; path: string }[] = [];
  let drafter: ExportDrafterInfo | null = null;
  run.outputs.forEach((details, i) => {
    const path = details?.output_path;
    drafter = exportDrafterFrom(details ?? undefined) ?? drafter;
    if (!path) return;
    outputs.push({
      label: ggufLabel
        ? ggufLabel(details ?? undefined)
        : (summary?.outputLabels?.[i] ?? ""),
      path,
    });
    if (summary?.npuQ4nx) {
      const sep = path.includes("\\") ? "\\" : "/";
      outputs.push({ label: "AMD NPU (Q4NX)", path: `${path}${sep}npu-q4nx` });
    }
  });
  return {
    outputPath: outputs[0]?.path ?? null,
    outputPaths: outputs,
    destination: summary?.destination ?? "local",
    drafter,
  };
}

// Keep the same scrollback depth as the backend ring buffer so the inline
// panel shows the full server-side history.
const MAX_LOG_LINES = 4000;

export type ExportPhase =
  | "idle"
  | "loading"
  | "exporting"
  | "success"
  | "error"
  | "canceled";

export type ExportDestination = "local" | "hub";

export interface ExportRunSummary {
  baseModelName: string;
  checkpointLabel: string | null;
  methodLabel: string;
  method: ExportMethod;
  quantLevels: string[];
  mergedFormats: string[];
  destination: ExportDestination;
  /** REAP expert pruning applied before the export, e.g. "25% of experts removed", else null. */
  reapLabel?: string | null;
  /** Set by runExport; the summary travels with the run so a reloaded page can show it. */
  isAdapter?: boolean;
  outputLabels?: string[];
  npuQ4nx?: boolean;
}

export interface RunExportParams {
  sourceMode: "checkpoint" | "model";
  checkpointPath: string | null;
  source: string;
  modelSource: "hf" | "local";
  trustRemoteCode: boolean;
  approvedRemoteCodeFingerprint?: string | null;
  loadToken?: string | null;
  exportMethod: ExportMethod;
  isAdapter: boolean;
  quantLevels: string[];
  useImatrix?: boolean;
  imatrixPath?: string;
  npuQ4nx?: boolean;
  mergedSelections?: {
    formatType: string;
    compressedMethod: string | null;
    label: string;
  }[];
  loraGguf?: boolean;
  adapterFormat?: "mlx" | "peft";
  loraGgufOuttype?: string;
  saveDirectory: string;
  destination: ExportDestination;
  repoId?: string;
  token?: string;
  privateRepo: boolean;
  baseModelId?: string | null;
  installMissingDependencies?: boolean;
  /** Prune MoE experts with REAP before exporting; loads the model in 16-bit. Off when null. */
  reap?: ReapOptions | null;
  /** Decision model (Clef / Laya): labels the run folder's gguf/ output with the quants it holds. */
  decisionOutputLabel?: (quantizations: string[]) => string;
  summary: ExportRunSummary;
}

interface ExportRuntimeState {
  phase: ExportPhase;
  isExporting: boolean;
  /** True while this store's runExport drives the run (not a reload-recovered one). */
  ownsRun: boolean;
  method: ExportMethod | null;
  summary: ExportRunSummary | null;
  quantTotal: number;
  quantIndex: number;
  stage: string | null;
  logLines: ExportLogEntry[];
  /** Lines trimmed off the head of `logLines` this run, so `logBase + i` is a stable row key. */
  logBase: number;
  lastSeq: number | null;
  connected: boolean;
  /** POST response lost to a tunnel timeout; settling via /api/export/status. */
  reconnecting: boolean;
  startedAt: number | null;
  /** `outputPath` is kept for back-compat; `outputPaths` has one entry per folder. */
  result: {
    outputPath: string | null;
    outputPaths: { label: string; path: string }[];
    destination: ExportDestination;
    /** Set when the export carried a trained drafter (MTP head or EAGLE-3). */
    drafter?: ExportDrafterInfo | null;
  } | null;
  error: string | null;
  cancelRequested: boolean;
  opId: string | null;
  hasHydrated: boolean;
  backendActive: boolean;
  runId: number;
}

interface ExportRuntimeActions {
  runExport: (params: RunExportParams) => Promise<void>;
  requestCancel: () => Promise<void>;
  appendLog: (entry: ExportLogEntry, seq?: number) => void;
  appendLogBatch: (items: ExportLogStreamItem[]) => void;
  appendLogs: (entries: ExportLogPollEntry[]) => void;
  setConnected: (value: boolean) => void;
  applyBackendStatus: (status: ExportStatus) => void;
  reset: () => void;
}

export type ExportRuntimeStore = ExportRuntimeState & ExportRuntimeActions;

export interface ExportLogStreamItem {
  entry: ExportLogEntry;
  seq?: number;
}

function applyStreamItems(
  state: ExportRuntimeState,
  items: readonly ExportLogStreamItem[],
): Partial<ExportRuntimeState> | null {
  let lastSeq = state.lastSeq;
  let stage = state.stage;
  const fresh: ExportLogEntry[] = [];
  for (const { entry, seq } of items) {
    if (typeof seq === "number" && lastSeq !== null && seq <= lastSeq) {
      continue;
    }
    fresh.push(entry);
    if (typeof seq === "number") lastSeq = seq;
    if (entry.stream === "status") stage = entry.line;
  }
  if (fresh.length === 0) return null;
  return { ...trimLogLines(state, fresh), lastSeq, stage };
}

function trimLogLines(
  state: ExportRuntimeState,
  fresh: ExportLogEntry[],
): Pick<ExportRuntimeState, "logLines" | "logBase"> {
  const merged = state.logLines.concat(fresh);
  const drop = Math.max(0, merged.length - MAX_LOG_LINES);
  return {
    logLines: drop > 0 ? merged.slice(drop) : merged,
    logBase: state.logBase + drop,
  };
}

const initialState: ExportRuntimeState = {
  phase: "idle",
  isExporting: false,
  ownsRun: false,
  method: null,
  summary: null,
  quantTotal: 1,
  quantIndex: 0,
  stage: null,
  logLines: [],
  logBase: 0,
  lastSeq: null,
  connected: false,
  reconnecting: false,
  startedAt: null,
  result: null,
  error: null,
  cancelRequested: false,
  opId: null,
  hasHydrated: false,
  backendActive: false,
  runId: 0,
};

export const useExportRuntimeStore = create<ExportRuntimeStore>()((set, get) => ({
  ...initialState,

  setConnected: (value) => set({ connected: value }),

  // SSE and the poll fallback both feed logs, so dedupe by seq.
  appendLog: (entry, seq) =>
    set((state) => applyStreamItems(state, [{ entry, seq }]) ?? state),

  appendLogBatch: (items) =>
    set((state) => applyStreamItems(state, items) ?? state),

  appendLogs: (entries) =>
    set((state) => {
      const fresh =
        state.lastSeq === null
          ? entries
          : entries.filter((e) => e.seq > (state.lastSeq as number));
      if (fresh.length === 0) return state;

      const trimmed = trimLogLines(
        state,
        fresh.map((e) => ({ stream: e.stream, line: e.line, ts: e.ts })),
      );

      let stage = state.stage;
      for (const e of fresh) {
        if (e.stream === "status") stage = e.line;
      }
      return {
        ...trimmed,
        lastSeq: fresh[fresh.length - 1].seq,
        stage,
      };
    }),

  applyBackendStatus: (status) =>
    set((state) => {
      const base = { hasHydrated: true, backendActive: status.is_export_active };
      const run = status.run ?? null;
      const runPhase =
        run?.phase === "loading" || run?.phase === "exporting" ? run.phase : null;
      if (run && runPhase && state.ownsRun) {
        // The POST settles this store's own run; status only moves it along.
        const quantIndex = runQuantIndex(run, state.method, state.quantTotal);
        if (
          run.id === state.opId &&
          state.isExporting &&
          (state.phase !== runPhase || state.quantIndex !== quantIndex)
        ) {
          return { ...base, phase: runPhase, quantIndex };
        }
      }
      // Follow a run started before this store existed (reload or another tab).
      if (run && runPhase && !state.ownsRun) {
        const summary = (run.summary as ExportRunSummary | null) ?? null;
        const method = summary?.method ?? null;
        const quantTotal =
          method === "gguf"
            ? Math.max(1, summary?.quantLevels?.length ?? 1)
            : run.steps_total;
        return {
          ...base,
          isExporting: true,
          opId: run.id,
          phase: runPhase,
          method,
          summary,
          quantTotal,
          quantIndex: runQuantIndex(run, method, quantTotal),
          startedAt:
            state.isExporting && state.startedAt ? state.startedAt : Date.now(),
        };
      }
      if (status.is_export_active && !state.isExporting && !state.ownsRun) {
        return {
          ...base,
          isExporting: true,
          opId: null,
          phase: "exporting" as const,
          startedAt: state.startedAt ?? Date.now(),
        };
      }
      if (!status.is_export_active && state.isExporting && !state.ownsRun) {
        if (run !== null && run.id === state.opId) {
          if (run.phase === "success") {
            return {
              ...base,
              isExporting: false,
              phase: "success" as const,
              quantIndex: runQuantIndex(run, state.method, state.quantTotal),
              result: runResult(run, state.summary),
            };
          }
          if (run.phase === "cancelled") {
            return { ...base, isExporting: false, phase: "canceled" as const };
          }
          return {
            ...base,
            isExporting: false,
            phase: "error" as const,
            error: run.error ?? "Export failed",
          };
        }
        // A standalone load_checkpoint must never settle as a finished export.
        const wasExport =
          !!status.last_op_kind && status.last_op_kind !== "load_checkpoint";
        if (status.last_op_status === "error") {
          return {
            ...base,
            isExporting: false,
            phase: "error" as const,
            error: status.last_op_error ?? "Export failed",
          };
        }
        if (status.last_op_status === "cancelled") {
          return { ...base, isExporting: false, phase: "canceled" as const };
        }
        if (status.last_op_status === "success" && wasExport) {
          return {
            ...base,
            isExporting: false,
            phase: "success" as const,
            result: {
              outputPath: status.last_op_output_path ?? null,
              outputPaths: status.last_op_output_path
                ? [{ label: "", path: status.last_op_output_path }]
                : [],
              destination: state.result?.destination ?? "local",
            },
          };
        }
        return { ...base, isExporting: false, phase: "idle" as const };
      }
      // The same object makes zustand skip notifying, so an idle poll re-renders nothing.
      if (state.hasHydrated && state.backendActive === base.backendActive) {
        return state;
      }
      return base;
    }),

  reset: () =>
    set((state) => ({
      ...initialState,
      hasHydrated: state.hasHydrated,
      backendActive: state.backendActive,
      runId: state.runId,
    })),

  requestCancel: async () => {
    if (!get().isExporting) return;
    set({ cancelRequested: true });
    try {
      // A run attached from another tab has no id of ours: stop whatever is running.
      await cancelExport(get().ownsRun ? get().opId : null);
    } catch {
      // The in-flight POST still rejects when the worker dies, giving the canceled phase.
    }
  },

  runExport: async (params) => {
    const runId = get().runId + 1;
    const quantTotal =
      params.exportMethod === "gguf"
        ? Math.max(1, params.quantLevels.length)
        : params.exportMethod === "merged"
          ? Math.max(1, params.mergedSelections?.length ?? 1)
          : 1;
    const pushToHub = params.destination === "hub";
    const selections =
      params.exportMethod !== "merged"
        ? []
        : params.mergedSelections && params.mergedSelections.length > 0
          ? params.mergedSelections
          : [{ formatType: "16-bit (FP16)", compressedMethod: null, label: "16-bit" }];
    const summary: ExportRunSummary = {
      ...params.summary,
      isAdapter: params.isAdapter,
      outputLabels:
        params.exportMethod === "merged"
          ? selections.map((sel) => sel.label)
          : params.exportMethod === "gguf"
            ? ["GGUF"]
            : [params.loraGguf ? "GGUF LoRA adapter" : "LoRA adapter"],
      npuQ4nx: params.exportMethod === "gguf" && Boolean(params.npuQ4nx),
    };
    // The cancel target: the server runs every step of the run under this id.
    const opId = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;

    set({
      runId,
      isExporting: true,
      ownsRun: true,
      phase: "loading",
      method: params.exportMethod,
      summary,
      quantTotal,
      quantIndex: 0,
      stage: null,
      logLines: [],
      logBase: 0,
      lastSeq: null,
      connected: false,
      reconnecting: false,
      startedAt: Date.now(),
      result: null,
      error: null,
      cancelRequested: false,
      opId,
    });

    const isCurrent = () => get().runId === runId;
    const decisionOutputLabel =
      params.exportMethod === "gguf" ? params.decisionOutputLabel : undefined;

    try {
      let load: LoadCheckpointParams;
      if (params.sourceMode === "checkpoint") {
        if (!params.checkpointPath) {
          throw new Error("No checkpoint selected");
        }
        load = {
          checkpoint_path: params.checkpointPath,
          trust_remote_code: params.trustRemoteCode,
          approved_remote_code_fingerprint:
            params.approvedRemoteCodeFingerprint ?? null,
          hf_token: params.loadToken ?? null,
          // REAP scores and slices 16-bit expert weights.
          ...(params.reap ? { load_in_4bit: false } : {}),
        };
      } else {
        load = {
          checkpoint_path: params.source,
          load_in_4bit: false,
          trust_remote_code:
            params.modelSource === "hf" ? params.trustRemoteCode : true,
          approved_remote_code_fingerprint:
            params.approvedRemoteCodeFingerprint ?? null,
          hf_token: params.loadToken ?? null,
        };
      }

      const request = {
        op_id: opId,
        load,
        merged: selections.map((sel) => ({
          save_directory: params.saveDirectory,
          format_type: sel.formatType,
          compressed_method: sel.compressedMethod,
          push_to_hub: pushToHub,
          repo_id: params.repoId,
          hf_token: params.token,
          private: params.privateRepo,
          install_missing_dependencies: Boolean(
            params.installMissingDependencies,
          ),
          reap: params.reap ?? null,
        })),
        // Send the whole quant list in ONE call: the model is merged once and every GGUF comes
        // from that single merge (unsloth save_to_gguf loops internally).
        gguf:
          params.exportMethod === "gguf"
            ? {
                save_directory: params.saveDirectory,
                quantization_method: params.quantLevels,
                push_to_hub: pushToHub,
                repo_id: params.repoId,
                // Fall back to the load token; both are the same HF token.
                hf_token: params.token ?? params.loadToken ?? null,
                imatrix: params.useImatrix,
                imatrix_path: params.useImatrix
                  ? params.imatrixPath?.trim() || null
                  : null,
                private: params.privateRepo,
                npu_q4nx: params.npuQ4nx,
                reap: params.reap ?? null,
              }
            : null,
        lora:
          params.exportMethod === "lora"
            ? {
                save_directory: params.saveDirectory,
                push_to_hub: pushToHub,
                repo_id: params.repoId,
                // Fall back to the load token; both are the same HF token.
                hf_token: params.token ?? params.loadToken ?? null,
                private: params.privateRepo,
                gguf: params.loraGguf ?? false,
                gguf_outtype: params.loraGgufOuttype ?? "q8_0",
                adapter_format: params.adapterFormat,
              }
            : null,
        summary,
      };

      let run: ExportRun;
      try {
        run = await startExportRun(request);
      } catch (err) {
        // Survive a Cloudflare 524 by settling a recoverable failure through status polls.
        if (!isRecoverableTransportError(err)) throw err;
        set({ reconnecting: true });
        try {
          run = await recoverViaStatus(opId, isCurrent);
        } finally {
          if (isCurrent()) set({ reconnecting: false });
        }
      }
      if (!isCurrent()) return;

      set({
        phase: "success",
        isExporting: false,
        reconnecting: false,
        quantIndex: runQuantIndex(run, params.exportMethod, quantTotal),
        result: runResult(
          run,
          summary,
          decisionOutputLabel &&
            ((details) =>
              decisionOutputLabel(
                decisionQuantizations(details, params.quantLevels),
              )),
        ),
      });
    } catch (err) {
      if (!isCurrent()) return;
      if (get().cancelRequested || err instanceof ExportCanceledError) {
        set({
          phase: "canceled",
          isExporting: false,
          reconnecting: false,
          error: null,
        });
      } else {
        set({
          phase: "error",
          isExporting: false,
          reconnecting: false,
          error: err instanceof Error ? err.message : "Export failed",
        });
      }
    } finally {
      // The server frees the worker; only the run that still owns the store releases ownership.
      if (isCurrent()) {
        set({ ownsRun: false });
      }
    }
  },
}));

/** No byte-level signal exists, so progress is phase plus completed-quant based. */
export function selectExportProgressPercent(state: ExportRuntimeStore): number {
  const total = Math.max(1, state.quantTotal);
  const exportBand = () => {
    const done = Math.min(Math.max(state.quantIndex, 0), total);
    return Math.round(15 + (done / total) * 72);
  };
  switch (state.phase) {
    case "idle":
      return 0;
    case "loading":
      return 8;
    case "exporting":
      return exportBand();
    case "success":
      return 100;
    case "error":
    case "canceled":
      // Freeze near where it stopped so the bar does not snap back to 0.
      return Math.max(8, exportBand());
    default:
      return 0;
  }
}

export function isExportPanelActive(state: ExportRuntimeStore): boolean {
  return state.isExporting || state.phase !== "idle";
}
