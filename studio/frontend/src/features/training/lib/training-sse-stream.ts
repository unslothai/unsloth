// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { takeSseFrame } from "../../../lib/sse-framing.ts";
import type {
  RlMetricPoint,
  RlMetrics,
  TrainingProgressPayload,
  TrlMetricPoint,
  TrlMetrics,
} from "../types/runtime";

export type TrainingProgressEventName =
  "progress" | "heartbeat" | "complete" | "error";

export interface ParsedTrainingProgressEvent {
  event: TrainingProgressEventName;
  payload: TrainingProgressPayload;
  id: number | null;
}

const SSE_LINE_SEPARATOR = /\r?\n/;
const TRAINING_PROGRESS_EVENT_NAMES: ReadonlySet<string> = new Set([
  "progress",
  "heartbeat",
  "complete",
  "error",
]);
const NULLABLE_NUMERIC_FIELDS = [
  "loss",
  "learning_rate",
  "epoch",
  "elapsed_seconds",
  "eta_seconds",
  "session_start_step",
  "grad_norm",
  "num_tokens",
  "eval_loss",
] as const;

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isTrainingProgressEventName(
  value: string,
): value is TrainingProgressEventName {
  return TRAINING_PROGRESS_EVENT_NAMES.has(value);
}

function isNullableFiniteNumber(value: unknown): boolean {
  return value === undefined || value === null || isFiniteNumber(value);
}

function normalizeNullableFiniteNumber(value: unknown): number | null {
  return isFiniteNumber(value) ? value : null;
}

/** Whether a metrics record holds TRL's own log keys (an `objective` run), which always include some
 * "group/name" ones; `rl_method` runs send renamed keys and nest their per-reward means. */
export function isTrlRecord(value: unknown): value is Record<string, unknown> {
  return (
    typeof value === "object" &&
    value !== null &&
    Object.keys(value).some((key) => key.includes("/"))
  );
}

function parseTrlMetrics(value: Record<string, unknown>): TrlMetrics | null {
  const out: TrlMetrics = {};
  for (const [key, metric] of Object.entries(value)) {
    if (isFiniteNumber(metric)) {
      out[key] = metric;
    } else if (metric === null && /^rewards\/.+\/mean$/.test(key)) {
      // A reward that scored nothing this step.
      out[key] = null;
    }
  }
  return Object.keys(out).length > 0 ? out : null;
}

function parseTrainingProgressPayload(
  value: unknown,
): TrainingProgressPayload | null {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return null;
  }

  const payload = value as Record<string, unknown>;
  if (
    typeof payload.job_id !== "string" ||
    payload.job_id.trim().length === 0 ||
    !isFiniteNumber(payload.step) ||
    !isFiniteNumber(payload.total_steps) ||
    !isFiniteNumber(payload.progress_percent)
  ) {
    return null;
  }

  if (
    !NULLABLE_NUMERIC_FIELDS.every((field) =>
      isNullableFiniteNumber(payload[field]),
    )
  ) {
    return null;
  }

  return {
    job_id: payload.job_id,
    step: payload.step,
    total_steps: payload.total_steps,
    loss: normalizeNullableFiniteNumber(payload.loss),
    learning_rate: normalizeNullableFiniteNumber(payload.learning_rate),
    progress_percent: payload.progress_percent,
    epoch: normalizeNullableFiniteNumber(payload.epoch),
    elapsed_seconds: normalizeNullableFiniteNumber(payload.elapsed_seconds),
    eta_seconds: normalizeNullableFiniteNumber(payload.eta_seconds),
    session_start_step: normalizeNullableFiniteNumber(
      payload.session_start_step,
    ),
    grad_norm: normalizeNullableFiniteNumber(payload.grad_norm),
    num_tokens: normalizeNullableFiniteNumber(payload.num_tokens),
    eval_loss: normalizeNullableFiniteNumber(payload.eval_loss),
    rl_metrics: isTrlRecord(payload.rl_metrics)
      ? parseTrlMetrics(payload.rl_metrics)
      : parseRlMetrics(payload.rl_metrics),
  };
}

/** Keeps the finite numbers of a GRPO or DPO / ORPO / KTO metrics record; null when there are none. */
export function parseRlMetrics(value: unknown): RlMetrics | null {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return null;
  }
  const raw = value as Record<string, unknown>;
  const out: RlMetrics = {};
  for (const key of [
    "reward",
    "reward_std",
    "kl",
    "completion_length",
    "clipped_ratio",
    "eval_reward",
    "eval_reward_std",
    "eval_kl",
    "eval_completion_length",
    "chosen_reward",
    "rejected_reward",
    "reward_margin",
    "reward_accuracy",
    "log_odds_ratio",
    "nll_loss",
  ] as const) {
    if (isFiniteNumber(raw[key])) {
      out[key] = raw[key];
    }
  }
  for (const key of ["rewards", "eval_rewards"] as const) {
    const rewards = finiteRewardMeans(raw[key]);
    if (rewards) {
      out[key] = rewards;
    }
  }
  return Object.keys(out).length > 0 ? out : null;
}

/** The finite per-reward means of a `rewards` / `eval_rewards` record; null when there are none. */
function finiteRewardMeans(group: unknown): Record<string, number> | null {
  if (typeof group !== "object" || group === null) {
    return null;
  }
  const rewards: Record<string, number> = {};
  for (const [name, mean] of Object.entries(group)) {
    if (isFiniteNumber(mean)) {
      rewards[name] = mean;
    }
  }
  return Object.keys(rewards).length > 0 ? rewards : null;
}

/** The `objective` run points of an RL history (`metric_history.rl` or `metrics.rl_history`), by step. */
export function parseTrlHistory(value: unknown): TrlMetricPoint[] {
  if (!Array.isArray(value)) {
    return [];
  }
  const points: TrlMetricPoint[] = [];
  for (const item of value) {
    if (!isTrlRecord(item)) {
      continue;
    }
    const { step, ...rest } = item;
    const values = parseTrlMetrics(rest);
    if (values && isFiniteNumber(step) && step > 0) {
      points.push({ step, values });
    }
  }
  return points.sort((a, b) => a.step - b.step);
}

/** A finished run's persisted GRPO history (`metrics.rl_history`): points with a positive step and metrics, by step. */
export function parseRlHistory(value: unknown): RlMetricPoint[] {
  if (!Array.isArray(value)) {
    return [];
  }
  const byStep = new Map<number, RlMetricPoint>();
  for (const item of value) {
    if (isTrlRecord(item)) {
      continue;
    }
    const step =
      typeof item === "object" && item !== null
        ? (item as { step?: unknown }).step
        : undefined;
    const metrics =
      isFiniteNumber(step) && step > 0 ? parseRlMetrics(item) : null;
    if (metrics && isFiniteNumber(step)) {
      byStep.set(step, { step, ...metrics });
    }
  }
  return [...byStep.values()].sort((a, b) => a.step - b.step);
}

function parseTrainingProgressData(
  dataLines: string[],
): TrainingProgressPayload | null {
  try {
    return parseTrainingProgressPayload(JSON.parse(dataLines.join("\n")));
  } catch {
    return null;
  }
}

interface TrainingSseFields {
  eventName: TrainingProgressEventName;
  id: number | null;
  dataLines: string[];
}

function applyTrainingSseLine(fields: TrainingSseFields, line: string): void {
  if (!line) {
    return;
  }
  if (line.startsWith("event:")) {
    const value = line.slice(6).trim();
    if (isTrainingProgressEventName(value)) {
      fields.eventName = value;
    }
    return;
  }
  if (line.startsWith("id:")) {
    const value = Number(line.slice(3).trim());
    fields.id = Number.isFinite(value) ? value : null;
    return;
  }
  if (line.startsWith("data:")) {
    fields.dataLines.push(line.slice(5).trimStart());
  }
}

function parseTrainingProgressEvent(
  rawEvent: string,
): ParsedTrainingProgressEvent | null {
  const lines = rawEvent.split(SSE_LINE_SEPARATOR);
  const fields: TrainingSseFields = {
    eventName: "progress",
    id: null,
    dataLines: [],
  };

  for (const line of lines) {
    applyTrainingSseLine(fields, line);
  }

  if (fields.dataLines.length === 0) {
    return null;
  }

  const payload = parseTrainingProgressData(fields.dataLines);
  if (!payload) {
    return null;
  }
  return { event: fields.eventName, payload, id: fields.id };
}

export async function consumeTrainingProgressStream(options: {
  body: ReadableStream<Uint8Array>;
  signal: AbortSignal;
  onEvent: (event: ParsedTrainingProgressEvent) => void;
}): Promise<void> {
  const reader = options.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  try {
    while (!options.signal.aborted) {
      const { value, done } = await reader.read();
      if (done || options.signal.aborted) {
        break;
      }

      buffer += decoder.decode(value, { stream: true });
      let frame = takeSseFrame(buffer);
      while (frame && !options.signal.aborted) {
        const rawEvent = frame.event;
        buffer = frame.remainder;

        if (!rawEvent.startsWith("retry:")) {
          const event = parseTrainingProgressEvent(rawEvent);
          if (event) {
            options.onEvent(event);
          }
        }

        frame = takeSseFrame(buffer);
      }
    }
  } finally {
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}
