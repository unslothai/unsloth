// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { RlMetricPoint, TrlMetrics } from "./runtime";

export interface TrainingRunSummary {
  id: string;
  status: "running" | "completed" | "stopped" | "error";
  model_name: string;
  project_name: string | null;
  dataset_name: string;
  display_name: string | null;
  started_at: string;
  ended_at: string | null;
  total_steps: number | null;
  final_step: number | null;
  final_loss: number | null;
  output_dir: string | null;
  can_resume: boolean;
  resume_blocked_reason?: string | null;
  resumed_later: boolean;
  artifacts_available?: boolean;
  has_preview_model: boolean;
  preview_ref: string | null;
  preview_sig: string | null;
  duration_seconds: number | null;
  error_message: string | null;
  loss_sparkline: number[] | null;
}

export interface TrainingRunListResponse {
  runs: TrainingRunSummary[];
  total: number;
}

export interface TrainingRunMetrics {
  step_history: number[];
  loss_history: number[];
  loss_step_history: number[];
  lr_history: number[];
  lr_step_history: number[];
  grad_norm_history: number[];
  grad_norm_step_history: number[];
  eval_loss_history: number[];
  eval_step_history: number[];
  final_epoch: number | null;
  final_num_tokens: number | null;
  /** RL runs only; absent from older backends. An `objective` run's points keep TRL's log keys. */
  rl_history?: (RlMetricPoint | ({ step: number } & TrlMetrics))[];
}

export interface TrainingRunDetailResponse {
  run: TrainingRunSummary;
  config: Record<string, unknown>;
  metrics: TrainingRunMetrics;
}

export interface TrainingRunDeleteResponse {
  status: string;
  message: string;
  artifacts_deleted: boolean;
  artifacts_kept_reason: "shared_output_dir" | "purge_failed" | null;
}
