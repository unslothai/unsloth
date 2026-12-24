// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { RunParallelInfo } from "./parallel";

export type TrainingPhase =
  | "idle"
  | "downloading_model"
  | "downloading_dataset"
  | "loading_model"
  | "loading_dataset"
  | "configuring"
  | "training"
  // Steps done, worker still saving. Non-terminal: 100% is not success.
  | "finalizing"
  // SFT saved; training the speculative-decoding drafter. Non-terminal.
  | "training_drafter"
  | "completed"
  | "error"
  | "stopped";

interface DrafterProgress {
  state: "generating" | "training" | "done" | "failed";
  completed_prompts?: number;
  total_prompts?: number;
  step: number | null;
  total_steps: number | null;
}

export interface TrainingStatusResponse {
  job_id: string;
  start_request_id?: string | null;
  start_request_state?: "pending" | "accepted" | "rejected" | null;
  phase: TrainingPhase;
  is_training_running: boolean;
  eval_enabled: boolean;
  message: string;
  error: string | null;
  warnings?: string[];
  /** Multi-GPU layout of the run; null for legacy and single-process runs. */
  parallel?: unknown;
  details?: {
    epoch?: number;
    step?: number;
    total_steps?: number;
    loss?: number;
    learning_rate?: number;
    // null = explicit clear (run stopped without saving); absent = unchanged.
    output_dir?: string | null;
    drafter?: DrafterProgress | null;
    model_download_repo_id?: string | null;
  } | null;
  metric_history?: {
    steps?: number[];
    loss?: number[];
    lr?: number[];
    grad_norm?: number[];
    grad_norm_steps?: number[];
    eval_loss?: number[];
    eval_steps?: number[];
    /** rl_method runs: RlMetricPoint rows; `objective` runs: rows keyed as TRL logs them. */
    rl?: ({ step: number } & Record<string, unknown>)[];
  } | null;
}

export interface RlMetrics {
  reward?: number;
  reward_std?: number;
  kl?: number;
  completion_length?: number;
  clipped_ratio?: number;
  rewards?: Record<string, number>;
  /** Held-out evaluation (GRPO with eval_steps): the same numbers on the eval prompts. */
  eval_reward?: number;
  eval_reward_std?: number;
  eval_kl?: number;
  eval_completion_length?: number;
  eval_rewards?: Record<string, number>;
  /** DPO / ORPO / KTO: implicit rewards of the chosen and rejected responses. */
  chosen_reward?: number;
  rejected_reward?: number;
  reward_margin?: number;
  /** Share of pairs whose chosen reward beats the rejected one (DPO, ORPO). */
  reward_accuracy?: number;
  log_odds_ratio?: number;
  nll_loss?: number;
}

export interface RlMetricPoint extends RlMetrics {
  step: number;
}

export interface TrainingMetricsResponse {
  job_id: string;
  loss_history: number[];
  lr_history: number[];
  step_history: number[];
  grad_norm_history: number[];
  grad_norm_step_history: number[];
  current_loss: number | null;
  current_lr: number | null;
  current_step: number | null;
}

export interface TrainingProgressPayload {
  job_id: string;
  step: number;
  total_steps: number;
  loss: number | null;
  learning_rate: number | null;
  progress_percent: number;
  epoch: number | null;
  elapsed_seconds: number | null;
  eta_seconds: number | null;
  session_start_step?: number | null;
  grad_norm: number | null;
  num_tokens: number | null;
  eval_loss: number | null;
  /** rl_method runs: GRPO / DPO / ORPO / KTO numbers under Studio's names. */
  rl_metrics?: RlMetrics | null;
  /** `objective` runs: the same wire field, keyed as TRL logs it (rewards/margins, completions/mean_length, ...). */
  trl_metrics?: Record<string, number> | null;
}

export interface TrainingSeriesPoint {
  step: number;
  value: number;
}

/** One logged step of an `objective` run, keyed as TRL logs it. */
export interface TrlMetricPoint {
  step: number;
  values: Record<string, number>;
}

export interface TrainingRuntimeState {
  jobId: string | null;
  phase: TrainingPhase;
  isTrainingRunning: boolean;
  evalEnabled: boolean;
  message: string;
  error: string | null;
  warnings: string[];
  parallel: RunParallelInfo | null;
  isHydrating: boolean;
  hasHydrated: boolean;
  isStarting: boolean;
  startRequestId: string | null;
  startError: string | null;
  startModelName: string | null;
  drafterProgress: DrafterProgress | null;
  modelDownloadRepoId: string | null;
  startDatasetName: string | null;
  startHfToken: string | null;
  startProjectName: string | null;
  startFromResume: boolean;
  sseConnected: boolean;
  firstStepReceived: boolean;
  lastEventId: number | null;
  currentStep: number;
  totalSteps: number;
  currentEpoch: number;
  // null while the latest reported loss is non-finite
  currentLoss: number | null;
  currentLearningRate: number;
  progressPercent: number;
  elapsedSeconds: number | null;
  etaSeconds: number | null;
  sessionStartStep: number;
  currentGradNorm: number | null;
  currentNumTokens: number | null;
  outputDir: string | null;
  lossHistory: TrainingSeriesPoint[];
  lrHistory: TrainingSeriesPoint[];
  gradNormHistory: TrainingSeriesPoint[];
  evalLossHistory: TrainingSeriesPoint[];
  /** rl_method runs. */
  rlHistory: RlMetricPoint[];
  /** `objective` runs. */
  trlMetricHistory: TrlMetricPoint[];
  resetGeneration: number;
  stopRequested: boolean;
  configureRequest: number;
  selectedHistoryRunId: string | null;
  currentRunViewActive: boolean;
}

export interface TrainingRuntimeActions {
  setStopRequested: (value: boolean) => void;
  setHydrating: (value: boolean) => void;
  setHasHydrated: (value: boolean) => void;
  tryBeginStarting: (startRequestId: string) => boolean;
  setStarting: (value: boolean) => void;
  setStartError: (value: string | null) => void;
  setStartResources: (
    modelName: string | null,
    datasetName: string | null,
    fromResume?: boolean,
    projectName?: string | null,
    hfToken?: string | null,
  ) => void;
  setSseConnected: (value: boolean) => void;
  setLastEventId: (value: number | null) => void;
  resetRuntime: () => void;
  applyStatus: (payload: TrainingStatusResponse) => void;
  applyMetrics: (payload: TrainingMetricsResponse) => void;
  applyProgress: (payload: TrainingProgressPayload, eventId?: number) => void;
  setStartPending: (
    jobId: string | null,
    message: string,
    startRequestId?: string | null,
  ) => void;
  setRuntimeError: (message: string) => void;
  setSelectedHistoryRunId: (id: string | null) => void;
  setCurrentRunViewActive: (value: boolean) => void;
}

export type TrainingRuntimeStore = TrainingRuntimeState &
  TrainingRuntimeActions;

export interface TrainingViewData {
  drafterProgress?: DrafterProgress | null;
  phase: TrainingPhase;
  currentStep: number;
  totalSteps: number;
  currentLoss: number | null;
  currentLearningRate: number | null;
  currentGradNorm: number | null;
  currentEpoch: number | null;
  currentNumTokens: number | null;
  outputDir: string | null;
  // A newer run reused this output_dir (resume), so its on-disk contents differ.
  resumedLater?: boolean;
  // False once a past run's output folder is gone. Unset for the live run.
  artifactsAvailable?: boolean;
  progressPercent: number;
  elapsedSeconds: number | null;
  etaSeconds: number | null;
  sessionStartStep?: number;
  evalEnabled: boolean;
  message: string;
  error: string | null;
  warnings: string[];
  isTrainingRunning: boolean;
  parallel?: RunParallelInfo | null;

  modelName: string;
  projectName: string | null;
  trainingMethod: string;
  isDecision?: boolean;

  lossHistory: TrainingSeriesPoint[];
  lrHistory: TrainingSeriesPoint[];
  gradNormHistory: TrainingSeriesPoint[];
  evalLossHistory: TrainingSeriesPoint[];
}
