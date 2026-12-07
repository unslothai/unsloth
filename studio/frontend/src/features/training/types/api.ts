// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ParallelModeChoice } from "./parallel";
import type { ModelInventoryFormat } from "@/features/hub";
import type {
  FullFinetuningPrecision,
  GgufInt8Base,
  LoraBasePrecision,
  QatScheme,
  S3Config,
} from "@/types/training";

export interface TrainingStartRequest {
  model_name: string;
  actual_model_repo_id?: string | null;
  project_name: string | null;
  training_type: string;
  hf_token: string | null;
  model_known_cached?: boolean;
  model_local_path?: string | null;
  model_format?: ModelInventoryFormat | null;
  model_snapshot_path?: string | null;
  load_in_4bit: boolean;
  max_seq_length: number;
  vision_image_size?: number | null;
  /** Only enable for repos you trust. */
  trust_remote_code?: boolean;
  /** sha256 fingerprint pinning user approval of this exact custom-code version. */
  approved_remote_code_fingerprint?: string | null;
  hf_dataset: string | null;
  dataset_known_cached?: boolean;
  dataset_local_path?: string | null;
  dataset_snapshot_path?: string | null;
  subset: string | null;
  train_split: string | null;
  eval_split: string | null;
  dataset_streaming: boolean;
  dataset_slice_start: number | null;
  dataset_slice_end: number | null;
  local_datasets: string[];
  local_eval_datasets: string[];
  s3_config?: S3Config | null;
  format_type: string;
  custom_format_mapping?: Record<string, unknown> | null;
  num_epochs: number;
  learning_rate: string;
  /** If omitted, the backend uses lr/10. */
  embedding_learning_rate?: number | null;
  batch_size: number;
  gradient_accumulation_steps: number;
  warmup_steps: number | null;
  warmup_ratio: number | null;
  max_steps: number | null;
  save_steps: number;
  save_total_limit?: number;
  eval_steps: number;
  early_stopping_patience?: number;
  weight_decay: number;
  max_grad_norm?: number | null;
  max_grad_value?: number | null;
  random_seed: number;
  packing: boolean;
  optim: string;
  lr_scheduler_type: string;
  use_lora: boolean;
  lora_r: number;
  lora_alpha: number;
  lora_dropout: number;
  target_modules: string[];
  gradient_checkpointing: string;
  offload_layers: number | "auto";
  offload_vram_gb: number | null;
  offload_vram_gb_per_device: (number | null)[] | null;
  /** Multi-GPU hosts only; absent = the backend's legacy single / layer-split choice. */
  parallel_mode?: ParallelModeChoice;
  parallel_spec?: string;
  gpu_ids?: number[];
  prefetch_depth: number | "auto";
  gguf_int8_base: GgufInt8Base;
  lora_base_precision: LoraBasePrecision;
  qat_scheme: Exclude<QatScheme, "none"> | null;
  full_finetuning_precision: FullFinetuningPrecision;
  offload_optimizer_state: boolean;
  async_checkpoint: boolean;
  use_rslora: boolean;
  use_loftq: boolean;
  use_dora: boolean;
  train_on_completions: boolean;
  finetune_vision_layers: boolean;
  finetune_language_layers: boolean;
  finetune_attention_modules: boolean;
  finetune_mlp_modules: boolean;
  is_dataset_image: boolean;
  is_dataset_audio: boolean;
  is_embedding: boolean;
  is_decision: boolean;
  model_subfolder: string | null;
  enable_wandb: boolean;
  wandb_token: string | null;
  wandb_project: string | null;
  enable_tensorboard: boolean;
  tensorboard_dir: string | null;
  resume_from_checkpoint?: string | null;
  /** Omitted unless the user turned drafter training on (requests stay byte-identical otherwise). */
  drafter?: DrafterTrainingRequest;
}

export interface DrafterTrainingRequest {
  enabled: boolean;
  strategy: "auto" | "mtp" | "eagle3";
  data_source: "dataset" | "regenerate";
  max_examples: number;
  epochs: number;
  learning_rate: number | null;
  draft_steps: number;
}

/** GET /api/train/drafter-capability: which drafter this model can train, and where it runs. */
export interface DrafterCapability {
  model_name: string;
  has_native_mtp: boolean;
  strategy: "mtp" | "eagle3" | null;
  supported: boolean;
  reason: string | null;
  vllm: boolean;
  llama_cpp: boolean;
  /** The probe could not run (timeout, crash): retried, never a refusal. */
  inconclusive?: boolean;
}

export interface TrainingStartResponse {
  job_id: string;
  status: "pending" | "queued" | "error";
  message: string;
  error: string | null;
  error_code?: string | null;
}

export interface TrainingStartRequestStatusResponse {
  start_request_id: string;
  job_id: string;
  state: "pending" | "accepted" | "rejected";
  message: string;
  error: string | null;
  error_code?: string | null;
}

/** A training start saved to run at a chosen wall-clock time. */
export type TrainingScheduleStatus =
  | "pending"
  | "starting"
  | "started"
  | "cancelled"
  | "failed"
  | "missed";

export interface TrainingSchedule {
  id: string;
  status: TrainingScheduleStatus;
  /** Epoch ms the start is due. */
  startAt: number;
  /** The picked wall clock ("YYYY-MM-DDTHH:MM") in `timezone`. */
  startAtLocal: string;
  timezone: string;
  modelName: string;
  projectName: string | null;
  createdAt: number;
  updatedAt: number;
  jobId: string | null;
  error: string | null;
}

export interface TrainingScheduleList {
  schedules: TrainingSchedule[];
  /** Server clock, so clients time the next start from the same clock the scheduler uses. */
  now: number;
}

export interface TrainingScheduleInput {
  start_at: string;
  timezone: string;
  request: TrainingStartRequest;
}

export interface TrainingStopResponse {
  status: "stopped" | "idle";
  message: string;
}

export interface TrainingResetResponse {
  status: "ok" | "superseded";
}
