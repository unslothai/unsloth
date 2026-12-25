// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ParallelModeChoice } from "./parallel";
import type { ModelInventoryFormat } from "@/features/hub";
import type {
  GrpoRewardOptions,
  PreferenceLossType,
} from "@/config/training";
import type {
  FullFinetuningPrecision,
  GgufInt8Base,
  GrpoRewardSelection,
  GrpoPythonRewardIsolation,
  GrpoVariant,
  LoraBasePrecision,
  QatScheme,
  S3Config,
  TrainingObjective,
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
  fsdp2_row_sharded_embedding?: boolean;
  offload_expert_lora_lower_rank?: boolean;
  prefetch_depth: number | "auto";
  gguf_int8_base: GgufInt8Base;
  lora_base_precision: LoraBasePrecision;
  qat_scheme: Exclude<QatScheme, "none"> | null;
  qat_distill: number | null;
  full_finetuning_precision: FullFinetuningPrecision;
  offload_optimizer_state: boolean;
  async_checkpoint: boolean;
  use_rslora: boolean;
  use_loftq: boolean;
  use_dora: boolean;
  use_pissa: boolean;
  loraplus_lr_ratio: number | null;
  train_on_completions: boolean;
  objective: TrainingObjective;
  rl_beta: number | null;
  rl_max_prompt_length: number | null;
  grpo_num_generations: number;
  grpo_max_completion_length: number | null;
  grpo_temperature: number;
  rl_system_prompt: string | null;
  grpo_enable_thinking: boolean;
  grpo_variant: GrpoVariant;
  grpo_mask_truncated_completions: boolean;
  grpo_epsilon_high: number | null;
  grpo_reasoning_format: boolean;
  grpo_format_warmup_steps: number;
  grpo_python_reward_isolation: GrpoPythonRewardIsolation;
  grpo_rewards: GrpoRewardSelection[];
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
  grpo?: GrpoTrainingRequest;
  /** DPO / ORPO / KTO runs only (training_type names the method). */
  preference?: PreferenceTrainingRequest;
}

/** Unset (null) columns auto-detect; unset numbers keep TRL's defaults. */
export interface PreferenceTrainingRequest {
  prompt_column: string | null;
  chosen_column: string | null;
  rejected_column: string | null;
  completion_column?: string | null;
  label_column?: string | null;
  system_prompt: string | null;
  beta: number | null;
  loss_type: PreferenceLossType | null;
  desirable_weight?: number | null;
  undesirable_weight?: number | null;
  max_prompt_length?: number;
}

export interface GrpoRewardRequest extends GrpoRewardOptions {
  type: "exact_match" | "numeric_match" | "regex_match" | "length_penalty" | "xml_format";
  weight: number;
  pattern?: string;
  tolerance?: number;
  target_chars?: number;
}

/** Unset (null) optional fields keep Unsloth's GRPO defaults. */
export interface GrpoTrainingRequest {
  prompt_column: string | null;
  answer_column: string | null;
  system_prompt: string | null;
  num_generations: number;
  max_completion_length: number;
  max_prompt_length?: number | null;
  temperature: number;
  beta: number | null;
  loss_type: "grpo" | "bnpo" | "dr_grpo" | "dapo" | null;
  use_vllm: boolean;
  vllm_gpu_memory_utilization: number | null;
  importance_sampling_correction: boolean | null;
  rewards: GrpoRewardRequest[];
}

export interface DrafterTrainingRequest {
  enabled: boolean;
  strategy: "auto" | "mtp" | "eagle3" | "dspark";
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
  dspark?: boolean;
  dspark_reason?: string | null;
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

export interface TrainingStopResponse {
  status: "stopped" | "idle";
  message: string;
}

export interface TrainingResetResponse {
  status: "ok" | "superseded";
}
