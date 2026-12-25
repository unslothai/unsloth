// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { hubTokenHeader } from "@/features/hub/lib/hub-token-header";

interface VisionCheckResponse {
  model_name: string;
  is_vision: boolean;
}

interface EmbeddingCheckResponse {
  model_name: string;
  is_embedding: boolean;
}

interface BackendTrainingDefaults {
  max_seq_length?: number;
  num_epochs?: number;
  learning_rate?: number | string;
  embedding_learning_rate?: number | string | null;
  optim?: string;
  lr_scheduler_type?: string;
  batch_size?: number;
  gradient_accumulation_steps?: number;
  warmup_steps?: number;
  warmup_ratio?: number;
  max_steps?: number;
  save_steps?: number;
  save_total_limit?: number;
  eval_steps?: number;
  early_stopping_patience?: number;
  /** Drafter training block (same shape as the start request's `drafter`). */
  drafter?: unknown;
  /** GRPO settings (same shape as the start request's `grpo`). */
  grpo?: unknown;
  /** DPO / ORPO / KTO settings (same shape as the start request's `preference`). */
  preference?: unknown;
  /** YAML only: which preference objective the preference block is for. */
  preference_method?: unknown;
  weight_decay?: number;
  random_seed?: number;
  offload_layers?: number | "auto";
  offload_vram_gb?: number | null;
  offload_vram_gb_per_device?: Record<string, number | null> | (number | null)[] | null;
  prefetch_depth?: number | "auto";
  gguf_int8_base?: string;
  lora_base_precision?: string;
  full_finetuning_precision?: string;
  qat_scheme?: string | null;
  qat_distill?: number | null;
  offload_expert_lora_lower_rank?: boolean;
  offload_optimizer_state?: boolean;
  async_checkpoint?: boolean;
  vision_image_size?: number | string | null;
  packing?: boolean;
  train_on_completions?: boolean;
  // Shipped YAML may decode this value as a boolean.
  gradient_checkpointing?: "none" | "true" | "unsloth" | boolean;
  trust_remote_code?: boolean;
}

interface BackendLoraDefaults {
  lora_r?: number;
  lora_alpha?: number;
  lora_dropout?: number;
  target_modules?: string[];
  use_rslora?: boolean;
  use_loftq?: boolean;
  use_dora?: boolean;
  use_pissa?: boolean;
  loraplus_lr_ratio?: number | null;
  finetune_vision_layers?: boolean;
  finetune_language_layers?: boolean;
  finetune_attention_modules?: boolean;
  finetune_mlp_modules?: boolean;
}

interface BackendLoggingDefaults {
  enable_wandb?: boolean;
  wandb_project?: string;
  enable_tensorboard?: boolean;
  tensorboard_dir?: string;
  log_frequency?: number;
  enable_activation_capture?: boolean;
}

export interface BackendModelConfig {
  audio_type?: string | null;
  training?: BackendTrainingDefaults;
  lora?: BackendLoraDefaults;
  logging?: BackendLoggingDefaults;
}

export interface DecisionCheckpoint {
  name: string;
  subfolder: string | null;
  description: string;
}

export interface ModelConfigResponse {
  id: string;
  model_name?: string | null;
  config?: BackendModelConfig | null;
  is_vision: boolean;
  is_embedding?: boolean;
  is_decision?: boolean;
  decision_checkpoints?: DecisionCheckpoint[] | null;
  decision_layout?: DecisionLayout | null;
  is_audio: boolean;
  // False when tokenizer_config.json was unreadable, so is_audio false means unknown.
  audio_type_known?: boolean;
  is_lora: boolean;
  base_model?: string | null;
  model_type?: "text" | "vision" | "audio" | "embeddings" | "decision" | null;
  max_position_embeddings?: number | null;
  model_size_bytes?: number | null;
  bnb_4bit?: boolean;
  load_repo_4bit?: string | null;
  load_repo_16bit?: string | null;
  training_gguf_file?: string | null;
  training_gguf_quant?: string | null;
}

// laya: a Laya checkpoint. clef: Cloudflare Clef. llm: a text or vision LLM trained with a Clef decision head.
export type DecisionLayout = "laya" | "clef" | "llm";

export function decisionLayoutHasLlmBackbone(
  layout: DecisionLayout | null | undefined,
): boolean {
  return layout === "clef" || layout === "llm";
}

export interface ModelConfigRequestOptions {
  preferLocalCache?: boolean;
  localPath?: string | null;
  // Ask for an LLM's defaults as a decision model; Laya and Clef are decision models anyway.
  asDecision?: boolean;
}

export interface LocalModelInfo {
  id: string;
  display_name: string;
  path: string;
  source: "models_dir" | "hf_cache" | "lmstudio" | "omlx" | "ollama" | "hermes" | "custom";
  model_id?: string | null;
  updated_at?: number | null;
}

interface LocalModelListResponse {
  models_dir: string;
  hf_cache_dir?: string | null;
  lmstudio_dirs: string[];
  models: LocalModelInfo[];
}

/** Pass the token so a gated/private VLM is not misread as non-vision. */
export async function checkVisionModel(
  modelName: string,
  hfToken?: string | null,
): Promise<boolean> {
  const encoded = encodeURIComponent(modelName);
  const response = await authFetch(`/api/models/check-vision/${encoded}`, {
    headers: hubTokenHeader(hfToken?.trim() || null),
  });
  if (!response.ok) {
    throw new Error(
      `Failed to check model vision support (${response.status})`,
    );
  }
  const data = (await response.json()) as VisionCheckResponse;
  return data.is_vision;
}

export async function checkEmbeddingModel(
  modelName: string,
  hfToken?: string | null,
): Promise<boolean> {
  const encoded = encodeURIComponent(modelName);
  const response = await authFetch(`/api/models/check-embedding/${encoded}`, {
    headers: hubTokenHeader(hfToken?.trim() || null),
  });
  if (!response.ok) {
    return false;
  }
  const data = (await response.json()) as EmbeddingCheckResponse;
  return data.is_embedding;
}

export async function getModelConfig(
  modelName: string,
  signal?: AbortSignal,
  hfToken?: string,
  options?: ModelConfigRequestOptions,
): Promise<ModelConfigResponse> {
  const encoded = encodeURIComponent(modelName);
  const params = new URLSearchParams();
  if (options?.preferLocalCache) {
    params.set("prefer_local_cache", "true");
  }
  if (options?.localPath) {
    params.set("local_path", options.localPath);
  }
  if (options?.asDecision) {
    params.set("as_decision", "true");
  }
  const query = params.toString();
  const response = await authFetch(
    `/api/models/config/${encoded}${query ? `?${query}` : ""}`,
    {
      headers: hubTokenHeader(hfToken?.trim() || null),
      signal,
    },
  );
  if (!response.ok) {
    throw new Error(`Failed to fetch model config (${response.status})`);
  }
  return (await response.json()) as ModelConfigResponse;
}

export async function listLocalModels(
  signal?: AbortSignal,
): Promise<LocalModelInfo[]> {
  const response = await authFetch("/api/models/local", { signal });
  if (!response.ok) {
    throw new Error(`Failed to fetch local models (${response.status})`);
  }
  const data = (await response.json()) as LocalModelListResponse;
  return data.models;
}
