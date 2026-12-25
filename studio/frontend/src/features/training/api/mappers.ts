// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  isRawTextDatasetFormat,
  toBackendTrainingType,
  trainingTakesContextLength,
} from "../lib/training-methods";
import { effectiveTrainingObjective } from "../lib/rl-roles";
import type { SystemInfoResponse } from "@/hooks/use-system";
import { drafterEligible, drafterRequestFrom } from "../lib/drafter-config";
import { grpoRequestFrom } from "../lib/grpo-config";
import {
  type ModelTypeCapabilityFlags,
  inferTrainingModelTypeFromFlags,
} from "../lib/model-type-capabilities";
import {
  PREFERENCE_TRAINING_TYPE,
  preferenceRequestFrom,
} from "../lib/preference-config";
import type { TrainingStartRequest } from "../types/api";
import type { TrainingConfigState } from "../types/config";

function parseSliceValue(value: string | null): number | null {
  if (value == null) return null;
  const trimmed = value.trim();
  if (!trimmed) return null;
  const num = Number(trimmed);
  if (!Number.isFinite(num) || !Number.isInteger(num) || num < 0) return null;
  return num;
}

// The backend takes a whole number in [0, 1000]; a half-typed or out-of-range field must not 422 the Start.
function normalizeEarlyStoppingPatience(value: number): number {
  if (!Number.isFinite(value) || value < 1) return 0;
  return Math.min(Math.floor(value), 1000);
}

function buildS3PayloadConfig(config: TrainingConfigState) {
  const s3 = config.datasetSource === "s3" ? config.s3Config : null;
  if (!s3) {
    return null;
  }
  if (s3.useIamRole) {
    return {
      bucket: s3.bucket,
      region: s3.region,
      prefix: s3.prefix,
      useIamRole: s3.useIamRole,
    };
  }
  return s3;
}

/** The backend refuses 4-bit for models routed to the latest-transformers sidecar. */
export function trainingLoadsIn4Bit(
  config: Pick<TrainingConfigState, "trainingMethod" | "selectedModel">,
): boolean {
  const isCpt = config.trainingMethod === "cpt";
  const isGrpo =
    config.trainingMethod === "grpo" || config.trainingMethod === "preference";
  const adapterMethod = config.trainingMethod !== "full";
  const isQloraMethod = config.trainingMethod === "qlora";
  const isFourBitModel = (config.selectedModel ?? "")
    .toLowerCase()
    .includes("4bit");
  // CPT, GRPO and DPO / ORPO / KTO follow the checkpoint: a pre-quantized 4-bit repo trains as QLoRA.
  return (
    (adapterMethod && isQloraMethod) || ((isCpt || isGrpo) && isFourBitModel)
  );
}

/** Whether a run can offload layers: LoRA on the main trainer (embedding and decision models
 * train elsewhere, and the Whisper / codec audio paths have no decoder stack to stream; an
 * audio-input vision model such as Gemma 3n/4 does) with gradient checkpointing on, which
 * swapped layers need. */
export function offloadSupported(
  config: Pick<
    TrainingConfigState,
    | "trainingMethod"
    | "isEmbeddingModel"
    | "isAudioModel"
    | "isVisionModel"
    | "modelType"
    | "gradientCheckpointing"
  >,
): boolean {
  return (
    config.trainingMethod !== "full" &&
    // GRPO generation is not planned around swapped layers.
    config.trainingMethod !== "grpo" &&
    !config.isEmbeddingModel &&
    (!config.isAudioModel || config.isVisionModel) &&
    config.modelType !== "embeddings" &&
    config.modelType !== "decision" &&
    config.gradientCheckpointing !== "none"
  );
}

/** Whether this host can swap layers to system RAM, by core's install_block_swap rule: a CUDA or
 * ROCm backend with at least one card that is not a unified-memory APU (XPU, MLX and CPU have no
 * swap path). True until `/api/system` answers; the backend refuses the same cases itself. */
export function offloadHardwareSupported(
  system: Pick<SystemInfoResponse, "status" | "device_backend" | "gpu"> | null | undefined,
): boolean {
  if (!system || system.status !== "ready") return true;
  if (system.device_backend !== "cuda" && system.device_backend !== "rocm") return false;
  const devices = system.gpu?.devices ?? [];
  return devices.length === 0 || devices.some((device) => device.unified_memory !== true);
}

/** Judges a model before it is picked, so by its own type and not the selected model's. */
export function autoOffloads(
  config: Pick<
    TrainingConfigState,
    "trainingMethod" | "gradientCheckpointing" | "offloadLayers"
  >,
  model: ModelTypeCapabilityFlags,
  system: Parameters<typeof offloadHardwareSupported>[0],
): boolean {
  return (
    config.offloadLayers === "auto" &&
    offloadHardwareSupported(system) &&
    offloadSupported({
      trainingMethod: config.trainingMethod,
      gradientCheckpointing: config.gradientCheckpointing,
      isEmbeddingModel: model.isEmbedding === true,
      isAudioModel: model.isAudio === true,
      isVisionModel: model.isVision === true,
      modelType: inferTrainingModelTypeFromFlags(model),
    })
  );
}

export function lowPrecisionSupported(
  config: Pick<
    TrainingConfigState,
    | "isEmbeddingModel"
    | "isAudioModel"
    | "modelType"
    | "trainingGguf"
    | "selectedModel"
  >,
  system: Pick<SystemInfoResponse, "status" | "device_backend"> | null | undefined,
  cpuTrainingHost = false,
): boolean {
  if (cpuTrainingHost) return false;
  if (
    system?.status === "ready" &&
    system.device_backend !== "cuda" &&
    system.device_backend !== "rocm" &&
    system.device_backend !== "xpu"
  ) {
    return false;
  }
  return !(
    config.isEmbeddingModel ||
    config.isAudioModel ||
    config.modelType === "embeddings" ||
    config.modelType === "decision" ||
    (config.trainingGguf != null && config.trainingGguf.model === config.selectedModel)
  );
}

/** Core's refusal text for a LoRA precision choice on this GPU, or null when it runs or is not reported yet. */
export function loraPrecisionRefusal(
  system: Pick<SystemInfoResponse, "lora_precision_support"> | null | undefined,
  choice: "fp8_lora" | "gguf_int8_base",
): string | null {
  const entry = system?.lora_precision_support?.[choice];
  if (!entry || entry.supported) return null;
  return entry.reason || "Not available on this GPU.";
}

/** INT8 Full Finetuning: a full finetune on a host whose backend reports it (NVIDIA 8.0+, Core with it). */
export function int8FullFinetuningSupported(
  config: Parameters<typeof lowPrecisionSupported>[0] &
    Pick<TrainingConfigState, "trainingMethod">,
  system:
    | Pick<SystemInfoResponse, "status" | "device_backend" | "int8_full_finetuning">
    | null
    | undefined,
  cpuTrainingHost = false,
): boolean {
  return (
    config.trainingMethod === "full" &&
    system?.int8_full_finetuning === true &&
    lowPrecisionSupported(config, system, cpuTrainingHost)
  );
}

export function clampQatDistill(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.min(1, Math.max(0, value));
}

/** QAT distillation needs a QAT scheme and a LoRA run (the adapter-off base is the teacher). */
export function qatDistillAllowed(
  config: Pick<TrainingConfigState, "trainingMethod" | "qatScheme">,
): boolean {
  return config.qatScheme !== "none" && config.trainingMethod !== "full";
}

function qatDistillActive(
  config: Pick<TrainingConfigState, "trainingMethod" | "qatScheme" | "qatDistill">,
): boolean {
  return qatDistillAllowed(config) && clampQatDistill(config.qatDistill) > 0;
}

export function lowPrecisionPayload(
  config: Pick<
    TrainingConfigState,
    | "trainingMethod"
    | "loraBasePrecision"
    | "qatScheme"
    | "qatDistill"
    | "fullFinetuningPrecision"
    | "isEmbeddingModel"
    | "isAudioModel"
    | "modelType"
    | "trainingGguf"
    | "selectedModel"
  >,
  system: Parameters<typeof int8FullFinetuningSupported>[1] = null,
  cpuTrainingHost = false,
): Pick<
  TrainingStartRequest,
  | "lora_base_precision"
  | "qat_scheme"
  | "qat_distill"
  | "full_finetuning_precision"
> {
  if (
    config.trainingMethod === "grpo" ||
    config.trainingMethod === "preference" ||
    !lowPrecisionSupported(config, system, cpuTrainingHost)
  ) {
    return {
      lora_base_precision: "default",
      qat_scheme: null,
      qat_distill: null,
      full_finetuning_precision: "default",
    };
  }
  const precision =
    config.trainingMethod !== "full" ? config.loraBasePrecision : "default";
  const fullPrecision = int8FullFinetuningSupported(
    config,
    system,
    cpuTrainingHost,
  )
    ? config.fullFinetuningPrecision
    : "default";
  const qatScheme =
    precision === "default" &&
    fullPrecision === "default" &&
    config.qatScheme !== "none"
      ? config.qatScheme
      : null;
  return {
    lora_base_precision: precision,
    qat_scheme: qatScheme,
    // null (not 0) when off keeps today's request: the backend then defers to UNSLOTH_QAT_DISTILL.
    qat_distill: qatDistillActive({ ...config, qatScheme: qatScheme ?? "none" })
      ? clampQatDistill(config.qatDistill)
      : null,
    full_finetuning_precision: fullPrecision,
  };
}

export function trainsOnGguf(
  config: Pick<TrainingConfigState, "trainingGguf" | "selectedModel">,
): boolean {
  return config.trainingGguf != null && config.trainingGguf.model === config.selectedModel;
}

/** Mirrors the backend's MLX and CPU refusal; true until `/api/system` answers. */
export function trainerHooksSupported(
  system: Pick<SystemInfoResponse, "status" | "device_backend"> | null | undefined,
  cpuTrainingHost = false,
): boolean {
  if (cpuTrainingHost) return false;
  if (!system || system.status !== "ready") return true;
  return system.device_backend !== "mlx" && system.device_backend !== "cpu";
}

/** The offload fields, sent off wherever the controls are hidden. `gpuIndices` are the GPUs
 * training can see; with more than one, the budget goes out per card. */
export function offloadPayload(
  config: Pick<
    TrainingConfigState,
    | "trainingMethod"
    | "isEmbeddingModel"
    | "isAudioModel"
    | "isVisionModel"
    | "modelType"
    | "gradientCheckpointing"
    | "offloadLayers"
    | "offloadVramGb"
    | "offloadVramGbPerDevice"
    | "prefetchDepth"
  > &
    Partial<Pick<TrainingConfigState, "offloadExpertLoraLowerRank">>,
  gpuIndices: readonly number[] = [],
  system: Parameters<typeof offloadHardwareSupported>[0] = null,
): Pick<
  TrainingStartRequest,
  | "offload_layers"
  | "offload_vram_gb"
  | "offload_vram_gb_per_device"
  | "prefetch_depth"
  | "offload_expert_lora_lower_rank"
> {
  const layers = !(offloadSupported(config) && offloadHardwareSupported(system))
    ? 0
    : config.offloadLayers === "auto"
      ? "auto"
      : Math.min(1024, Math.max(0, Math.floor(config.offloadLayers || 0)));
  const depth =
    config.prefetchDepth === "auto"
      ? "auto"
      : Math.min(8, Math.max(1, Math.floor(config.prefetchDepth || 2)));
  const multi = gpuIndices.length > 1;
  return {
    offload_layers: layers,
    // The budget only sizes "auto"; with a fixed count or off it would cap the run for nothing.
    // Several cards hide the single input, so a value left in it from a one-card setup is not sent.
    offload_vram_gb:
      !multi && layers === "auto" && config.offloadVramGb && config.offloadVramGb > 0
        ? config.offloadVramGb
        : null,
    offload_vram_gb_per_device:
      multi && layers === "auto"
        ? perDeviceBudgetPayload(config.offloadVramGbPerDevice, gpuIndices)
        : null,
    prefetch_depth: depth,
    ...(layers === "auto" && config.offloadExpertLoraLowerRank
      ? { offload_expert_lora_lower_rank: true }
      : {}),
  };
}

/** Entry i is GPU index i's budget, null where a card has none; null when no card has one. */
export function perDeviceBudgetPayload(
  perDevice: Record<string, number | null> | undefined,
  gpuIndices: readonly number[],
): (number | null)[] | null {
  const valid = gpuIndices.filter((i) => Number.isInteger(i) && i >= 0);
  if (!valid.length) return null;
  const out: (number | null)[] = Array.from({ length: Math.max(...valid) + 1 }, () => null);
  let any = false;
  for (const i of valid) {
    const gb = perDevice?.[String(i)];
    if (typeof gb === "number" && gb > 0 && gb <= 4096) {
      out[i] = gb;
      any = true;
    }
  }
  return any ? out : null;
}

/** The GPU indices training sees, from the torch inventory in `/api/system`. */
export function trainingGpuIndices(
  gpu: { available?: boolean; devices?: { index?: number | null }[] } | null | undefined,
): number[] {
  if (!gpu?.available) return [];
  return (gpu.devices ?? [])
    .map((d) => d.index)
    .filter((i): i is number => typeof i === "number");
}

export function buildTrainingStartPayload(
  config: TrainingConfigState,
  hfToken: string | null,
  system: SystemInfoResponse | null = null,
  // The platform store's isCpuTrainingHost(): settled with the health verdict, unlike /api/system.
  cpuTrainingHost = false,
): TrainingStartRequest {
  const isDecision = config.modelType === "decision";
  // Laya trains in 16-bit (LoRA or full); Clef and an LLM decision model also take QLoRA.
  const hasLlmBackbone =
    isDecision &&
    (config.decisionLayout === "clef" || config.decisionLayout === "llm");
  const trainingMethod =
    isDecision &&
    config.trainingMethod !== "full" &&
    !(hasLlmBackbone && config.trainingMethod === "qlora")
      ? "lora"
      : config.trainingMethod;
  const isCpt = trainingMethod === "cpt";
  // GRPO: prompt-only data, no packing or completion masking; evaluation scores the rewards on held-out prompts.
  // DPO / ORPO / KTO: paired rows; no evaluation yet, packing or completion masking.
  const isPreference = trainingMethod === "preference";
  const isGrpo = trainingMethod === "grpo" || isPreference;
  const adapterMethod = trainingMethod !== "full";
  const loraVariants = adapterMethod && !isDecision;
  const _selectedModelLower = (config.selectedModel ?? "").toLowerCase();
  // DeepSeek OCR ignores user-selected image size; do not send it.
  const isDeepseekOcr =
    _selectedModelLower.includes("deepseek") &&
    _selectedModelLower.includes("ocr");
  const isEmbedding =
    config.isEmbeddingModel || config.modelType === "embeddings";
  const isRawText = isRawTextDatasetFormat(config.datasetFormat);
  const hfDataset =
    config.datasetSource === "huggingface" ? config.dataset : null;
  const localDatasets =
    config.datasetSource === "upload" && config.uploadedFile
      ? [config.uploadedFile]
      : [];
  const s3Config = buildS3PayloadConfig(config);
  const lowPrecision = lowPrecisionPayload(
    { ...config, trainingMethod },
    system,
    cpuTrainingHost,
  );
  const objective =
    isCpt || isDecision ? "sft" : effectiveTrainingObjective(config);
  const isRl = objective !== "sft";
  // SFT-only toggles keep their stored value while RL is selected; the payload drops them.
  const datasetStreaming = !isRl && config.datasetStreaming;
  // RL rows carry their own roles (prompt, answer, chosen, ...), not the chat-role mapping.
  const roleMapping = isRl ? config.rlRoleMapping : config.datasetManualMapping;
  const customFormatMapping: Record<string, unknown> | undefined =
    !isDecision && Object.keys(roleMapping).length > 0
      ? { ...roleMapping }
      : undefined;

  const hasAdvisorMeta =
    config.datasetSystemPrompt ||
    Object.keys(config.datasetLabelMapping).length > 0;
  if (customFormatMapping && hasAdvisorMeta && !isRl) {
    if (config.datasetSystemPrompt) {
      customFormatMapping.__system_prompt = config.datasetSystemPrompt;
    }
    if (Object.keys(config.datasetLabelMapping).length > 0) {
      customFormatMapping.__label_mapping = config.datasetLabelMapping;
    }
  }

  return {
    model_name: config.selectedModel ?? "",
    project_name: (config.projectName || "").trim() || null,
    training_type: isPreference
      ? PREFERENCE_TRAINING_TYPE[config.preference.method]
      : toBackendTrainingType(trainingMethod),
    hf_token: hfToken,
    model_known_cached: config.modelKnownCached,
    model_local_path: config.modelKnownCached ? config.modelLocalPath : null,
    model_format: config.modelFormat,
    load_in_4bit:
      trainingLoadsIn4Bit({ ...config, trainingMethod }) &&
      lowPrecision.lora_base_precision === "default" &&
      lowPrecision.qat_scheme === null,
    max_seq_length: trainingTakesContextLength(
      config.modelType,
      config.decisionLayout,
    )
      ? config.contextLength
      : 1024,
    vision_image_size:
      config.isVisionModel && config.isDatasetImage === true && !isDeepseekOcr
        ? config.visionImageSize
        : null,
    trust_remote_code: config.trustRemoteCode ?? false,
    approved_remote_code_fingerprint:
      config.approvedRemoteCodeFingerprint ?? null,
    hf_dataset: hfDataset,
    dataset_known_cached:
      hfDataset && !datasetStreaming ? config.datasetKnownCached : false,
    dataset_local_path:
      hfDataset && !datasetStreaming ? config.datasetLocalPath : null,
    subset: hfDataset ? config.datasetSubset : null,
    train_split: hfDataset ? config.datasetSplit : null,
    eval_split: hfDataset && !isPreference ? config.datasetEvalSplit : null,
    dataset_streaming: hfDataset && !isDecision ? datasetStreaming : false,
    dataset_slice_start: parseSliceValue(config.datasetSliceStart),
    dataset_slice_end: parseSliceValue(config.datasetSliceEnd),
    local_datasets: localDatasets,
    local_eval_datasets:
      config.datasetSource === "upload" && config.uploadedEvalFile && !isPreference
        ? [config.uploadedEvalFile]
        : [],
    s3_config: s3Config,
    // The backend refuses raw text for RL, which reads rows through its own column roles.
    format_type: isRl && isRawText ? "auto" : config.datasetFormat,
    custom_format_mapping: customFormatMapping,
    num_epochs: config.epochs,
    learning_rate: String(config.learningRate),
    embedding_learning_rate:
      isCpt && config.embeddingLearningRate != null
        ? config.embeddingLearningRate
        : null,
    batch_size: config.batchSize,
    gradient_accumulation_steps: config.gradientAccumulation,
    warmup_steps: isEmbedding ? null : config.warmupSteps,
    warmup_ratio: isEmbedding ? 0.03 : null,
    max_steps: config.maxSteps,
    save_steps: config.saveSteps,
    save_total_limit: config.saveTotalLimit,
    eval_steps: isPreference ? 0 : config.evalSteps,
    early_stopping_patience:
      config.evalSteps > 0 && !isDecision && !isGrpo
        ? normalizeEarlyStoppingPatience(config.earlyStoppingPatience)
        : 0,
    weight_decay: config.weightDecay,
    // max_grad_norm omitted on purpose: the backend honors an explicit value. Guarded by
    // tests/training-start-payload-grad-norm.test.ts.
    max_grad_value: null,
    random_seed: config.randomSeed,
    packing:
      isEmbedding || isDecision || isRl || isGrpo ? false : config.packing,
    // Laya's recipe needs torch AdamW; Clef keeps its recipe's (8-bit) optimizer.
    optim:
      isDecision && config.decisionLayout !== "clef"
        ? "adamw_torch"
        : config.optimizerType,
    lr_scheduler_type: config.lrSchedulerType,
    use_lora: adapterMethod,
    lora_r: config.loraRank,
    lora_alpha: config.loraAlpha,
    lora_dropout: config.loraDropout,
    target_modules: adapterMethod ? config.targetModules : [],
    gradient_checkpointing: config.gradientCheckpointing,
    gguf_int8_base: config.ggufInt8Base,
    ...lowPrecision,
    offload_optimizer_state:
      config.offloadOptimizerState && offloadHardwareSupported(system),
    async_checkpoint:
      config.asyncCheckpoint &&
      config.saveSteps > 0 &&
      !trainsOnGguf(config) &&
      trainerHooksSupported(system, cpuTrainingHost),
    ...offloadPayload(config, trainingGpuIndices(system?.gpu), system),
    use_rslora: loraVariants && config.loraVariant === "rslora",
    use_loftq: loraVariants && config.loraVariant === "loftq",
    use_dora: loraVariants && config.loraVariant === "dora",
    use_pissa: loraVariants && config.loraVariant === "pissa",
    loraplus_lr_ratio:
      loraVariants && !isEmbedding ? config.loraPlusRatio : null,
    // CPT always trains on full sequences (no chat format masking)
    train_on_completions:
      isEmbedding || isDecision || isCpt || isRawText || isRl || isGrpo
        ? false
        : config.trainOnCompletions,
    objective,
    rl_beta: isRl ? config.rlBeta : null,
    rl_max_prompt_length: isRl ? config.rlMaxPromptLength : null,
    grpo_num_generations: objective === "grpo" ? config.grpoNumGenerations : 4,
    grpo_max_completion_length:
      objective === "grpo" ? config.grpoMaxCompletionLength : null,
    grpo_temperature: objective === "grpo" ? config.grpoTemperature : 1,
    rl_system_prompt:
      // Sent as written, like the notebooks' prompts; only a blank one means none.
      objective === "grpo" && config.grpoSystemPrompt.trim()
        ? config.grpoSystemPrompt
        : null,
    grpo_enable_thinking: objective === "grpo" && config.grpoEnableThinking,
    grpo_variant: objective === "grpo" ? config.grpoVariant : "dapo",
    grpo_mask_truncated_completions:
      objective === "grpo" && config.grpoMaskTruncatedCompletions,
    grpo_epsilon_high: objective === "grpo" ? config.grpoEpsilonHigh : null,
    grpo_reasoning_format: objective === "grpo" && config.grpoReasoningFormat,
    grpo_format_warmup_steps:
      objective === "grpo" && config.grpoReasoningFormat
        ? config.grpoFormatWarmupSteps
        : 0,
    grpo_python_reward_isolation:
      objective === "grpo" ? config.grpoPythonRewardIsolation : "required",
    grpo_rewards: objective === "grpo" ? config.grpoRewards : [],
    finetune_vision_layers: config.finetuneVisionLayers,
    finetune_language_layers: config.finetuneLanguageLayers,
    finetune_attention_modules: config.finetuneAttentionModules,
    finetune_mlp_modules: config.finetuneMLPModules,
    is_dataset_image: isEmbedding ? false : !!config.isDatasetImage,
    // The decision trainer reads its rows itself; this flag selects the chat audio path.
    is_dataset_audio: isEmbedding || isDecision ? false : config.isDatasetAudio,
    is_embedding: isEmbedding && !isDecision,
    is_decision: isDecision,
    model_subfolder: isDecision ? config.modelSubfolder : null,
    enable_wandb: config.enableWandb,
    wandb_token: config.enableWandb ? config.wandbToken.trim() || null : null,
    wandb_project: config.enableWandb
      ? config.wandbProject.trim() || null
      : null,
    enable_tensorboard: config.enableTensorboard,
    tensorboard_dir: config.enableTensorboard
      ? config.tensorboardDir.trim() || null
      : null,
    // Spread only when sent: a run without a drafter posts exactly the fields it did before.
    ...(sendsDrafter(config, system, cpuTrainingHost)
      ? { drafter: drafterRequestFrom(config) }
      : {}),
    ...(trainingMethod === "grpo" ? { grpo: grpoRequestFrom(config.grpo) } : {}),
    ...(isPreference
      ? { preference: preferenceRequestFrom(config.preference) }
      : {}),
  };
}

/** On, a run type with a drafter phase, not MLX or the CPU backend, and not a model the backend said cannot train one.
 * A capability check still pending (or for a previous model) sends it: the backend re-checks the
 * model before the drafter phase and reports a warning instead of dropping the request silently. */
export function sendsDrafter(
  config: TrainingConfigState,
  system: SystemInfoResponse | null = null,
  cpuTrainingHost = false,
): boolean {
  const capability = config.drafterCapability;
  const refused =
    capability !== null &&
    capability.model_name === config.selectedModel &&
    !capability.supported &&
    !capability.inconclusive;
  return (
    config.drafterEnabled &&
    drafterEligible(config) &&
    system?.device_backend !== "mlx" &&
    !cpuTrainingHost &&
    system?.device_backend !== "cpu" &&
    !refused
  );
}
