// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  isRawTextDatasetFormat,
  loraTargetModules,
  showsAudioLoraSwitch,
  toBackendTrainingType,
  trainingTakesContextLength,
} from "../lib/training-methods";
import type { SystemInfoResponse } from "@/hooks/use-system";
import { drafterEligible, drafterRequestFrom } from "../lib/drafter-config";
import { embeddingWarmupRatio } from "../lib/embedding-warmup";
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

// The backend 422s out-of-range patience.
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

/** The backend refuses 4-bit for latest-transformers sidecar models. */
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
  // CPT, GRPO, DPO/ORPO/KTO follow the checkpoint: a 4-bit repo trains as QLoRA.
  return (
    (adapterMethod && isQloraMethod) || ((isCpt || isGrpo) && isFourBitModel)
  );
}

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

export function offloadHardwareSupported(
  system: Pick<SystemInfoResponse, "status" | "device_backend" | "gpu"> | null | undefined,
): boolean {
  if (!system || system.status !== "ready") return true;
  if (system.device_backend !== "cuda" && system.device_backend !== "rocm") return false;
  const devices = system.gpu?.devices ?? [];
  return devices.length === 0 || devices.some((device) => device.unified_memory !== true);
}

/** Judges by the passed model's type, not the selected model's. */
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

export function loraPrecisionRefusal(
  system: Pick<SystemInfoResponse, "lora_precision_support"> | null | undefined,
  choice: "fp8_lora" | "gguf_int8_base",
): string | null {
  const entry = system?.lora_precision_support?.[choice];
  if (!entry || entry.supported) return null;
  return entry.reason || "Not available on this GPU.";
}

/** INT8 Full Finetuning is offered only if the backend reports it. */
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
    // Send null, not 0, when off: the backend then defers to UNSLOTH_QAT_DISTILL.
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

export function trainerHooksSupported(
  system: Pick<SystemInfoResponse, "status" | "device_backend"> | null | undefined,
  cpuTrainingHost = false,
): boolean {
  if (cpuTrainingHost) return false;
  if (!system || system.status !== "ready") return true;
  return system.device_backend !== "mlx" && system.device_backend !== "cpu";
}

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
    // The VRAM budget only sizes "auto"; multi-GPU omits the single value.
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

/** Entry i is GPU index i's budget; null where that card has none. */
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
  // isCpuTrainingHost() settles with the health verdict, unlike /api/system.
  cpuTrainingHost = false,
  onMac = system?.device_backend === "mlx",
): TrainingStartRequest {
  const isDecision = config.modelType === "decision";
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
  const isPreference = trainingMethod === "preference";
  const isGrpo = trainingMethod === "grpo" || isPreference;
  const adapterMethod = trainingMethod !== "full";
  const loraVariants = adapterMethod && !isDecision;
  const _selectedModelLower = (config.selectedModel ?? "").toLowerCase();
  // DeepSeek OCR ignores the image size.
  const isDeepseekOcr =
    _selectedModelLower.includes("deepseek") &&
    _selectedModelLower.includes("ocr");
  const isEmbedding =
    config.isEmbeddingModel || config.modelType === "embeddings";
  const warmupRatio = embeddingWarmupRatio(config);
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
  const customFormatMapping: Record<string, unknown> | undefined =
    !isDecision && Object.keys(config.datasetManualMapping).length > 0
      ? { ...config.datasetManualMapping }
      : undefined;

  const hasAdvisorMeta =
    config.datasetSystemPrompt ||
    Object.keys(config.datasetLabelMapping).length > 0;
  if (customFormatMapping && hasAdvisorMeta) {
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
      hfDataset && !config.datasetStreaming ? config.datasetKnownCached : false,
    dataset_local_path:
      hfDataset && !config.datasetStreaming ? config.datasetLocalPath : null,
    subset: hfDataset ? config.datasetSubset : null,
    train_split: hfDataset ? config.datasetSplit : null,
    eval_split: hfDataset && !isPreference ? config.datasetEvalSplit : null,
    dataset_streaming:
      (hfDataset || localDatasets.length > 0) && !isDecision
        ? config.datasetStreaming
        : false,
    dataset_slice_start: parseSliceValue(config.datasetSliceStart),
    dataset_slice_end: parseSliceValue(config.datasetSliceEnd),
    local_datasets: localDatasets,
    local_eval_datasets:
      config.datasetSource === "upload" && config.uploadedEvalFile && !isPreference
        ? [config.uploadedEvalFile]
        : [],
    s3_config: s3Config,
    format_type: config.datasetFormat,
    custom_format_mapping: customFormatMapping,
    num_epochs: config.epochs,
    learning_rate: String(config.learningRate),
    embedding_learning_rate:
      isCpt && config.embeddingLearningRate != null
        ? config.embeddingLearningRate
        : null,
    batch_size: config.batchSize,
    gradient_accumulation_steps: config.gradientAccumulation,
    warmup_steps: warmupRatio === null ? config.warmupSteps : null,
    warmup_ratio: warmupRatio,
    max_steps: config.maxSteps,
    save_steps: config.saveSteps,
    save_total_limit: config.saveTotalLimit,
    eval_steps: isPreference ? 0 : config.evalSteps,
    early_stopping_patience:
      config.evalSteps > 0 && !isDecision && !isGrpo
        ? normalizeEarlyStoppingPatience(config.earlyStoppingPatience)
        : 0,
    weight_decay: config.weightDecay,
    // max_grad_norm is omitted on purpose: the backend honors an explicit value.
    max_grad_value: null,
    random_seed: config.randomSeed,
    packing: isEmbedding || isDecision || isGrpo ? false : config.packing,
    // Laya's recipe needs torch AdamW.
    optim:
      isDecision && config.decisionLayout !== "clef"
        ? "adamw_torch"
        : config.optimizerType,
    lr_scheduler_type: config.lrSchedulerType,
    use_lora: adapterMethod,
    lora_r: config.loraRank,
    lora_alpha: config.loraAlpha,
    lora_dropout: config.loraDropout,
    target_modules: adapterMethod
      ? loraTargetModules(config, onMac)
      : [],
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
    train_on_completions:
      isEmbedding || isDecision || isCpt || isRawText || isGrpo
        ? false
        : config.trainOnCompletions,
    finetune_vision_layers: config.finetuneVisionLayers,
    finetune_language_layers: config.finetuneLanguageLayers,
    finetune_attention_modules: config.finetuneAttentionModules,
    finetune_mlp_modules: config.finetuneMLPModules,
    finetune_audio_layers: showsAudioLoraSwitch(config, onMac)
      ? config.finetuneAudioLayers
      : null,
    is_dataset_image: isEmbedding ? false : !!config.isDatasetImage,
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
    // Spread so runs without a drafter post no drafter field.
    ...(sendsDrafter(config, system, cpuTrainingHost)
      ? { drafter: drafterRequestFrom(config) }
      : {}),
    ...(trainingMethod === "grpo" ? { grpo: grpoRequestFrom(config.grpo) } : {}),
    ...(isPreference
      ? { preference: preferenceRequestFrom(config.preference) }
      : {}),
  };
}

/** A pending capability check still sends the drafter; the backend re-checks. */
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
