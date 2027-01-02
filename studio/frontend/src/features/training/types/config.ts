// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { GrpoConfig, PreferenceConfig } from "@/config/training";
import type { ModelInventoryFormat } from "@/features/hub";
import type {
  DatasetFormat,
  DatasetSource,
  FullFinetuningPrecision,
  GgufInt8Base,
  LoraBasePrecision,
  QatScheme,
  GradientCheckpointing,
  ModelType,
  S3Config,
  TrainingMethod,
} from "@/types/training";
import type {
  BackendModelConfig,
  DecisionCheckpoint,
  DecisionLayout,
} from "../api/models-api";
import type { DrafterCapability } from "./api";

export type LoraVariant = "lora" | "rslora" | "loftq" | "dora" | "pissa";

export interface ModelCacheReferenceOptions {
  knownCached?: boolean;
  localPath?: string | null;
  modelFormat?: ModelInventoryFormat | null;
}

export interface TrainingModelSelectionOptions
  extends ModelCacheReferenceOptions {
  isEmbedding?: boolean | null;
  isAudio?: boolean | null;
  isVision?: boolean | null;
}

export interface DatasetCacheReferenceOptions {
  knownCached?: boolean;
  localPath?: string | null;
  preferLocalCache?: boolean;
}

export type BrowseDatasetSelection =
  | {
      source: "huggingface";
      dataset: string | null;
      knownCached: boolean;
      localPath: string | null;
    }
  | {
      source: "upload";
      uploadedFile: string | null;
    };

export interface TrainingMethodProvenance {
  learningRateManuallySet: boolean;
  modelAdapterLearningRate: number | null;
  datasetFormatBeforeCpt: DatasetFormat | null;
  targetModulesBeforeCpt: string[] | null;
  loraRankBeforeCpt: number | null;
  loraAlphaBeforeCpt: number | null;
  loraVariantBeforeCpt: LoraVariant | null;
  trainOnCompletionsBeforeCpt: boolean | null;
}

export type DatasetManualMapping = Record<string, string>;

export type DrafterStrategy = "auto" | "mtp" | "eagle3" | "dspark";
export type DrafterDataSource = "dataset" | "regenerate";

/** Decoder layers kept in host RAM in LoRA training; 0 = off. */
export type OffloadLayers = number | "auto";
export type PrefetchDepth = number | "auto";

export interface TrainingConfigState {
  userEditRevision: number;
  modelType: ModelType | null;
  selectedModel: string | null;
  modelKnownCached: boolean;
  modelLocalPath: string | null;
  modelFormat: ModelInventoryFormat | null;
  modelSubfolder: string | null;
  decisionCheckpoints: DecisionCheckpoint[] | null;
  trainAsDecision: boolean;
  /** "llm" is an LLM trained as a decision model; "clef" and "llm" take QLoRA. */
  decisionLayout: DecisionLayout | null;
  settingsBeforeDecision: {
    trainingMethod: TrainingMethod;
    datasetStreaming: boolean;
  } | null;
  projectName: string;
  trainingMethod: TrainingMethod;
  trainingMethodProvenance: TrainingMethodProvenance;
  datasetSource: DatasetSource;
  browseDatasetSelection: BrowseDatasetSelection;
  datasetFormat: DatasetFormat;
  dataset: string | null;
  datasetKnownCached: boolean;
  datasetLocalPath: string | null;
  datasetSubset: string | null;
  datasetSplit: string | null;
  datasetEvalSplit: string | null;
  datasetStreaming: boolean;
  manualDatasetOptionsValid: boolean;
  datasetManualMapping: DatasetManualMapping;
  datasetSystemPrompt: string;
  datasetLabelMapping: Record<string, Record<string, string>>;
  datasetAdvisorNotification: string | null;
  datasetSliceStart: string | null;
  datasetSliceEnd: string | null;
  uploadedFile: string | null;
  uploadedEvalFile: string | null;
  epochs: number;
  contextLength: number;
  learningRate: number;
  embeddingLearningRate: number | null;
  optimizerType: string;
  lrSchedulerType: string;
  loraRank: number;
  loraAlpha: number;
  loraDropout: number;
  loraVariant: LoraVariant;
  loraPlusRatio: number | null;
  batchSize: number;
  gradientAccumulation: number;
  weightDecay: number;
  warmupSteps: number;
  /** Embedding runs warm up over this share of the run; null once steps are picked or imported. */
  warmupRatio: number | null;
  maxSteps: number;
  saveSteps: number;
  saveTotalLimit: number;
  evalSteps: number;
  /** Evals without lower eval loss before stopping; 0 = off. */
  earlyStoppingPatience: number;
  drafterEnabled: boolean;
  drafterStrategy: DrafterStrategy;
  drafterDataSource: DrafterDataSource;
  drafterMaxExamples: number;
  drafterEpochs: number;
  /** null = the backend's default for the resolved strategy. */
  drafterLearningRate: number | null;
  drafterDraftSteps: number;
  grpo: GrpoConfig;
  preference: PreferenceConfig;
  drafterCapability: DrafterCapability | null;
  packing: boolean;
  trainOnCompletions: boolean;
  /** Explicit user/YAML choices, not automatic defaults. */
  trainingToggleChoices: { packing?: boolean; trainOnCompletions?: boolean };
  gradientCheckpointing: GradientCheckpointing;
  ggufInt8Base: GgufInt8Base;
  loraBasePrecision: LoraBasePrecision;
  qatScheme: QatScheme;
  /** QAT distill weight w: (1-w)*CE + w*KD from 16-bit base; 0 = off; LoRA with QAT only. */
  qatDistill: number;
  fullFinetuningPrecision: FullFinetuningPrecision;
  offloadOptimizerState: boolean;
  asyncCheckpoint: boolean;
  offloadLayers: OffloadLayers;
  offloadVramGb: number | null;
  /** GiB per GPU, keyed by /api/system GPU index; used when several GPUs are visible. */
  offloadVramGbPerDevice: Record<string, number | null>;
  offloadExpertLoraLowerRank: boolean;
  prefetchDepth: PrefetchDepth;
  randomSeed: number;
  enableWandb: boolean;
  wandbToken: string;
  wandbProject: string;
  enableTensorboard: boolean;
  tensorboardDir: string;
  logFrequency: number;
  isCheckingVision: boolean;
  isVisionModel: boolean;
  isEmbeddingModel: boolean;
  isAudioModel: boolean;
  // Hears audio through a tower of its own; isAudioModel also covers speech output.
  isAudioInputModel: boolean;
  audioCapabilityUnknown: boolean;
  isLoadingModelDefaults: boolean;
  modelDefaultsError: string | null;
  modelDefaultsAppliedFor: string | null;
  advancedSettingsBaseline: AdvancedSettingsBaseline | null;
  trainOnCompletionsDefaultPendingFor: string | null;
  isCheckingDataset: boolean;
  isDatasetImage: boolean | null;
  datasetTotalRows: number | null;
  isDatasetAudio: boolean;
  datasetCheckFailed: boolean;
  trustRemoteCode: boolean;
  approvedRemoteCodeFingerprint?: string | null;
  finetuneVisionLayers: boolean;
  finetuneLanguageLayers: boolean;
  finetuneAttentionModules: boolean;
  finetuneMLPModules: boolean;
  finetuneAudioLayers: boolean;
  targetModules: string[];
  // Picked or imported by the user, not a preset's.
  targetModulesTyped: boolean;
  maxPositionEmbeddings: number | null;
  trainingGguf: { model: string; file: string; quant: string | null } | null;
  // Repos Unsloth loads in place of the picked one; null = the picked one.
  modelLoadRepos: {
    model: string;
    in4Bit: string | null;
    in16Bit: string | null;
  } | null;
  visionImageSize: number | null;
  s3Config: S3Config | null;
}

export type AdvancedSettingsBaseline = Partial<
  Pick<
    TrainingConfigState,
    | "optimizerType"
    | "lrSchedulerType"
    | "weightDecay"
    | "warmupSteps"
    | "saveSteps"
    | "saveTotalLimit"
    | "evalSteps"
    | "randomSeed"
    | "packing"
    | "trainOnCompletions"
    | "gradientCheckpointing"
    | "visionImageSize"
    | "finetuneVisionLayers"
    | "finetuneLanguageLayers"
    | "finetuneAttentionModules"
    | "finetuneMLPModules"
    | "finetuneAudioLayers"
    | "loraRank"
    | "loraAlpha"
    | "loraDropout"
    | "loraVariant"
    | "targetModules"
  >
>;

export interface TrainingConfigActions {
  setSelectedModel: (model: string | null) => void;
  selectTrainingModel: (
    model: string | null,
    modelType: ModelType | null,
    options?: TrainingModelSelectionOptions,
  ) => void;
  setSelectedModelCacheReference: (
    model: string,
    options: {
      localPath: string | null;
      modelFormat: ModelInventoryFormat | null;
    },
  ) => void;
  clearSelectedModelCacheReference: (
    model: string,
    localPath?: string | null,
  ) => void;
  clearSelectedDatasetCacheReference: (
    dataset: string,
    localPath?: string | null,
  ) => void;
  setSelectedDatasetCacheReference: (
    dataset: string,
    localPath: string | null,
  ) => void;
  setModelSubfolder: (subfolder: string | null) => void;
  setTrainAsDecision: (value: boolean) => void;
  setProjectName: (value: string) => void;
  ensureModelDefaultsLoaded: () => void;
  ensureDatasetChecked: () => void;
  setTrainingMethod: (method: TrainingMethod) => void;
  selectHfDataset: (
    dataset: string | null,
    options?: DatasetCacheReferenceOptions,
  ) => void;
  selectLocalDataset: (file: string | null) => void;
  selectS3Source: () => void;
  restoreBrowseDatasetSource: () => void;
  setDatasetFormat: (format: DatasetFormat) => void;
  setDataset: (dataset: string | null) => void;
  setDatasetSubset: (subset: string | null) => void;
  setDatasetSplit: (split: string | null) => void;
  setDatasetEvalSplit: (split: string | null) => void;
  setDatasetStreaming: (value: boolean) => void;
  setManualDatasetOptionsValid: (value: boolean) => void;
  markManualDatasetOptionsEdited: (optionsValid: boolean) => void;
  setDatasetManualMapping: (mapping: DatasetManualMapping) => void;
  setDatasetAdvisorFields: (fields: {
    systemPrompt?: string;
    labelMapping?: Record<string, Record<string, string>>;
    notification?: string | null;
  }) => void;
  setDatasetSliceStart: (value: string | null) => void;
  setDatasetSliceEnd: (value: string | null) => void;
  setUploadedEvalFile: (file: string | null) => void;
  setEpochs: (epochs: number) => void;
  setContextLength: (length: number) => void;
  setVisionImageSize: (size: number | null) => void;
  setLearningRate: (rate: number) => void;
  setEmbeddingLearningRate: (rate: number | null) => void;
  setOptimizerType: (value: string) => void;
  setLrSchedulerType: (value: string) => void;
  setLoraRank: (rank: number) => void;
  setLoraAlpha: (alpha: number) => void;
  setLoraDropout: (dropout: number) => void;
  setLoraVariant: (variant: LoraVariant) => void;
  setLoraPlusRatio: (ratio: number | null) => void;
  setBatchSize: (value: number) => void;
  setGradientAccumulation: (value: number) => void;
  setWeightDecay: (value: number) => void;
  setWarmupSteps: (value: number) => void;
  setMaxSteps: (value: number) => void;
  setSaveSteps: (value: number) => void;
  setSaveTotalLimit: (value: number) => void;
  setEvalSteps: (value: number) => void;
  setEarlyStoppingPatience: (value: number) => void;
  setDrafterEnabled: (value: boolean) => void;
  setDrafterStrategy: (value: DrafterStrategy) => void;
  setDrafterDataSource: (value: DrafterDataSource) => void;
  setDrafterMaxExamples: (value: number) => void;
  setDrafterEpochs: (value: number) => void;
  setDrafterLearningRate: (value: number | null) => void;
  setDrafterDraftSteps: (value: number) => void;
  setGrpo: (patch: Partial<GrpoConfig>) => void;
  setPreference: (patch: Partial<PreferenceConfig>) => void;
  setDrafterCapability: (value: DrafterCapability | null) => void;
  setPacking: (value: boolean) => void;
  setTrainOnCompletions: (value: boolean) => void;
  setGradientCheckpointing: (value: GradientCheckpointing) => void;
  setGgufInt8Base: (value: GgufInt8Base) => void;
  setLoraBasePrecision: (value: LoraBasePrecision) => void;
  setQatScheme: (value: QatScheme) => void;
  setQatDistill: (value: number) => void;
  setFullFinetuningPrecision: (value: FullFinetuningPrecision) => void;
  setOffloadOptimizerState: (value: boolean) => void;
  setAsyncCheckpoint: (value: boolean) => void;
  setOffloadLayers: (value: OffloadLayers) => void;
  setOffloadVramGb: (value: number | null) => void;
  setOffloadVramGbForDevice: (gpuIndex: number, value: number | null) => void;
  setOffloadExpertLoraLowerRank: (value: boolean) => void;
  setPrefetchDepth: (value: PrefetchDepth) => void;
  setRandomSeed: (value: number) => void;
  setEnableWandb: (value: boolean) => void;
  setWandbToken: (value: string) => void;
  setWandbProject: (value: string) => void;
  setEnableTensorboard: (value: boolean) => void;
  setTensorboardDir: (value: string) => void;
  setLogFrequency: (value: number) => void;
  setFinetuneVisionLayers: (value: boolean) => void;
  setFinetuneLanguageLayers: (value: boolean) => void;
  setFinetuneAttentionModules: (value: boolean) => void;
  setFinetuneMLPModules: (value: boolean) => void;
  setFinetuneAudioLayers: (value: boolean) => void;
  setTargetModules: (value: string[]) => void;
  setS3Config: (value: S3Config | null) => void;
  restoreRunConfig: (config: Record<string, unknown>) => void;
  reset: () => void;
  resetToModelDefaults: () => void;
  applyConfigPatch: (config: BackendModelConfig) => void;
}

export type TrainingConfigStore = TrainingConfigState & TrainingConfigActions;
