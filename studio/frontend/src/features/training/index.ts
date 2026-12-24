// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export {
  hasSeparateStreamingEvalSplit,
  loadYamlTrainingConfig,
  sftLearningRate,
  useTrainingConfigStore,
} from "./stores/training-config-store";
export {
  isTrainingRunActive,
  isTrainingStartPending,
  shouldShowTrainingView,
  useTrainingRuntimeStore,
} from "./stores/training-runtime-store";
export { useTrainingActions } from "./hooks/use-training-actions";

export {
  getTrainingRunDisplayTitle,
  getTrainingRunModelSubtitle,
  shouldShowTrainingArtifactsDeleted,
} from "./lib/run-display";
export {
  getTrainingMethodLabel,
  isGrpoSupported,
  isRawTextDatasetFormat,
  isTrainingLoraVariantSupportedOnDevice,
  isTrainingModelTypeSupportedOnDevice,
  parseBackendTrainingMethod,
  trainingTakesContextLength,
} from "./lib/training-methods";
export { readsOwnColumns } from "./lib/fresh-dataset-check";
export { grpoRequestFrom, grpoValidationError } from "./lib/grpo-config";
export { parseRlHistory, parseTrlHistory } from "./lib/training-sse-stream";
export {
  preferenceLossTypes,
  preferenceRequestFrom,
  preferenceValidationError,
} from "./lib/preference-config";
export { useTrainingHistorySidebarItems } from "./hooks/use-training-history-sidebar";
export { useTrainingRuntimeLifecycle } from "./hooks/use-training-runtime-lifecycle";
export { useTrainingCompletionWatch } from "./hooks/use-training-completion-watch";
export { useDuplicateTrainingRun } from "./hooks/use-duplicate-training-run";
export {
  removeTrainingUnloadGuard,
  useTrainingUnloadGuard,
} from "./hooks/use-training-unload-guard";
export { useMaxStepsEpochsToggle } from "./hooks/use-max-steps-epochs-toggle";
export { useDrafterCapability } from "./hooks/use-drafter-capability";
export { drafterEligible } from "./lib/drafter-config";
export { HfDatasetSubsetSplitSelectors } from "./components/hf-dataset-subset-split-selectors";
export { useDatasetPreviewDialogStore } from "./stores/dataset-preview-dialog-store";
export {
  type DatasetImportOptions,
  DatasetFormatError,
  aiAssistMapping,
  checkDatasetFormat,
  uploadNativeTrainingDataset,
  uploadTrainingDataset,
} from "./api/datasets-api";
export {
  type PreviewToken,
  type TokenPreviewResponse,
  type TokenPreviewSample,
  fetchTokenPreview,
} from "./api/token-preview-api";
export { clearDeletedDataset } from "./stores/training-config-store";
export type { CheckFormatResponse } from "./types/datasets";
export type {
  AdvancedSettingsBaseline,
  LoraVariant,
  TrainingConfigState,
} from "./types/config";
export { getModelConfig, listLocalModels } from "./api/models-api";
export { trainerHooksSupported, trainsOnGguf } from "./api/mappers";
export { useAutoOffload } from "./hooks/use-auto-offload";
export type {
  DecisionCheckpoint,
  LocalModelInfo,
  ModelConfigResponse,
} from "./api/models-api";
export type {
  RlMetricPoint,
  RlMetrics,
  TrlMetricPoint,
  TrainingPhase,
  TrainingViewData,
  TrainingSeriesPoint,
} from "./types/runtime";
export {
  deleteReward,
  exportReward,
  getRlSamples,
  importReward,
  importRewardZip,
  listRewards,
} from "./api/rewards-api";
export type {
  RewardExplanation,
  RewardPreviewResponse,
  RewardPreviewScore,
  RewardRecord,
} from "./api/rewards-api";
export { useRewardPreview } from "./hooks/use-reward-preview";
export type { RewardPreviewRequest } from "./hooks/use-reward-preview";
export { usePythonRewardRefusal } from "./hooks/use-python-reward-refusal";
export type { RlSampleGroup } from "./api/rewards-api";
export {
  configuredSystemPrompt,
  effectiveSystemPrompt,
} from "./lib/rl-system-prompt";
export { previewCell, useRlWorkspaceStore } from "./stores/rl-workspace-store";
export { rlChartKeys } from "./lib/rl-chart-keys";
export {
  RL_IGNORE,
  RL_REQUIRED_ROLES,
  RL_ROLES,
  RL_ROLE_ALIASES,
  effectiveTrainingObjective,
  isRlRole,
  isRlTrainingMethod,
  missingRlRoles,
  rlObjectiveSupported,
  rlStartMissing,
  rowWithReference,
  tryItReferenceColumn,
  withAddedRewards,
  withSavedReward,
  withoutDeletedReward,
  streamingBlockersClearChoice,
  resolveRlMapping,
  syncRlMapping,
} from "./lib/rl-roles";
export type { RlObjective, RlRole } from "./lib/rl-roles";
export {
  RULE_TYPES,
  canEditReward,
  formatScore,
  parseRewardWeight,
  readRewardHead,
  ruleTags,
  summarizeRule,
} from "./lib/reward-summary";
export type { RewardSummary, RuleType } from "./lib/reward-summary";
export type {
  TrainingRunSummary,
  TrainingRunListResponse,
  TrainingRunMetrics,
  TrainingRunDetailResponse,
  TrainingRunDeleteResponse,
} from "./types/history";
export {
  listTrainingRuns,
  getTrainingRun,
  deleteTrainingRun,
  renameTrainingRun,
  HistoryRequestError,
} from "./api/history-api";
export {
  onTrainingRunUpdated,
  onTrainingRunDeleted,
  onTrainingRunsChanged,
  emitTrainingRunUpdated,
  emitTrainingRunDeleted,
  emitTrainingRunsChanged,
} from "./events";
// lib/yaml-config is imported directly: re-exporting it here would make js-yaml eager.
export {
  MAX_GRPO_REWARDS,
  type StartValidationResult,
  validateTrainingConfig,
} from "./lib/validation";
export { useTrainingReadiness } from "./hooks/use-training-readiness";
export { useTrainingResourceNotices } from "./hooks/use-training-resource-notices";
export {
  type TrainingTransformersUpgradeNotice,
  useTrainingTransformersUpgradeNotice,
} from "./hooks/use-training-transformers-upgrade-notice";
export {
  cacheLocalPathMatchesSelection,
  cachedInventoryPathMatchesSelection,
} from "./lib/cache-reference";
export {
  createDatasetCacheUsabilityIdentity,
  datasetCacheUsabilityIdentitiesEqual,
  trainingDatasetCacheRejections,
} from "./lib/dataset-cache-rejection";
export type {
  DatasetCacheInventoryIdentity,
  DatasetCacheUsabilityIdentity,
} from "./lib/dataset-cache-rejection";
export { validateTrainingModelCandidate } from "./lib/freeform-model-validation";
export { isLocalTrainingModelSelection } from "./lib/model-selection";
export {
  isHuggingFaceDatasetSelected,
  resolveDeletedLocalDatasetSelection,
  shouldClearMissingLocalDatasetSelection,
} from "./lib/dataset-selection";
export {
  TRAINING_DATASET_UPLOAD_ACCEPT,
  TRAINING_DATASET_UPLOAD_EXTENSIONS,
  TRAINING_DOCUMENT_REDIRECT_EXTENSIONS,
  classifyNativeTrainingDatasetDrop,
  isTrainingDatasetUploadPath,
  nativeDropPositionHitsBounds,
} from "./lib/native-dataset-drop";
export {
  isTrainableModelFormat,
  isUntrainableModelFormat,
} from "./lib/model-support";
export {
  inferTrainingModelTypeFromFlags,
  type ModelTypeCapabilityFlags,
} from "./lib/model-type-capabilities";
export { trainingModelTypeFlagsFromMetadata } from "./lib/model-type-inference";
export { trainingModelMatchesTypeConstraint } from "./lib/model-type-constraint";
export {
  buildCachedTrainingModelLookup,
  buildLocalTrainingModelLookup,
} from "./lib/training-picker-lookups";
export {
  TRAINING_METHOD_META,
  TRAINING_METHOD_ORDER,
} from "./lib/training-method-meta";
export {
  LEGACY_TRAINING_PARAM_MODE_STORAGE_KEY,
  TRAINING_DATASET_PICKER_TAB_STORAGE_KEY,
  TRAINING_MODEL_PICKER_TAB_STORAGE_KEY,
  TRAINING_PARAM_MODE_STORAGE_KEY,
  TRAINING_UI_PREFERENCE_KEYS,
} from "./lib/training-ui-preferences";
