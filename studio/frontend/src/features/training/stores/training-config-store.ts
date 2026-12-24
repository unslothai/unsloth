// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  DEFAULT_HYPERPARAMS,
  GRPO_DEFAULT_REWARDS,
  GRPO_DEFAULT_SYSTEM_PROMPT,
  GRPO_FORMAT_WARMUP_MIN_CONTEXT,
  GRPO_FORMAT_WARMUP_STEPS,
  GRPO_REASONING_REWARDS,
  GRPO_REASONING_SYSTEM_PROMPT,
  grpoWarmupCompletionFloor,
  LR_DEFAULT_DECISION_FULL,
  LR_DEFAULT_FULL,
  LR_DEFAULT_GRPO,
  LR_DEFAULT_LORA,
  LR_DEFAULT_PREFERENCE,
  RL_LEARNING_RATES,
} from "@/config/training";
import { usePlatformStore } from "@/config/env";
import { getHfToken } from "@/features/hub/stores/hf-token-store";
import { translate } from "@/i18n";
import { toast } from "@/lib/toast";
import { isAdapterMethod } from "@/types/training";
import type { ModelType, TrainingMethod } from "@/types/training";
import { create } from "zustand";
import { persist } from "zustand/middleware";
import { DatasetFormatError, checkDatasetFormat } from "../api/datasets-api";
import {
  checkVisionModel,
  decisionLayoutHasLlmBackbone,
  getModelConfig,
} from "../api/models-api";
import type { BackendModelConfig, DecisionCheckpoint } from "../api/models-api";
import { isBaseModelName } from "../lib/base-model-name";
import { cacheReferenceMatchesSelection } from "../lib/cache-reference";
import { drafterStateFrom } from "../lib/drafter-config";
import { grpoConfigFrom } from "../lib/grpo-config";
import { preferenceConfigFrom } from "../lib/preference-config";
import {
  createDatasetCacheUsabilityIdentity,
  datasetCacheUsabilityIdentitiesEqual,
  trainingDatasetCacheRejections,
} from "../lib/dataset-cache-rejection";
import {
  claimDatasetCacheRecheck,
  datasetCacheRecheckKey,
} from "../lib/dataset-recheck-budget";
import { resolveDeletedLocalDatasetSelection } from "../lib/dataset-selection";
import { requiresExplicitCachedDatasetSplit } from "../lib/dataset-split-policy";
import { isMissingLocalDatasetCacheError } from "../lib/local-cache-errors";
import { mapBackendModelConfigToTrainingPatch } from "../lib/model-defaults";
import {
  MODEL_DEFAULT_STATE_KEYS,
  type ModelDefaultsPatch,
  replacedModelDefaultEdits,
  trainingConfigPatchTouchesModelDefaults,
} from "../lib/model-defaults-edit-policy";
import {
  inferTrainingModelTypeFromFlags,
  resolveTrainingModelType,
} from "../lib/model-type-capabilities";
import {
  effectiveTrainingObjective,
  rlObjectiveSupported,
} from "../lib/rl-roles";
import { runConfigDraftSelections } from "../lib/run-config-draft";
import {
  type YamlRlSettings,
  parseRunConfigRlSettings,
} from "../lib/yaml-config";
import {
  isRawTextDatasetFormat,
  methodSetsObjective,
} from "../lib/training-methods";
import type {
  DatasetCacheReferenceOptions,
  TrainingConfigState,
  TrainingConfigStore,
  TrainingModelSelectionOptions,
} from "../types/config";
import {
  TRAINING_CONFIG_PERSISTENCE_NAME,
  TRAINING_CONFIG_PERSISTENCE_VERSION,
  mergeTrainingConfig,
  migrateTrainingConfig,
  partializeTrainingConfig,
} from "./training-config-persistence";
import {
  createHfBrowseDatasetSelection,
  createUploadBrowseDatasetSelection,
  datasetSelectionStreamingPatch,
  datasetSourceInvariantPatch,
  emptyManualMapping,
  formatStreamingDisabledOptions,
  hasSeparateStreamingEvalSplit,
  initialTrainingConfigState,
  resolveDeferredTrainOnCompletionsDefault,
  resolveTrainingToggleDefaults,
  trainingToggleDefaults,
  streamingCompatiblePatch,
} from "./training-config-policy";
import { selectTrainingMethodForHardware } from "./training-method-hardware-policy";
import {
  buildTrainingMethodPatch,
  getCptModelDefaultsPatch,
} from "./training-method-transition";

export { hasSeparateStreamingEvalSplit } from "./training-config-policy";

let _datasetCheckController: AbortController | null = null;

// AbortController for in-flight model default loads.
let _modelConfigController: AbortController | null = null;

// Request behind the last applied defaults; in memory only, so a page reload asks again.
type ModelDefaultsRequestKey = {
  modelName: string;
  knownCached: boolean;
  localPath: string | null;
  asDecision: boolean;
  hfToken: string;
};
let _appliedModelDefaultsKey: ModelDefaultsRequestKey | null = null;

function modelDefaultsRequestKey(
  state: Pick<
    TrainingConfigState,
    "selectedModel" | "modelKnownCached" | "modelLocalPath" | "trainAsDecision"
  >,
  modelName: string,
): ModelDefaultsRequestKey {
  const selected = state.selectedModel === modelName;
  return {
    modelName,
    knownCached: selected && state.modelKnownCached,
    localPath: selected ? state.modelLocalPath : null,
    asDecision: state.trainAsDecision,
    hfToken: getHfToken(),
  };
}

function modelDefaultsRequestKeysEqual(
  a: ModelDefaultsRequestKey | null,
  b: ModelDefaultsRequestKey,
): boolean {
  return (
    a !== null &&
    a.modelName === b.modelName &&
    a.knownCached === b.knownCached &&
    a.localPath === b.localPath &&
    a.asDecision === b.asDecision &&
    a.hfToken === b.hfToken
  );
}

let _trainOnCompletionsManuallySet = false;
// Model whose completions value the user set (toggle or import); CPT entry captures it even while
// defaults are pending.
let _trainOnCompletionsExplicitModel: string | null = null;

let _trainingMethodEditGeneration = 0;
let _modelDefaultsEditGeneration = 0;
let _targetModulesEditGeneration = 0;
const LORA_PARAM_KEYS = ["loraRank", "loraAlpha", "loraVariant"] as const;
type LoraParamKey = (typeof LORA_PARAM_KEYS)[number];
const _loraParamEditGenerations: Record<LoraParamKey, number> = {
  loraRank: 0,
  loraAlpha: 0,
  loraVariant: 0,
};
// Defaults the last model pick applied, so the next pick can tell which values the user changed.
let _lastAppliedModelDefaults: Partial<TrainingConfigState> | null = null;
const MODEL_DEFAULT_NOTICE_LABELS = {
  maxSteps: "studio.params.maxSteps",
  epochs: "studio.params.epochs",
  batchSize: "studio.params.batchSize",
  gradientAccumulation: "studio.params.gradAccum",
  contextLength: "studio.params.contextLength",
  learningRate: "studio.params.learningRate",
} as const;
let _modelDefaultsEditBaseline: {
  modelName: string;
  editGeneration: number;
  loraParamEditGenerations: Record<LoraParamKey, number>;
} | null = null;

function canReapplyModelDefaults(modelName: string): boolean {
  return (
    _modelDefaultsEditBaseline?.modelName === modelName &&
    _modelDefaultsEditBaseline.editGeneration === _modelDefaultsEditGeneration
  );
}

const DEFAULT_DECISION_CHECKPOINT = "laya-multilingual";

/** The learning rate this method and model start from without an RL objective. */
export function sftLearningRate(state: TrainingConfigState): number {
  if (state.trainingMethod === "grpo") return LR_DEFAULT_GRPO;
  if (state.trainingMethod === "preference") return LR_DEFAULT_PREFERENCE;
  return state.trainingMethod === "full"
    ? LR_DEFAULT_FULL
    : (state.trainingMethodProvenance.modelAdapterLearningRate ??
        LR_DEFAULT_LORA);
}

// Saved runs and YAML files carry it, but it is not a model default: switching models keeps it.
function earlyStoppingPatienceFrom(value: unknown): number {
  const patience = Number(value);
  return Number.isFinite(patience) && patience > 0 ? Math.floor(patience) : 0;
}

// evalSteps is left alone: it follows the chosen eval split, not the model.
const GENERIC_MODEL_DEFAULTS = Object.fromEntries(
  MODEL_DEFAULT_STATE_KEYS.filter((key) => key !== "evalSteps").map((key) => [
    key,
    DEFAULT_HYPERPARAMS[key],
  ]),
) as ModelDefaultsPatch;

// No defaults could be loaded to replace the decision recipe, so fall back to the generic ones.
function leaveDecisionWithoutDefaults(
  state: TrainingConfigState,
  method: TrainingMethod,
): Partial<TrainingConfigState> {
  const generic = {
    ...state,
    ...GENERIC_MODEL_DEFAULTS,
    modelType: null,
    trainingMethodProvenance: {
      ...state.trainingMethodProvenance,
      learningRateManuallySet: false,
      modelAdapterLearningRate: null,
    },
  };
  return {
    ...GENERIC_MODEL_DEFAULTS,
    ...buildTrainingMethodPatch(generic, method),
    modelSubfolder: null,
    decisionCheckpoints: null,
    decisionLayout: null,
    settingsBeforeDecision: null,
  };
}

function resolveDecisionSubfolder(
  checkpoints: DecisionCheckpoint[] | null,
  current: string | null,
  keepCurrent: boolean,
): string | null {
  if (!checkpoints || checkpoints.length === 0) {
    return null;
  }
  if (keepCurrent && checkpoints.some((c) => c.subfolder === current)) {
    return current;
  }
  const preferred =
    checkpoints.find((c) => c.name === DEFAULT_DECISION_CHECKPOINT) ??
    checkpoints[0];
  return preferred.subfolder;
}

// streamingCompatiblePatch can silently flip streaming-coupled fields, so toast when it does,
// matching setDatasetStreaming's "tell the user what changed" behavior.
function notifyStreamingCompat(patch: Partial<TrainingConfigState>): void {
  if (patch.datasetStreaming === false) {
    toast.info(
      translate("studio.dataset.streaming.notifications.turnedOffMaxSteps"),
    );
    return;
  }
  const options = formatStreamingDisabledOptions(
    patch.trainOnCompletions === false,
    patch.evalSteps === 0,
  );
  if (options) {
    toast.info(
      translate("studio.dataset.streaming.notifications.adjusted", {
        options,
      }),
    );
  }
}

export const useTrainingConfigStore = create<TrainingConfigStore>()(
  persist(
    (set, get) => {
      const setUserEdit = (
        update:
          | Partial<TrainingConfigState>
          | ((state: TrainingConfigStore) => Partial<TrainingConfigState>),
      ) => {
        set((state) => {
          const patch = typeof update === "function" ? update(state) : update;
          const invariantPatch = datasetSourceInvariantPatch({
            datasetSource: patch.datasetSource ?? state.datasetSource,
            datasetStreaming: patch.datasetStreaming ?? state.datasetStreaming,
          });
          const normalizedPatch = { ...patch, ...invariantPatch };
          if (trainingConfigPatchTouchesModelDefaults(normalizedPatch)) {
            _modelDefaultsEditGeneration += 1;
          }
          return {
            ...normalizedPatch,
            userEditRevision: state.userEditRevision + 1,
          };
        });
      };

      const loadAndApplyModelDefaults = (
        modelName: string,
        options?: {
          applyTrainingDefaults?: boolean;
          keepModelSubfolder?: boolean;
          fillMethodProvenance?: boolean;
          // The model picked before this one: its defaults tell edited values from untouched ones.
          previousDefaults?: Partial<TrainingConfigState> | null;
        },
      ) => {
        const applyTrainingDefaults = options?.applyTrainingDefaults ?? true;
        _modelConfigController?.abort();
        _appliedModelDefaultsKey = null;
        const controller = new AbortController();
        const trainingMethodEditGeneration = _trainingMethodEditGeneration;
        const requestState = get();
        const requestKey = modelDefaultsRequestKey(requestState, modelName);
        const requestedModelDefaultsEditGeneration =
          _modelDefaultsEditGeneration;
        const requestedTargetModulesEditGeneration =
          _targetModulesEditGeneration;
        if (applyTrainingDefaults) {
          _modelDefaultsEditBaseline = {
            modelName,
            editGeneration: requestedModelDefaultsEditGeneration,
            loraParamEditGenerations: { ..._loraParamEditGenerations },
          };
        }
        // A cache restart measures against the original selection's snapshot; false after a reload.
        const requestedSelectionOwnsLoraSnapshot =
          _modelDefaultsEditBaseline?.modelName === modelName;
        const requestedLoraParamEditGenerations =
          requestedSelectionOwnsLoraSnapshot && _modelDefaultsEditBaseline
            ? { ..._modelDefaultsEditBaseline.loraParamEditGenerations }
            : { ..._loraParamEditGenerations };
        const {
          knownCached: requestedKnownCached,
          localPath: requestedLocalPath,
          asDecision: requestedAsDecision,
        } = requestKey;
        const canApplyTrainingDefaults = () =>
          applyTrainingDefaults &&
          _modelDefaultsEditGeneration === requestedModelDefaultsEditGeneration;
        const preferLocalCache =
          requestedKnownCached && Boolean(requestedLocalPath?.trim());
        const requestMatchesSelection = () => {
          const state = get();
          return (
            state.selectedModel === modelName &&
            state.modelKnownCached === requestedKnownCached &&
            state.modelLocalPath === requestedLocalPath
          );
        };
        _modelConfigController = controller;
        set({
          isLoadingModelDefaults: true,
          isCheckingVision: true,
          modelDefaultsError: null,
        });

        void getModelConfig(
          modelName,
          controller.signal,
          requestKey.hfToken || undefined,
          {
            preferLocalCache,
            localPath: preferLocalCache ? requestedLocalPath : null,
            asDecision: requestedAsDecision,
          },
        )
          .then((modelDetails) => {
            if (controller.signal.aborted) return;
            if (!requestMatchesSelection()) return;
            // Answered for the other side of the decision switch.
            if (get().trainAsDecision !== requestedAsDecision) return;
            // A probe that could not read the repo (gated, offline) is asked again on the next visit.
            if (modelDetails.audio_type_known !== false) {
              _appliedModelDefaultsKey = requestKey;
            }

            const isDecision = modelDetails.model_type === "decision";
            const settingsBeforeDecision = get().settingsBeforeDecision;
            // Moving to or from a decision model replaces the whole recipe, even over edits made during the load.
            const recipeChanged = isDecision
              ? !(
                  get().modelDefaultsAppliedFor === modelName &&
                  get().modelType === "decision"
                )
              : settingsBeforeDecision !== null;
            const shouldApplyTrainingDefaults =
              recipeChanged || canApplyTrainingDefaults();
            if (isDecision) {
              const method = get().trainingMethod;
              const methodWasEdited =
                _trainingMethodEditGeneration !== trainingMethodEditGeneration;
              // Clef and LLM decision models have an LLM backbone, so they take QLoRA; Laya is 16-bit only.
              const takesQlora = decisionLayoutHasLlmBackbone(
                modelDetails.decision_layout,
              );
              const keepMethod =
                method === "lora" ||
                (takesQlora && method === "qlora") ||
                (method === "full" && (!recipeChanged || methodWasEdited));
              set({
                ...(keepMethod
                  ? {}
                  : buildTrainingMethodPatch(
                      get(),
                      takesQlora ? "qlora" : "lora",
                    )),
                settingsBeforeDecision: settingsBeforeDecision ?? {
                  trainingMethod: method,
                  datasetStreaming: get().datasetStreaming,
                },
              });
            } else if (settingsBeforeDecision) {
              const restoredMethod = settingsBeforeDecision.trainingMethod;
              set({
                ...(get().trainingMethod !== restoredMethod
                  ? buildTrainingMethodPatch(
                      {
                        ...get(),
                        modelType: null,
                        trainingMethodProvenance: {
                          ...get().trainingMethodProvenance,
                          modelAdapterLearningRate: null,
                        },
                      },
                      restoredMethod,
                    )
                  : {}),
                settingsBeforeDecision: null,
              });
            }

            const shouldApplyCptTargetDefaults =
              applyTrainingDefaults &&
              !shouldApplyTrainingDefaults &&
              get().trainingMethod === "cpt" &&
              _targetModulesEditGeneration ===
                requestedTargetModulesEditGeneration;
            if (shouldApplyTrainingDefaults) {
              _trainOnCompletionsManuallySet = false;
              _trainOnCompletionsExplicitModel = null;
            }

            if (modelDetails.is_lora) {
              // LoRA / CPT can continue from a saved adapter; full finetune and decision
              // adapters cannot (#13140).
              const canContinue =
                isAdapterMethod(get().trainingMethod) &&
                !modelDetails.is_decision;
              // Keep the modality the backend reported even when refusing, so switching the
              // method afterwards still validates the adapter as what it is.
              set({
                ...(!canContinue && shouldApplyTrainingDefaults
                  ? {
                      trainingMethodProvenance: {
                        ...get().trainingMethodProvenance,
                        learningRateManuallySet: false,
                        modelAdapterLearningRate: null,
                      },
                    }
                  : {}),
                modelType: resolveTrainingModelType({
                  modelType: modelDetails.model_type,
                  isEmbedding: !!modelDetails.is_embedding,
                  isDecision: !!modelDetails.is_decision,
                  isVision: modelDetails.is_vision,
                  isAudio: modelDetails.is_audio,
                }),
                decisionLayout: null,
                modelFormat: "adapter",
                isVisionModel: modelDetails.is_vision,
                isEmbeddingModel: !!modelDetails.is_embedding,
                isAudioModel: !!modelDetails.is_audio,
                audioCapabilityUnknown: modelDetails.audio_type_known === false,
                isLoadingModelDefaults: false,
                isCheckingVision: false,
                modelDefaultsError: null,
                modelDefaultsAppliedFor: modelName,
                maxPositionEmbeddings:
                  modelDetails.max_position_embeddings ?? null,
              });
              if (!canContinue) {
                toast.error(translate("studio.modelPicker.cantUseModel"), {
                  description: translate("studio.modelPicker.reasonAdapter"),
                });
              }
              return;
            }

            const modelDefaultsPatch = mapBackendModelConfigToTrainingPatch(
              modelDetails.config,
            );

            // A model-config LR is authoritative so async auto-select won't overwrite it.
            const modelConfigHasLR =
              modelDefaultsPatch.learningRate !== undefined;
            const modelAdapterLearningRate =
              modelDefaultsPatch.learningRate ?? null;

            // YAML LRs are tuned for adapters; full fine-tune uses its own default.
            if (modelConfigHasLR && !isAdapterMethod(get().trainingMethod)) {
              modelDefaultsPatch.learningRate = isDecision
                ? LR_DEFAULT_DECISION_FULL
                : LR_DEFAULT_FULL;
            }

            const isAudio = !!modelDetails.is_audio;
            const isEmbedding = !!modelDetails.is_embedding;
            const inferredModelType = resolveTrainingModelType({
              modelType: modelDetails.model_type,
              isEmbedding,
              isDecision,
              isVision: modelDetails.is_vision,
              isAudio: modelDetails.is_audio,
            });
            const toggleState = {
              ...get(),
              isVisionModel: modelDetails.is_vision,
              isAudioModel: isAudio,
              isEmbeddingModel: isEmbedding,
              modelType: inferredModelType,
            };
            // Shipped model recipes are recommendations, not an explicit user opting out.
            Object.assign(modelDefaultsPatch, trainingToggleDefaults({
              ...toggleState, trainingMethod: "qlora", datasetFormat: "auto", datasetStreaming: false,
            }));
            const patch: ModelDefaultsPatch = shouldApplyTrainingDefaults ? {
              ...modelDefaultsPatch,
              ...resolveTrainingToggleDefaults(toggleState),
            } : {};
            const decisionCheckpoints = isDecision
              ? (modelDetails.decision_checkpoints ?? null)
              : null;
            const modelSubfolder = resolveDecisionSubfolder(
              decisionCheckpoints,
              get().modelSubfolder,
              !recipeChanged || options?.keepModelSubfolder === true,
            );

            const modelSizeBytes = modelDetails.model_size_bytes;
            const autoSelectionPromise =
              !isDecision &&
              shouldApplyTrainingDefaults &&
              typeof modelSizeBytes === "number" &&
              modelSizeBytes > 0 &&
              get().trainingMethod !== "cpt"
                ? selectTrainingMethodForHardware(
                    modelSizeBytes,
                    patch.contextLength ?? get().contextLength,
                    controller.signal,
                    modelDetails.bnb_4bit === true,
                  )
                : null;

            // Preserve CPT hyperparams: YAML adapter defaults are tuned for standard LoRA.
            const cptTargetModules =
              modelDefaultsPatch.targetModules ?? get().targetModules;
            const cptDefaultsPatch = getCptModelDefaultsPatch(cptTargetModules);
            const cptOverrides =
              shouldApplyTrainingDefaults && get().trainingMethod === "cpt"
                ? cptDefaultsPatch
                : {};
            const cptTargetOverrides = shouldApplyCptTargetDefaults
              ? { targetModules: cptDefaultsPatch.targetModules }
              : {};
            // Pinned to what cptDefaultsPatch resolved from, so the summary reproduces the live set.
            const cptBaselineOverride = {
              targetModules: [...cptTargetModules],
            };
            const modelDefaultsBaseline = {
              ...modelDefaultsPatch,
              ...(get().trainingMethod === "cpt" ? cptBaselineOverride : {}),
            };
            const advancedSettingsBaseline =
              get().advancedSettingsBaseline ?? modelDefaultsBaseline;
            const deferredCompletionDefault =
              !shouldApplyTrainingDefaults &&
              get().trainOnCompletionsDefaultPendingFor === modelName
                ? {
                    trainOnCompletions:
                      resolveDeferredTrainOnCompletionsDefault({
                        currentValue: get().trainOnCompletions,
                        datasetFormat: get().datasetFormat,
                        datasetStreaming: get().datasetStreaming,
                        isEmbeddingModel: isEmbedding,
                        modelDefault: modelDefaultsPatch.trainOnCompletions,
                        trainingMethod: get().trainingMethod,
                      }),
                    trainOnCompletionsDefaultPendingFor: null,
                  }
                : {};

            // Per field, so editing the rank does not freeze alpha and variant.
            const loraParamUnedited = (key: LoraParamKey): boolean =>
              _loraParamEditGenerations[key] ===
              requestedLoraParamEditGenerations[key];
            const inCpt = get().trainingMethod === "cpt";
            // Gated separately, or a target edit strands the LoRA slots.
            const cptTargetProvenanceRefresh =
              inCpt && modelDefaultsPatch.targetModules !== undefined
                ? {
                    targetModulesBeforeCpt: [
                      ...modelDefaultsPatch.targetModules,
                    ],
                  }
                : {};
            const cptLoraProvenanceRefresh = inCpt
              ? {
                  ...(loraParamUnedited("loraRank") &&
                  modelDefaultsPatch.loraRank !== undefined
                    ? { loraRankBeforeCpt: modelDefaultsPatch.loraRank }
                    : {}),
                  ...(loraParamUnedited("loraAlpha") &&
                  modelDefaultsPatch.loraAlpha !== undefined
                    ? { loraAlphaBeforeCpt: modelDefaultsPatch.loraAlpha }
                    : {}),
                  ...(loraParamUnedited("loraVariant") &&
                  modelDefaultsPatch.loraVariant !== undefined
                    ? { loraVariantBeforeCpt: modelDefaultsPatch.loraVariant }
                    : {}),
                }
              : {};
            const cptCompletionProvenanceRefresh =
              inCpt && modelDefaultsPatch.trainOnCompletions !== undefined
                ? {
                    trainOnCompletionsBeforeCpt:
                      modelDefaultsPatch.trainOnCompletions,
                  }
                : {};
            const cptProvenanceRefresh = {
              ...cptTargetProvenanceRefresh,
              ...cptLoraProvenanceRefresh,
              ...cptCompletionProvenanceRefresh,
            };
            const cptFallbackProvenanceRefresh = {
              ...(shouldApplyCptTargetDefaults
                ? cptTargetProvenanceRefresh
                : {}),
              ...(requestedSelectionOwnsLoraSnapshot
                ? cptLoraProvenanceRefresh
                : {}),
              // Fill only: a value captured on entering CPT is the user's, not a default.
              ...(requestedSelectionOwnsLoraSnapshot &&
              !(
                _trainOnCompletionsManuallySet &&
                _trainOnCompletionsExplicitModel === modelName
              ) &&
              get().trainingMethodProvenance.trainOnCompletionsBeforeCpt ===
                null
                ? cptCompletionProvenanceRefresh
                : {}),
            };

            // Model YAML LRs are SFT-tuned; keep the RL objective's rate.
            const objective = effectiveTrainingObjective({
              ...get(),
              modelType: inferredModelType,
              isEmbeddingModel: isEmbedding,
              isVisionModel: !!modelDetails.is_vision,
            });
            const rlLearningRate =
              shouldApplyTrainingDefaults && !isDecision && objective !== "sft"
                ? { learningRate: RL_LEARNING_RATES[objective] }
                : {};
            // Fill a copied CPT run's missing history, but preserve values captured by
            // any method transition the user made while this request was pending.
            // A switch from Full or CPT to LoRA/QLoRA made before this response used the generic rate: give it the recipe's.
            const { trainingMethodProvenance: liveProvenance } = get();
            const lateAdapterLearningRate =
              options?.fillMethodProvenance &&
              modelAdapterLearningRate !== null &&
              liveProvenance.modelAdapterLearningRate === null &&
              !liveProvenance.learningRateManuallySet &&
              (requestState.trainingMethod === "full" || requestState.trainingMethod === "cpt") &&
              (get().trainingMethod === "lora" || get().trainingMethod === "qlora") &&
              get().learningRate === LR_DEFAULT_LORA
                ? { learningRate: modelAdapterLearningRate }
                : {};
            const fallbackProvenanceRefresh = options?.fillMethodProvenance
              ? {
                  modelAdapterLearningRate,
                  ...(requestState.trainingMethod === "cpt" &&
                  _trainingMethodEditGeneration === trainingMethodEditGeneration
                    ? cptProvenanceRefresh
                    : {}),
                }
              : cptFallbackProvenanceRefresh;

            const nextStreamingState = {
              ...get(),
              ...patch,
              ...cptOverrides,
              ...deferredCompletionDefault,
              datasetStreaming: true,
            };
            const restoreStreaming =
              !isDecision &&
              get().trainingObjective === "sft" &&
              settingsBeforeDecision?.datasetStreaming === true &&
              nextStreamingState.datasetSource === "huggingface" &&
              nextStreamingState.maxSteps > 0;

            const appliedDefaults = { ...patch, ...cptOverrides };
            const replacedEdits = shouldApplyTrainingDefaults
              ? replacedModelDefaultEdits(
                  options?.previousDefaults ?? null,
                  get(),
                  appliedDefaults,
                )
              : [];
            if (shouldApplyTrainingDefaults) {
              _lastAppliedModelDefaults = appliedDefaults;
            }
            if (replacedEdits.length > 0) {
              toast.info(
                translate("studio.params.modelDefaultsReplacedEdits", {
                  // A repo id or a local folder: the last segment, not a long host path.
                  model: modelName.split(/[\\/]/).filter(Boolean).pop() ?? modelName,
                  fields: replacedEdits
                    .map((key) => translate(MODEL_DEFAULT_NOTICE_LABELS[key]))
                    .join(", "),
                }),
              );
            }

            set({
              ...patch,
              ...rlLearningRate,
              ...cptOverrides,
              ...cptTargetOverrides,
              ...deferredCompletionDefault,
              ...lateAdapterLearningRate,
              ...(isDecision
                ? { datasetStreaming: false, trainingObjective: "sft" as const }
                : {}),
              ...(restoreStreaming
                ? {
                    ...streamingCompatiblePatch(nextStreamingState),
                    datasetStreaming: true,
                    isDatasetImage: null,
                    datasetTotalRows: null,
                    isDatasetAudio: false,
                    datasetCheckFailed: false,
                  }
                : {}),
              ...(shouldApplyTrainingDefaults
                ? {
                    trainingMethodProvenance: {
                      ...get().trainingMethodProvenance,
                      learningRateManuallySet: false,
                      modelAdapterLearningRate,
                      ...cptProvenanceRefresh,
                    },
                  }
                : Object.keys(fallbackProvenanceRefresh).length > 0
                  ? {
                      trainingMethodProvenance: {
                        ...get().trainingMethodProvenance,
                        ...fallbackProvenanceRefresh,
                      },
                    }
                  : {}),
              advancedSettingsBaseline: shouldApplyTrainingDefaults
                ? modelDefaultsBaseline
                : shouldApplyCptTargetDefaults
                  ? {
                      ...advancedSettingsBaseline,
                      targetModules: [...cptTargetModules],
                    }
                  : advancedSettingsBaseline,
              modelType: inferredModelType,
              modelSubfolder,
              decisionCheckpoints,
              decisionLayout: isDecision
                ? (modelDetails.decision_layout ?? "laya")
                : null,
              // Asked for a decision model the backend cannot make one of (audio, embeddings).
              ...(requestedAsDecision && !isDecision
                ? { trainAsDecision: false }
                : {}),
              isVisionModel: modelDetails.is_vision,
              isEmbeddingModel: isEmbedding,
              isAudioModel: isAudio,
              audioCapabilityUnknown: modelDetails.audio_type_known === false,
              isLoadingModelDefaults: autoSelectionPromise !== null,
              isCheckingVision: false,
              modelDefaultsError: null,
              modelDefaultsAppliedFor: modelName,
              ...(shouldApplyTrainingDefaults
                ? { trainOnCompletionsDefaultPendingFor: null }
                : {}),
              maxPositionEmbeddings:
                modelDetails.max_position_embeddings ?? null,
              trainingGguf: modelDetails.training_gguf_file
                ? {
                    model: modelName,
                    file: modelDetails.training_gguf_file,
                    quant: modelDetails.training_gguf_quant ?? null,
                  }
                : null,
              modelLoadRepos: {
                model: modelName,
                in4Bit: modelDetails.load_repo_4bit ?? null,
                in16Bit: modelDetails.load_repo_16bit ?? null,
              },
            });
            if (restoreStreaming) {
              trainingDatasetCacheRejections.reset(get().dataset);
              recheckSelectedDatasetForStreamingMode(true);
            }

            if (autoSelectionPromise) {
              void autoSelectionPromise.then((method) => {
                if (controller.signal.aborted || !requestMatchesSelection()) {
                  return;
                }
                const methodWasEdited =
                  _trainingMethodEditGeneration !==
                  trainingMethodEditGeneration;
                if (
                  !method ||
                  methodWasEdited ||
                  !canApplyTrainingDefaults() ||
                  get().trainingMethod === "cpt"
                ) {
                  set({ isLoadingModelDefaults: false });
                  return;
                }
                // An RL choice the model cannot use (embeddings, audio) leaves the run on SFT.
                const currentObjective = effectiveTrainingObjective(get());
                const lrPatch =
                  get().trainingMethodProvenance.learningRateManuallySet ||
                  (modelConfigHasLR && currentObjective === "sft")
                    ? {}
                    : {
                        learningRate:
                          currentObjective !== "sft"
                            ? RL_LEARNING_RATES[currentObjective]
                            : method === "full"
                              ? LR_DEFAULT_FULL
                              : LR_DEFAULT_LORA,
                      };
                const transition =
                  method !== get().trainingMethod
                    ? buildTrainingMethodPatch(get(), method)
                    : {};
                set({
                  ...transition,
                  trainingMethod: method,
                  ...lrPatch,
                  isLoadingModelDefaults: false,
                });
              });
            }
          })
          .catch((error) => {
            if (controller.signal.aborted) return;
            if (!requestMatchesSelection()) return;

            const { settingsBeforeDecision } = get();
            set({
              isLoadingModelDefaults: false,
              modelDefaultsError:
                error instanceof Error
                  ? error.message
                  : "Failed to load model defaults",
              ...(canApplyTrainingDefaults()
                ? { visionImageSize: DEFAULT_HYPERPARAMS.visionImageSize }
                : {}),
              ...(settingsBeforeDecision && get().modelType !== "decision"
                ? leaveDecisionWithoutDefaults(
                    get(),
                    settingsBeforeDecision.trainingMethod,
                  )
                : {}),
              // The decision switch only holds once the backend answered for it.
              ...(requestedAsDecision && get().modelType !== "decision"
                ? { trainAsDecision: false }
                : {}),
            });

            if (preferLocalCache) {
              set({ isCheckingVision: false });
              return;
            }

            // Pass the token so a gated/private VLM classifies right.
            void checkVisionModel(modelName, getHfToken() || undefined)
              .then((isVision) => {
                if (controller.signal.aborted || !requestMatchesSelection()) {
                  return;
                }
                const state = get();
                set({
                  modelType: inferTrainingModelTypeFromFlags({
                    isEmbedding: state.isEmbeddingModel,
                    isDecision: state.modelType === "decision",
                    isAudio: state.isAudioModel,
                    isVision,
                  }),
                  isVisionModel: isVision,
                  isCheckingVision: false,
                });
              })
              .catch(() => {
                if (controller.signal.aborted || !requestMatchesSelection()) {
                  return;
                }
                set({ isCheckingVision: false });
              });
          });
      };

      const runDatasetCheck = (
        datasetName: string,
        split: string,
        options?: { preferLocalCache?: boolean },
      ) => {
        _datasetCheckController?.abort();
        const controller = new AbortController();
        _datasetCheckController = controller;
        set({ isCheckingDataset: true });

        const state = get();
        const isHfSelection =
          state.datasetSource === "huggingface" &&
          state.dataset === datasetName;
        const requestedPreferLocalCache =
          options?.preferLocalCache ??
          (isHfSelection && state.datasetKnownCached);
        const preferLocalCache =
          requestedPreferLocalCache && !state.datasetStreaming;
        const requestedCacheIdentity =
          isHfSelection && preferLocalCache
            ? createDatasetCacheUsabilityIdentity({
                dataset: datasetName,
                cachePath: state.datasetLocalPath,
                subset: state.datasetSubset,
                split,
                streaming: state.datasetStreaming,
              })
            : null;
        const requestedCacheValidation = requestedCacheIdentity
          ? trainingDatasetCacheRejections.beginValidation(
              requestedCacheIdentity,
            )
          : null;
        checkDatasetFormat({
          datasetName,
          hfToken: getHfToken() || null,
          subset: state.datasetSubset,
          split,
          isVlm: state.isVisionModel,
          preferLocalCache,
          localPath:
            isHfSelection && preferLocalCache ? state.datasetLocalPath : null,
          signal: controller.signal,
        })
          .then((res) => {
            if (controller.signal.aborted) return;
            const isImage = !!res.is_image;
            const isAudio = !!res.is_audio;
            const current = get();
            const streamingDisabled =
              current.datasetStreaming && (isImage || isAudio);
            const updates: Partial<TrainingConfigState> = {
              isDatasetImage: isImage,
              isDatasetAudio: isAudio,
              datasetTotalRows:
                typeof res.total_rows === "number" && res.total_rows > 0
                  ? res.total_rows
                  : null,
              isCheckingDataset: false,
              datasetCheckFailed: false,
              ...(streamingDisabled ? { datasetStreaming: false } : {}),
            };
            if (!_trainOnCompletionsManuallySet) {
              const { isVisionModel, isAudioModel } = current;
              if (isAudioModel && !isVisionModel) {
                updates.trainOnCompletions = false;
              }
              if (updates.trainOnCompletions === false) {
                updates.trainingMethodProvenance = {
                  ...current.trainingMethodProvenance,
                  trainOnCompletionsBeforeCpt: false,
                };
              }
            }
            Object.assign(updates, resolveTrainingToggleDefaults({ ...current, ...updates }));
            set(updates);
            if (streamingDisabled) {
              toast.info(
                translate(
                  "studio.dataset.streaming.notifications.disabledForDetectedModality",
                ),
              );
              recheckSelectedDatasetForStreamingMode(false);
            }
          })
          .catch((error) => {
            if (controller.signal.aborted) return;
            if (
              requestedCacheIdentity &&
              requestedCacheValidation &&
              isMissingLocalDatasetCacheError(error)
            ) {
              const current = get();
              const currentCacheIdentity =
                current.datasetSource === "huggingface" &&
                current.dataset === datasetName &&
                current.datasetKnownCached
                  ? createDatasetCacheUsabilityIdentity({
                      dataset: datasetName,
                      cachePath: current.datasetLocalPath,
                      subset: current.datasetSubset,
                      split: current.datasetSplit,
                      streaming: current.datasetStreaming,
                    })
                  : null;
              if (
                !currentCacheIdentity ||
                !datasetCacheUsabilityIdentitiesEqual(
                  currentCacheIdentity,
                  requestedCacheIdentity,
                )
              ) {
                return;
              }
              if (
                !trainingDatasetCacheRejections.rejectValidation(
                  requestedCacheValidation,
                )
              ) {
                if (
                  _datasetCheckController === controller &&
                  claimDatasetCacheRecheck(
                    datasetCacheRecheckKey({
                      dataset: datasetName,
                      subset: requestedCacheIdentity.subset,
                      split,
                      streaming: requestedCacheIdentity.streaming,
                    }),
                  )
                ) {
                  runDatasetCheck(datasetName, split, {
                    preferLocalCache: true,
                  });
                  return;
                }
                // Retry budget spent: resolve remotely rather than spin on a churning cache.
                set({
                  datasetKnownCached: false,
                  datasetLocalPath: null,
                  browseDatasetSelection:
                    createHfBrowseDatasetSelection(datasetName),
                });
                runDatasetCheck(datasetName, split, {
                  preferLocalCache: false,
                });
                return;
              }
              set({
                datasetKnownCached: false,
                datasetLocalPath: null,
                browseDatasetSelection:
                  createHfBrowseDatasetSelection(datasetName),
              });
              runDatasetCheck(datasetName, split, {
                preferLocalCache: false,
              });
              return;
            }
            if (
              error instanceof DatasetFormatError &&
              error.status === 404 &&
              clearDeletedDataset(datasetName)
            ) {
              toast.error(error.message);
              return;
            }
            set({
              isDatasetImage: null,
              datasetTotalRows: null,
              isDatasetAudio: false,
              isCheckingDataset: false,
              datasetCheckFailed: true,
            });
          });
      };

      const recheckSelectedDatasetForStreamingMode = (
        datasetStreaming: boolean,
      ) => {
        const state = get();
        if (state.datasetSource !== "huggingface" || !state.dataset) {
          return;
        }
        if (requiresExplicitCachedDatasetSplit(state)) {
          return;
        }
        runDatasetCheck(state.dataset, state.datasetSplit || "train", {
          preferLocalCache: !datasetStreaming && state.datasetKnownCached,
        });
      };

      const resetDatasetState = (): Partial<TrainingConfigStore> => ({
        datasetSubset: null,
        datasetSplit: null,
        datasetEvalSplit: null,
        manualDatasetOptionsValid: true,
        datasetManualMapping: emptyManualMapping(),
        rlRoleMapping: {},
        datasetSystemPrompt: "",
        datasetLabelMapping: {},
        datasetAdvisorNotification: null,
        datasetSliceStart: null,
        datasetSliceEnd: null,
        uploadedEvalFile: null,
        isDatasetImage: null,
        datasetTotalRows: null,
        isDatasetAudio: false,
        isCheckingDataset: false,
        datasetCheckFailed: false,
      });

      const selectHfDatasetInternal = (
        dataset: string | null,
        options?: DatasetCacheReferenceOptions,
      ) => {
        const datasetId = dataset?.trim() || null;
        trainingDatasetCacheRejections.reset();
        _datasetCheckController?.abort();
        _datasetCheckController = null;
        _trainOnCompletionsManuallySet = false;
        const browseDatasetSelection = createHfBrowseDatasetSelection(
          datasetId,
          options,
        );
        setUserEdit({
          datasetSource: "huggingface",
          browseDatasetSelection,
          dataset: datasetId,
          uploadedFile: null,
          ...resetDatasetState(),
          datasetKnownCached: browseDatasetSelection.knownCached,
          datasetLocalPath: browseDatasetSelection.localPath,
          ...datasetSelectionStreamingPatch(browseDatasetSelection, options),
        });
        if (datasetId && !requiresExplicitCachedDatasetSplit(get())) {
          runDatasetCheck(datasetId, "train");
        }
      };

      const selectLocalDatasetInternal = (uploadedFile: string | null) => {
        trainingDatasetCacheRejections.reset();
        _datasetCheckController?.abort();
        _datasetCheckController = null;
        _trainOnCompletionsManuallySet = false;
        setUserEdit({
          datasetSource: "upload",
          browseDatasetSelection:
            createUploadBrowseDatasetSelection(uploadedFile),
          dataset: null,
          uploadedFile,
          ...resetDatasetState(),
          datasetKnownCached: false,
          datasetLocalPath: null,
        });
        if (uploadedFile) {
          runDatasetCheck(uploadedFile, "train");
        }
      };

      const selectS3SourceInternal = () => {
        trainingDatasetCacheRejections.reset();
        _datasetCheckController?.abort();
        _datasetCheckController = null;
        _trainOnCompletionsManuallySet = false;
        const state = get();
        const browseDatasetSelection =
          state.datasetSource === "s3"
            ? state.browseDatasetSelection
            : state.datasetSource === "upload"
              ? createUploadBrowseDatasetSelection(state.uploadedFile)
              : createHfBrowseDatasetSelection(state.dataset, {
                  knownCached: state.datasetKnownCached,
                  localPath: state.datasetLocalPath,
                });
        setUserEdit({
          datasetSource: "s3",
          browseDatasetSelection,
          dataset: null,
          uploadedFile: null,
          ...resetDatasetState(),
          datasetKnownCached: false,
          datasetLocalPath: null,
        });
      };

      const restoreBrowseDatasetSourceInternal = () => {
        const selection = get().browseDatasetSelection;
        if (selection.source === "upload") {
          selectLocalDatasetInternal(selection.uploadedFile);
          return;
        }
        selectHfDatasetInternal(selection.dataset, {
          knownCached: selection.knownCached,
          localPath: selection.localPath,
        });
      };

      const selectModelInternal = (
        selectedModel: string | null,
        modelType: ModelType | null,
        options?: TrainingModelSelectionOptions,
      ) => {
        const currentState = get();
        const effectiveModelType = modelType ?? currentState.modelType;
        const previousModel = currentState.selectedModel;
        const nextKnownCached = selectedModel
          ? (options?.knownCached ?? false)
          : false;
        const nextLocalPath = selectedModel
          ? (options?.localPath ?? null)
          : null;
        const selectionChanged =
          selectedModel !== previousModel ||
          currentState.modelKnownCached !== nextKnownCached ||
          currentState.modelLocalPath !== nextLocalPath;
        const previousAdapterFormat =
          !selectionChanged && currentState.modelFormat === "adapter"
            ? currentState.modelFormat
            : null;
        const patch: {
          selectedModel: string | null;
          modelDefaultsError: null;
          modelKnownCached: boolean;
          modelLocalPath: string | null;
          modelFormat: TrainingConfigState["modelFormat"];
          modelType?: ModelType;
          visionImageSize?: number | null;
          trustRemoteCode?: boolean;
          approvedRemoteCodeFingerprint?: string | null;
          isVisionModel?: boolean;
          isAudioModel?: boolean;
          audioCapabilityUnknown?: boolean;
          isEmbeddingModel?: boolean;
          modelDefaultsAppliedFor?: string | null;
          advancedSettingsBaseline?: null;
          trainOnCompletionsDefaultPendingFor?: null;
          trainingToggleChoices?: TrainingConfigState["trainingToggleChoices"];
          packing?: boolean;
          trainOnCompletions?: boolean;
          trainingMethodProvenance?: TrainingConfigState["trainingMethodProvenance"];
        } = {
          selectedModel,
          modelDefaultsError: null,
          modelKnownCached: nextKnownCached,
          modelLocalPath: nextLocalPath,
          modelFormat: selectedModel
            ? (options?.modelFormat ?? previousAdapterFormat)
            : null,
        };
        if (effectiveModelType) {
          patch.modelType = effectiveModelType;
        }
        if (selectionChanged) {
          patch.trainingToggleChoices = selectedModel !== previousModel ? {} : currentState.trainingToggleChoices;
          patch.visionImageSize = DEFAULT_HYPERPARAMS.visionImageSize;
          patch.trustRemoteCode = false;
          patch.approvedRemoteCodeFingerprint = null;
          patch.isVisionModel =
            options?.isVision ?? effectiveModelType === "vision";
          patch.audioCapabilityUnknown = false;
          patch.isAudioModel =
            options?.isAudio ?? effectiveModelType === "audio";
          patch.isEmbeddingModel =
            options?.isEmbedding ?? effectiveModelType === "embeddings";
          patch.modelDefaultsAppliedFor = null;
          patch.advancedSettingsBaseline = null;
          patch.trainOnCompletionsDefaultPendingFor = null;
          patch.trainingMethodProvenance = {
            ...currentState.trainingMethodProvenance,
            trainOnCompletionsBeforeCpt: null,
          };
        }
        if (selectionChanged) Object.assign(patch, resolveTrainingToggleDefaults({ ...currentState, ...patch }));
        setUserEdit(patch);
        if (
          selectionChanged &&
          patch.modelFormat === "gguf" &&
          get().trainingMethod !== "lora"
        ) {
          get().setTrainingMethod("lora");
        }
        if (selectedModel && selectedModel !== previousModel) {
          // As the notebooks do: the base-model GRPO notebook (Qwen3 4B Base) uses the reasoning
          // format, the instruct ones do not. Still the user's switch after the pick.
          const reasoning = isBaseModelName(selectedModel);
          if (reasoning !== get().grpoReasoningFormat) {
            get().setGrpoReasoningFormat(reasoning);
          }
        }

        if (!selectedModel) {
          _modelConfigController?.abort();
          _modelConfigController = null;
          set({
            isCheckingVision: false,
            isVisionModel: false,
            isEmbeddingModel: false,
            isAudioModel: false,
            audioCapabilityUnknown: false,
            isDatasetAudio: false,
            isLoadingModelDefaults: false,
            modelDefaultsError: null,
            modelDefaultsAppliedFor: null,
            advancedSettingsBaseline: null,
            trainOnCompletionsDefaultPendingFor: null,
          });
          return;
        }

        const shouldLoadDefaults =
          selectionChanged || get().modelDefaultsAppliedFor !== selectedModel;
        if (shouldLoadDefaults) {
          void loadAndApplyModelDefaults(selectedModel, {
            previousDefaults:
              selectionChanged && previousModel ? _lastAppliedModelDefaults : null,
          });
        }
      };

      return {
        ...initialTrainingConfigState,
        setSelectedModel: (selectedModel) => {
          selectModelInternal(selectedModel, null);
        },
        selectTrainingModel: (selectedModel, modelType, options) => {
          selectModelInternal(selectedModel, modelType, options);
        },
        setSelectedModelCacheReference: (model, options) => {
          const state = get();
          if (state.selectedModel !== model) return;
          const cacheReferenceChanged =
            !state.modelKnownCached ||
            state.modelLocalPath !== options.localPath;
          set({
            modelKnownCached: true,
            modelLocalPath: options.localPath,
            modelFormat: options.modelFormat,
          });
          if (cacheReferenceChanged) {
            void loadAndApplyModelDefaults(model, {
              applyTrainingDefaults: canReapplyModelDefaults(model),
            });
          }
        },
        clearSelectedModelCacheReference: (model, localPath) => {
          const state = get();
          if (
            !cacheReferenceMatchesSelection({
              currentId: state.selectedModel,
              expectedId: model,
              knownCached: state.modelKnownCached,
              currentLocalPath: state.modelLocalPath,
              expectedLocalPath: localPath,
            })
          ) {
            return;
          }
          set({
            modelKnownCached: false,
            modelLocalPath: null,
            modelFormat: null,
          });
          void loadAndApplyModelDefaults(model, {
            applyTrainingDefaults: canReapplyModelDefaults(model),
          });
        },
        clearSelectedDatasetCacheReference: (dataset, localPath) => {
          const state = get();
          if (state.datasetSource !== "huggingface") return;
          if (
            !cacheReferenceMatchesSelection({
              currentId: state.dataset,
              expectedId: dataset,
              knownCached: state.datasetKnownCached,
              currentLocalPath: state.datasetLocalPath,
              expectedLocalPath: localPath,
            })
          ) {
            return;
          }
          set({
            datasetKnownCached: false,
            datasetLocalPath: null,
            browseDatasetSelection: createHfBrowseDatasetSelection(dataset),
          });
          runDatasetCheck(dataset, get().datasetSplit || "train", {
            preferLocalCache: false,
          });
        },
        setSelectedDatasetCacheReference: (dataset, localPath) => {
          const state = get();
          if (
            state.datasetSource !== "huggingface" ||
            state.dataset !== dataset
          ) {
            return;
          }
          const cacheReferenceChanged =
            !state.datasetKnownCached || state.datasetLocalPath !== localPath;
          set({
            datasetKnownCached: true,
            datasetLocalPath: localPath,
            browseDatasetSelection: createHfBrowseDatasetSelection(dataset, {
              knownCached: true,
              localPath,
            }),
            ...(cacheReferenceChanged && !state.datasetStreaming
              ? {
                  isDatasetImage: null,
                  datasetTotalRows: null,
                  isDatasetAudio: false,
                  datasetCheckFailed: false,
                }
              : {}),
          });
          if (cacheReferenceChanged && !state.datasetStreaming) {
            recheckSelectedDatasetForStreamingMode(false);
          }
        },
        ensureModelDefaultsLoaded: () => {
          const state = get();
          if (!state.selectedModel) return;
          if (state.isLoadingModelDefaults) return;
          if (
            state.modelDefaultsAppliedFor === state.selectedModel &&
            state.modelDefaultsError === null &&
            modelDefaultsRequestKeysEqual(
              _appliedModelDefaultsKey,
              modelDefaultsRequestKey(state, state.selectedModel),
            )
          ) {
            return;
          }
          const defaultsAlreadyApplied =
            state.modelDefaultsAppliedFor === state.selectedModel;
          void loadAndApplyModelDefaults(state.selectedModel, {
            applyTrainingDefaults:
              !defaultsAlreadyApplied ||
              canReapplyModelDefaults(state.selectedModel),
          });
        },
        setModelSubfolder: (modelSubfolder) => setUserEdit({ modelSubfolder }),
        setTrainAsDecision: (trainAsDecision) => {
          if (get().trainAsDecision === trainAsDecision) return;
          set({ trainAsDecision });
          const { selectedModel } = get();
          // Reloading the model's defaults switches the whole recipe, as picking a Laya model does.
          if (selectedModel) void loadAndApplyModelDefaults(selectedModel);
        },
        setProjectName: (projectName) => setUserEdit({ projectName }),
        setTrainingMethod: (trainingMethod) => {
          _trainingMethodEditGeneration += 1;
          const state = get();
          const patch = buildTrainingMethodPatch(state, trainingMethod);
          if (
            state.trainingMethod !== "cpt" &&
            trainingMethod === "cpt" &&
            state.selectedModel !== null &&
            _trainOnCompletionsExplicitModel === state.selectedModel &&
            patch.trainingMethodProvenance
          ) {
            patch.trainingMethodProvenance.trainOnCompletionsBeforeCpt =
              state.trainOnCompletions;
          }
          // An RL objective keeps its own learning rate; the method's rate is an SFT default.
          const effective = effectiveTrainingObjective(state);
          const rlObjective =
            !methodSetsObjective(trainingMethod) &&
            effective !== "sft" &&
            !state.trainingMethodProvenance.learningRateManuallySet
              ? effective
              : null;
          setUserEdit({
            ...patch,
            ...(patch.trainOnCompletions !== undefined
              ? { trainOnCompletionsDefaultPendingFor: null }
              : {}),
            ...(methodSetsObjective(trainingMethod)
              ? { trainingObjective: "sft" }
              : {}),
            ...(rlObjective
              ? { learningRate: RL_LEARNING_RATES[rlObjective] }
              : {}),
          });
        },
        selectHfDataset: selectHfDatasetInternal,
        selectLocalDataset: selectLocalDatasetInternal,
        selectS3Source: selectS3SourceInternal,
        restoreBrowseDatasetSource: () => {
          if (get().datasetSource !== "s3") return;
          restoreBrowseDatasetSourceInternal();
        },
        setDatasetFormat: (datasetFormat) =>
          setUserEdit((state) => {
            if (state.trainingMethod === "cpt") {
              if (isRawTextDatasetFormat(datasetFormat)) {
                return {
                  datasetFormat: "raw",
                  trainOnCompletions: false,
                  trainOnCompletionsDefaultPendingFor: null,
                  trainingMethodProvenance: {
                    ...state.trainingMethodProvenance,
                    datasetFormatBeforeCpt: null,
                  },
                };
              }
              return {
                datasetFormat: "raw",
                trainOnCompletions: false,
                trainOnCompletionsDefaultPendingFor: null,
              };
            }

            return {
              datasetFormat,
              trainOnCompletions: isRawTextDatasetFormat(datasetFormat)
                ? false
                : resolveTrainingToggleDefaults({ ...state, datasetFormat }).trainOnCompletions,
              ...(isRawTextDatasetFormat(datasetFormat)
                ? { trainOnCompletionsDefaultPendingFor: null }
                : {}),
            };
          }),
        setDataset: (dataset) => {
          const datasetId = dataset?.trim() || null;
          trainingDatasetCacheRejections.reset();
          _datasetCheckController?.abort();
          _datasetCheckController = null;
          _trainOnCompletionsManuallySet = false;
          setUserEdit((state) => ({
            dataset: datasetId,
            datasetKnownCached: false,
            datasetLocalPath: null,
            browseDatasetSelection:
              state.datasetSource === "huggingface"
                ? createHfBrowseDatasetSelection(datasetId)
                : state.browseDatasetSelection,
            datasetSubset: null,
            datasetSplit: null,
            datasetEvalSplit: null,
            manualDatasetOptionsValid: true,
            datasetManualMapping: emptyManualMapping(),
            rlRoleMapping: {},
            datasetSliceStart: null,
            datasetSliceEnd: null,
            isDatasetImage: null,
            datasetTotalRows: null,
            isDatasetAudio: false,
            isCheckingDataset: false,
            datasetCheckFailed: false,
          }));
          if (datasetId) {
            runDatasetCheck(datasetId, "train");
          }
        },
        setDatasetSubset: (datasetSubset) => {
          const state = get();
          if (
            state.datasetSubset !== datasetSubset ||
            state.datasetSplit !== null
          ) {
            trainingDatasetCacheRejections.reset(state.dataset);
          }
          _datasetCheckController?.abort();
          _datasetCheckController = null;
          _trainOnCompletionsManuallySet = false;
          setUserEdit({
            datasetSubset,
            datasetSplit: null,
            datasetEvalSplit: null,
            manualDatasetOptionsValid: true,
            datasetManualMapping: emptyManualMapping(),
            rlRoleMapping: {},
            isDatasetImage: null,
            datasetTotalRows: null,
            isDatasetAudio: false,
            isCheckingDataset: false,
          });
        },
        setDatasetSplit: (datasetSplit) => {
          const state = get();
          if (state.datasetSplit !== datasetSplit) {
            trainingDatasetCacheRejections.reset(state.dataset);
          }
          const nextState = { ...state, datasetSplit };
          const streamingPatch = streamingCompatiblePatch(nextState);
          setUserEdit({
            datasetSplit,
            datasetManualMapping: emptyManualMapping(),
            isDatasetImage: null,
            datasetTotalRows: null,
            isDatasetAudio: false,
            isCheckingDataset: false,
            ...streamingPatch,
          });
          notifyStreamingCompat(streamingPatch);

          const datasetName =
            state.datasetSource === "huggingface"
              ? state.dataset
              : state.uploadedFile;
          if (!datasetName) return;
          if (requiresExplicitCachedDatasetSplit({ ...state, datasetSplit })) {
            return;
          }

          runDatasetCheck(datasetName, datasetSplit || "train");
        },
        ensureDatasetChecked: () => {
          const state = get();
          if (state.isCheckingDataset) return;
          if (state.isDatasetImage !== null) return;

          const datasetName =
            state.datasetSource === "huggingface"
              ? state.dataset
              : state.uploadedFile;
          if (!datasetName) return;
          if (requiresExplicitCachedDatasetSplit(state)) {
            return;
          }

          const split = state.datasetSplit || "train";
          runDatasetCheck(datasetName, split);
        },
        setDatasetEvalSplit: (datasetEvalSplit) => {
          const state = get();
          const evalSteps = datasetEvalSplit ? 0.1 : 0;
          const streamingPatch = streamingCompatiblePatch({
            ...state,
            datasetEvalSplit,
            evalSteps,
          });
          setUserEdit({
            datasetEvalSplit,
            evalSteps,
            ...streamingPatch,
          });
          notifyStreamingCompat(streamingPatch);
        },
        setDatasetStreaming: (datasetStreaming) => {
          const state = get();
          if (datasetStreaming && state.datasetSource !== "huggingface") {
            if (state.datasetStreaming) {
              set({ datasetStreaming: false });
            }
            return;
          }
          const changed = state.datasetStreaming !== datasetStreaming;
          if (!datasetStreaming) {
            if (changed) {
              trainingDatasetCacheRejections.reset(state.dataset);
            }
            setUserEdit({
              datasetStreaming: false,
              ...resolveTrainingToggleDefaults({ ...state, datasetStreaming: false }),
              ...(changed
                ? {
                    isDatasetImage: null,
                    datasetTotalRows: null,
                    isDatasetAudio: false,
                    datasetCheckFailed: false,
                  }
                : {}),
            });
            if (changed) {
              recheckSelectedDatasetForStreamingMode(false);
            }
            return;
          }

          if (state.maxSteps <= 0) {
            set({ datasetStreaming: false });
            toast.warning(
              translate("studio.dataset.streaming.notifications.needsMaxSteps"),
            );
            return;
          }

          if (changed) {
            trainingDatasetCacheRejections.reset(state.dataset);
          }

          const dropsTrainOnCompletions = state.trainOnCompletions;
          const dropsEval = !hasSeparateStreamingEvalSplit(state);

          setUserEdit({
            datasetStreaming: true,
            trainOnCompletions: false,
            trainOnCompletionsDefaultPendingFor: null,
            evalSteps: dropsEval ? 0 : state.evalSteps,
            isDatasetImage: null,
            datasetTotalRows: null,
            isDatasetAudio: false,
            datasetCheckFailed: false,
          });
          recheckSelectedDatasetForStreamingMode(true);

          if (dropsTrainOnCompletions || dropsEval) {
            const options = formatStreamingDisabledOptions(
              dropsTrainOnCompletions,
              dropsEval,
            );
            toast.info(
              translate(
                "studio.dataset.streaming.notifications.enabledAdjusted",
                { options },
              ),
            );
          }
        },
        setManualDatasetOptionsValid: (manualDatasetOptionsValid) =>
          set((state) =>
            state.manualDatasetOptionsValid === manualDatasetOptionsValid
              ? state
              : { manualDatasetOptionsValid },
          ),
        markManualDatasetOptionsEdited: (manualDatasetOptionsValid) =>
          set((state) => ({
            manualDatasetOptionsValid,
            userEditRevision: state.userEditRevision + 1,
          })),
        setDatasetManualMapping: (datasetManualMapping) =>
          setUserEdit({ datasetManualMapping }),
        setDatasetAdvisorFields: (fields) =>
          setUserEdit({
            datasetSystemPrompt:
              fields.systemPrompt ?? get().datasetSystemPrompt,
            datasetLabelMapping:
              fields.labelMapping ?? get().datasetLabelMapping,
            datasetAdvisorNotification:
              fields.notification !== undefined
                ? fields.notification
                : get().datasetAdvisorNotification,
          }),
        setDatasetSliceStart: (datasetSliceStart) =>
          setUserEdit({ datasetSliceStart }),
        setDatasetSliceEnd: (datasetSliceEnd) =>
          setUserEdit({ datasetSliceEnd }),
        setUploadedEvalFile: (uploadedEvalFile) =>
          setUserEdit({
            uploadedEvalFile,
            evalSteps: uploadedEvalFile ? 0.1 : 0,
          }),
        setEpochs: (epochs) => setUserEdit({ epochs }),
        setContextLength: (contextLength) => setUserEdit({ contextLength }),
        setVisionImageSize: (visionImageSize) =>
          setUserEdit({ visionImageSize }),
        setLearningRate: (learningRate) =>
          setUserEdit((state) => ({
            learningRate,
            trainingMethodProvenance: {
              ...state.trainingMethodProvenance,
              learningRateManuallySet: true,
            },
          })),
        setEmbeddingLearningRate: (embeddingLearningRate) =>
          setUserEdit({ embeddingLearningRate }),
        setOptimizerType: (optimizerType) => setUserEdit({ optimizerType }),
        setLrSchedulerType: (lrSchedulerType) =>
          setUserEdit({ lrSchedulerType }),
        setLoraRank: (loraRank) => {
          _loraParamEditGenerations.loraRank += 1;
          setUserEdit({ loraRank });
        },
        setLoraAlpha: (loraAlpha) => {
          _loraParamEditGenerations.loraAlpha += 1;
          setUserEdit({ loraAlpha });
        },
        setLoraDropout: (loraDropout) => setUserEdit({ loraDropout }),
        setLoraVariant: (loraVariant) => {
          _loraParamEditGenerations.loraVariant += 1;
          setUserEdit({ loraVariant });
        },
        setLoraPlusRatio: (loraPlusRatio) => setUserEdit({ loraPlusRatio }),
        setBatchSize: (batchSize) => setUserEdit({ batchSize }),
        setGradientAccumulation: (gradientAccumulation) =>
          setUserEdit({ gradientAccumulation }),
        setWeightDecay: (weightDecay) => setUserEdit({ weightDecay }),
        setWarmupSteps: (warmupSteps) => setUserEdit({ warmupSteps }),
        setMaxSteps: (maxSteps) => {
          const state = get();
          const streamingPatch = streamingCompatiblePatch({
            ...state,
            maxSteps,
          });
          setUserEdit({
            maxSteps,
            ...streamingPatch,
          });
          notifyStreamingCompat(streamingPatch);
        },
        setSaveSteps: (saveSteps) => setUserEdit({ saveSteps }),
        setSaveTotalLimit: (saveTotalLimit) => setUserEdit({ saveTotalLimit }),
        setEvalSteps: (evalSteps) => {
          const state = get();
          const streamingPatch = streamingCompatiblePatch({
            ...state,
            evalSteps,
          });
          setUserEdit({
            evalSteps,
            ...streamingPatch,
          });
          notifyStreamingCompat(streamingPatch);
        },
        setEarlyStoppingPatience: (earlyStoppingPatience) =>
          setUserEdit({ earlyStoppingPatience }),
        setDrafterEnabled: (drafterEnabled) => setUserEdit({ drafterEnabled }),
        setDrafterStrategy: (drafterStrategy) =>
          setUserEdit({ drafterStrategy }),
        setDrafterDataSource: (drafterDataSource) =>
          setUserEdit({ drafterDataSource }),
        setDrafterMaxExamples: (drafterMaxExamples) =>
          setUserEdit({ drafterMaxExamples }),
        setDrafterEpochs: (drafterEpochs) => setUserEdit({ drafterEpochs }),
        setDrafterLearningRate: (drafterLearningRate) =>
          setUserEdit({ drafterLearningRate }),
        setDrafterDraftSteps: (drafterDraftSteps) =>
          setUserEdit({ drafterDraftSteps }),
        setGrpo: (patch) =>
          setUserEdit((state) => ({ grpo: { ...state.grpo, ...patch } })),
        setPreference: (patch) =>
          setUserEdit((state) => ({
            preference: { ...state.preference, ...patch },
          })),
        setDrafterCapability: (drafterCapability) =>
          set({ drafterCapability }),
        setPacking: (packing) => setUserEdit((state) => ({
          packing,
          trainingToggleChoices: { ...state.trainingToggleChoices, packing },
        })),
        setTrainOnCompletions: (trainOnCompletions) => {
          _trainOnCompletionsManuallySet = true;
          _trainOnCompletionsExplicitModel = get().selectedModel;
          setUserEdit({
            trainOnCompletions,
            trainingToggleChoices: { ...get().trainingToggleChoices, trainOnCompletions },
            trainOnCompletionsDefaultPendingFor: null,
            ...(trainOnCompletions ? { datasetStreaming: false } : {}),
          });
        },
        setGradientCheckpointing: (gradientCheckpointing) =>
          setUserEdit({ gradientCheckpointing }),
        setGgufInt8Base: (ggufInt8Base) => setUserEdit({ ggufInt8Base }),
        setLoraBasePrecision: (loraBasePrecision) =>
          setUserEdit(
            loraBasePrecision === "default"
              ? { loraBasePrecision }
              : { loraBasePrecision, qatScheme: "none" },
          ),
        setQatScheme: (qatScheme) =>
          setUserEdit(
            qatScheme === "none"
              ? { qatScheme }
              : {
                  qatScheme,
                  loraBasePrecision: "default",
                  fullFinetuningPrecision: "default",
                },
          ),
        setQatDistill: (qatDistill) =>
          setUserEdit({
            qatDistill: Number.isFinite(qatDistill)
              ? Math.min(1, Math.max(0, qatDistill))
              : 0,
          }),
        setFullFinetuningPrecision: (fullFinetuningPrecision) =>
          setUserEdit(
            fullFinetuningPrecision === "default"
              ? { fullFinetuningPrecision }
              : { fullFinetuningPrecision, qatScheme: "none" },
          ),
        setOffloadOptimizerState: (offloadOptimizerState) =>
          setUserEdit({ offloadOptimizerState }),
        setAsyncCheckpoint: (asyncCheckpoint) => setUserEdit({ asyncCheckpoint }),
        setOffloadLayers: (offloadLayers) => setUserEdit({ offloadLayers }),
        setOffloadVramGb: (offloadVramGb) => setUserEdit({ offloadVramGb }),
        setOffloadVramGbForDevice: (gpuIndex, value) =>
          setUserEdit((state) => ({
            offloadVramGbPerDevice: {
              ...state.offloadVramGbPerDevice,
              [String(gpuIndex)]: value,
            },
          })),
        setOffloadExpertLoraLowerRank: (offloadExpertLoraLowerRank) =>
          setUserEdit({ offloadExpertLoraLowerRank }),
        setPrefetchDepth: (prefetchDepth) => setUserEdit({ prefetchDepth }),
        setRandomSeed: (randomSeed) => setUserEdit({ randomSeed }),
        setEnableWandb: (enableWandb) => setUserEdit({ enableWandb }),
        setWandbToken: (wandbToken) => setUserEdit({ wandbToken }),
        setWandbProject: (wandbProject) => setUserEdit({ wandbProject }),
        setEnableTensorboard: (enableTensorboard) =>
          setUserEdit({ enableTensorboard }),
        setTensorboardDir: (tensorboardDir) => setUserEdit({ tensorboardDir }),
        setLogFrequency: (logFrequency) => setUserEdit({ logFrequency }),
        setFinetuneVisionLayers: (finetuneVisionLayers) =>
          setUserEdit({ finetuneVisionLayers }),
        setFinetuneLanguageLayers: (finetuneLanguageLayers) =>
          setUserEdit({ finetuneLanguageLayers }),
        setFinetuneAttentionModules: (finetuneAttentionModules) =>
          setUserEdit({ finetuneAttentionModules }),
        setFinetuneMLPModules: (finetuneMLPModules) =>
          setUserEdit({ finetuneMLPModules }),
        setTargetModules: (targetModules) => {
          _targetModulesEditGeneration += 1;
          setUserEdit({ targetModules });
        },
        setS3Config: (s3Config) => setUserEdit({ s3Config }),
        setTrainingObjective: (trainingObjective) => {
          const state = get();
          if (state.trainingObjective === trainingObjective) return;
          if (
            (methodSetsObjective(state.trainingMethod) ||
              !rlObjectiveSupported(state)) &&
            trainingObjective !== "sft"
          ) {
            return;
          }
          const patch: Partial<TrainingConfigState> = { trainingObjective };
          // GRPO's KL coefficient may be 0; DPO and ORPO need a positive beta, so fall back to theirs.
          if (trainingObjective !== "grpo" && state.rlBeta === 0) {
            patch.rlBeta = null;
          }
          if (!state.trainingMethodProvenance.learningRateManuallySet) {
            patch.learningRate =
              trainingObjective === "sft"
                ? sftLearningRate(state)
                : RL_LEARNING_RATES[trainingObjective];
          }
          setUserEdit(patch);
        },
        setRlBeta: (rlBeta) => setUserEdit({ rlBeta }),
        setRlMaxPromptLength: (rlMaxPromptLength) =>
          setUserEdit({ rlMaxPromptLength }),
        setRlRoleMapping: (rlRoleMapping) => setUserEdit({ rlRoleMapping }),
        setGrpoNumGenerations: (grpoNumGenerations) =>
          setUserEdit({ grpoNumGenerations }),
        setGrpoMaxCompletionLength: (grpoMaxCompletionLength) =>
          setUserEdit({ grpoMaxCompletionLength }),
        setGrpoTemperature: (grpoTemperature) =>
          setUserEdit({ grpoTemperature }),
        setGrpoSystemPrompt: (grpoSystemPrompt) =>
          setUserEdit({ grpoSystemPrompt }),
        setGrpoEnableThinking: (grpoEnableThinking) =>
          setUserEdit({ grpoEnableThinking }),
        setGrpoVariant: (grpoVariant) => setUserEdit({ grpoVariant }),
        setGrpoMaskTruncatedCompletions: (grpoMaskTruncatedCompletions) =>
          setUserEdit({ grpoMaskTruncatedCompletions }),
        setGrpoPythonRewardIsolation: (grpoPythonRewardIsolation) =>
          setUserEdit({ grpoPythonRewardIsolation }),
        setGrpoEpsilonHigh: (grpoEpsilonHigh) =>
          setUserEdit({ grpoEpsilonHigh }),
        setGrpoReasoningFormat: (grpoReasoningFormat) => {
          // Swap the prompt and rewards only while they are still the other format's defaults.
          const state = get();
          const [from, to] = grpoReasoningFormat
            ? [GRPO_DEFAULT_SYSTEM_PROMPT, GRPO_REASONING_SYSTEM_PROMPT]
            : [GRPO_REASONING_SYSTEM_PROMPT, GRPO_DEFAULT_SYSTEM_PROMPT];
          const [oldRewards, newRewards] = grpoReasoningFormat
            ? [GRPO_DEFAULT_REWARDS, GRPO_REASONING_REWARDS]
            : [GRPO_REASONING_REWARDS, GRPO_DEFAULT_REWARDS];
          const sameRewards =
            JSON.stringify(state.grpoRewards) === JSON.stringify(oldRewards);
          setUserEdit({
            grpoReasoningFormat,
            ...(state.grpoSystemPrompt === from
              ? { grpoSystemPrompt: to }
              : {}),
            ...(sameRewards ? { grpoRewards: [...newRewards] } : {}),
            ...(grpoReasoningFormat ? { grpoEnableThinking: false } : {}),
          });
          const steps = !grpoReasoningFormat
            ? 0
            : state.grpoFormatWarmupSteps === 0 &&
                state.contextLength >= GRPO_FORMAT_WARMUP_MIN_CONTEXT
              ? GRPO_FORMAT_WARMUP_STEPS
              : state.grpoFormatWarmupSteps;
          get().setGrpoFormatWarmupSteps(steps);
        },
        setGrpoFormatWarmupSteps: (grpoFormatWarmupSteps) => {
          // The warm-up's answers run to half the context; a lower cap would leave none of them.
          const { grpoMaxCompletionLength: cap, contextLength } = get();
          const floor = grpoWarmupCompletionFloor(contextLength);
          setUserEdit({
            grpoFormatWarmupSteps,
            ...(grpoFormatWarmupSteps > 0 && cap !== null && cap < floor
              ? { grpoMaxCompletionLength: floor }
              : {}),
          });
        },
        setGrpoRewards: (grpoRewards) => setUserEdit({ grpoRewards }),
        restoreRunConfig: (config) => {
          const selections = runConfigDraftSelections(config);
          const hyperparameters = mapBackendModelConfigToTrainingPatch({
            training: config,
            lora: config,
            logging: config,
          });
          _datasetCheckController?.abort();
          get().reset();
          _trainingMethodEditGeneration += 1;
          _trainOnCompletionsManuallySet = true;
          _trainOnCompletionsExplicitModel = selections.selectedModel;
          setUserEdit({
            ...hyperparameters,
            trainingToggleChoices: {
              ...(typeof config.packing === "boolean" ? { packing: config.packing } : {}),
              ...(typeof config.train_on_completions === "boolean" ? { trainOnCompletions: config.train_on_completions } : {}),
            },
            ...selections,
            earlyStoppingPatience: earlyStoppingPatienceFrom(
              config.early_stopping_patience,
            ),
            ...drafterStateFrom(config.drafter),
          });
          // RL runs keep their roles in custom_format_mapping, which selections read as chat roles.
          const { trainingObjective, ...rl } = parseRunConfigRlSettings(config);
          // MLX has no RL trainer: an RL run restores its other settings for SFT, without RL roles
          // and with SFT's learning rate in place of the RL one.
          const loadedAsSft =
            trainingObjective !== "sft" &&
            usePlatformStore.getState().deviceType === "mac";
          if (loadedAsSft) {
            setUserEdit({
              trainingObjective: "sft",
              datasetManualMapping: {},
              learningRate: sftLearningRate(get()),
            });
          } else if (
            trainingObjective !== "sft" &&
            selections.modelType !== "decision" &&
            !methodSetsObjective(get().trainingMethod)
          ) {
            setUserEdit({
              ...rl,
              trainingObjective,
              rlRoleMapping: get().datasetManualMapping,
              datasetManualMapping: {},
              trainOnCompletions: false,
              packing: false,
              datasetStreaming: false,
            });
          }
          // Fetch capabilities without replacing the saved recipe.
          loadAndApplyModelDefaults(selections.selectedModel, {
            applyTrainingDefaults: false,
            keepModelSubfolder: true,
            fillMethodProvenance: true,
          });
          return loadedAsSft ? trainingObjective : null;
        },
        reset: () => {
          trainingDatasetCacheRejections.reset();
          _trainOnCompletionsManuallySet = false;
          _trainOnCompletionsExplicitModel = null;
          _targetModulesEditGeneration += 1;
          for (const key of LORA_PARAM_KEYS) {
            _loraParamEditGenerations[key] += 1;
          }
          _modelDefaultsEditBaseline = null;
          _appliedModelDefaultsKey = null;
          setUserEdit(initialTrainingConfigState);
        },
        resetToModelDefaults: () => {
          const state = get();
          const { selectedModel } = state;
          if (!selectedModel) return;
          const evalSteps =
            state.datasetEvalSplit || state.uploadedEvalFile ? 0.1 : 0;
          setUserEdit({
            modelDefaultsAppliedFor: null,
            advancedSettingsBaseline: null,
            trainingToggleChoices: {},
            visionImageSize: DEFAULT_HYPERPARAMS.visionImageSize,
            earlyStoppingPatience: DEFAULT_HYPERPARAMS.earlyStoppingPatience,
            evalSteps,
            ...streamingCompatiblePatch({ ...state, evalSteps }),
          });
          loadAndApplyModelDefaults(selectedModel, {
            keepModelSubfolder: true,
          });
        },
        applyConfigPatch: (config: BackendModelConfig) => {
          const patch = mapBackendModelConfigToTrainingPatch(config);
          if (patch.targetModules !== undefined) {
            _targetModulesEditGeneration += 1;
          }
          for (const key of LORA_PARAM_KEYS) {
            if (patch[key] !== undefined) _loraParamEditGenerations[key] += 1;
          }
          if (patch.trainOnCompletions !== undefined) {
            _trainOnCompletionsExplicitModel = get().selectedModel;
          }
          const importsPatience = Object.hasOwn(
            config.training ?? {},
            "early_stopping_patience",
          );
          const importsDrafter = Object.hasOwn(config.training ?? {}, "drafter");
          const importsGrpo = Object.hasOwn(config.training ?? {}, "grpo");
          const importsPreference = Object.hasOwn(
            config.training ?? {},
            "preference",
          );
          setUserEdit((state) => {
            const importsCompletionsInCpt =
              state.trainingMethod === "cpt" &&
              patch.trainOnCompletions !== undefined;
            return {
              ...patch,
              ...(patch.packing !== undefined || patch.trainOnCompletions !== undefined
                ? {
                    trainingToggleChoices: {
                      ...state.trainingToggleChoices,
                      ...(patch.packing !== undefined ? { packing: patch.packing } : {}),
                      ...(patch.trainOnCompletions !== undefined ? { trainOnCompletions: patch.trainOnCompletions } : {}),
                    },
                  }
                : {}),
              ...(importsPatience
                ? {
                    earlyStoppingPatience: earlyStoppingPatienceFrom(
                      config.training?.early_stopping_patience,
                    ),
                  }
                : {}),
              ...(importsDrafter
                ? drafterStateFrom(config.training?.drafter)
                : {}),
              ...(importsGrpo
                ? { grpo: grpoConfigFrom(config.training?.grpo) }
                : {}),
              ...(importsPreference
                ? {
                    preference: preferenceConfigFrom(
                      config.training?.preference,
                      config.training?.preference_method,
                    ),
                  }
                : {}),
              ...(patch.trainOnCompletions !== undefined
                ? { trainOnCompletionsDefaultPendingFor: null }
                : {}),
              ...(patch.learningRate !== undefined || importsCompletionsInCpt
                ? {
                    trainingMethodProvenance: {
                      ...state.trainingMethodProvenance,
                      ...(patch.learningRate !== undefined
                        ? { learningRateManuallySet: false }
                        : {}),
                      ...(importsCompletionsInCpt
                        ? {
                            trainOnCompletionsBeforeCpt:
                              patch.trainOnCompletions,
                          }
                        : {}),
                    },
                  }
                : {}),
            };
          });
        },
      };
    },
    {
      name: TRAINING_CONFIG_PERSISTENCE_NAME,
      version: TRAINING_CONFIG_PERSISTENCE_VERSION,
      migrate: migrateTrainingConfig,
      partialize: partializeTrainingConfig,
      merge: mergeTrainingConfig,
      onRehydrateStorage: () => (state) => {
        if (!state) return;
        const sourcePatch = datasetSourceInvariantPatch(state);
        const patch = {
          ...streamingCompatiblePatch({ ...state, ...sourcePatch }),
          ...sourcePatch,
        };
        if (Object.keys(patch).length > 0) {
          // Hydration runs inside create() before the store is assigned (TDZ), so defer.
          queueMicrotask(() => useTrainingConfigStore.setState(patch));
        }
      },
    },
  ),
);

export function clearDeletedDataset(datasetName: string): boolean {
  const state = useTrainingConfigStore.getState();
  const selection = resolveDeletedLocalDatasetSelection({
    datasetName,
    source: state.datasetSource,
    dataset: state.dataset,
    uploadedFile: state.uploadedFile,
  });
  switch (selection) {
    case "upload":
      state.selectLocalDataset(null);
      return true;
    case "huggingface":
      state.setDataset(null);
      return true;
    default:
      return false;
  }
}

/** Applies a loaded YAML file. Its RL objective falls back to SFT, with the SFT learning rate,
 * on a Mac or when the model can't train it (CPT, embedding, audio). */
export function loadYamlTrainingConfig(
  config: BackendModelConfig,
  { trainingObjective, ...rl }: YamlRlSettings,
  isMac: boolean,
): "loaded" | "loadedAsSft" | "objectiveDropped" {
  const store = useTrainingConfigStore.getState();
  // Objective first: it swaps in the RL learning rate, which the file's own value then overrides.
  store.setTrainingObjective(isMac ? "sft" : trainingObjective);
  store.applyConfigPatch(config);
  const dropped =
    trainingObjective !== "sft" &&
    useTrainingConfigStore.getState().trainingObjective !== trainingObjective;
  if (dropped) {
    // The file's learning rate is the RL one, far too low for SFT.
    useTrainingConfigStore.setState({
      learningRate: sftLearningRate(useTrainingConfigStore.getState()),
    });
    return isMac ? "loadedAsSft" : "objectiveDropped";
  }
  if (!isMac && Object.keys(rl).length > 0) {
    useTrainingConfigStore.setState(rl);
  }
  return "loaded";
}
