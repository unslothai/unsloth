// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Combobox,
  ComboboxContent,
  ComboboxEmpty,
  ComboboxInput,
  ComboboxItem,
  ComboboxList,
} from "@/components/ui/combobox";
import { Input } from "@/components/ui/input";
import { Slider } from "@/components/ui/slider";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { usePlatformStore } from "@/config/env";
import { CONTEXT_LENGTHS } from "@/config/training";
import { Spinner } from "@/components/ui/spinner";
import { useHfTokenStore } from "@/features/hub";
import {
  fetchTokenPreview,
  trainingTakesContextLength,
  useDrafterCapability,
  useMaxStepsEpochsToggle,
  useTrainingConfigStore,
} from "@/features/training";
import {
  llmStepGuidance,
  rowsAfterAutomaticEvalHoldout,
  runDataParallelSize,
  trainedRowCount,
} from "@/features/training/lib/step-guidance";
import { useTrainingParallelStore } from "@/features/training/stores/training-parallel-store";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { InformationCircleIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useRef, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import { DrafterSection } from "./drafter-section";
import { FieldHint } from "./field-hint";
import { GrpoSection } from "./grpo-section";
import { PreferenceSection } from "./preference-section";
import { LoraParamsSection } from "./lora-params-section";
import { TrainingHyperparametersSection } from "./training-hyperparameters-section";
import { useMlxTrainingConfigPolicy } from "./use-mlx-training-config-policy";

function parsePositiveNumber(input: string): number | null {
  const value = Number(input);
  return input !== "" && Number.isFinite(value) && value > 0 ? value : null;
}

function parseEmbeddingLearningRate(input: string): number | null {
  const value = Number(input);
  return Number.isFinite(value) && value > 0 && value < 1 ? value : null;
}

export function ParamsSection({
  mode = "advanced",
}: {
  mode?: "simple" | "advanced";
}): ReactElement {
  const t = useT();
  const isMlx = usePlatformStore((state) => state.appleSilicon);
  // Simple mode hides the section, but a drafter turned on earlier still needs its capability.
  const drafterEnabled = useTrainingConfigStore((state) => state.drafterEnabled);
  useDrafterCapability(drafterEnabled);
  const store = useTrainingConfigStore(
    useShallow((state) => ({
      selectedModel: state.selectedModel,
      dataset: state.dataset,
      uploadedFile: state.uploadedFile,
      datasetSource: state.datasetSource,
      projectName: state.projectName,
      trainingMethod: state.trainingMethod,
      isDecision: state.modelType === "decision",
      isEmbedding: state.isEmbeddingModel || state.modelType === "embeddings",
      // The preview counts text only; image and audio rows expand in the processor.
      isMultimodalDataset:
        state.isDatasetImage === true || state.isDatasetAudio,
      // The preview reads the dataset's first rows, which a row range past 0 leaves out.
      skipsHeadRows: Number(state.datasetSliceStart?.trim() || 0) > 0,
      showContextLength: trainingTakesContextLength(
        state.modelType,
        state.decisionLayout,
      ),
      epochs: state.epochs,
      contextLength: state.contextLength,
      learningRate: state.learningRate,
      embeddingLearningRate: state.embeddingLearningRate,
      maxSteps: state.maxSteps,
      saveSteps: state.saveSteps,
      batchSize: state.batchSize,
      gradientAccumulation: state.gradientAccumulation,
      packing: state.packing,
      datasetTotalRows: state.datasetTotalRows,
      datasetFormat: state.datasetFormat,
      isAudioModel: state.isAudioModel,
      isVisionModel: state.isVisionModel,
      isDatasetAudio: state.isDatasetAudio,
      uploadedEvalFile: state.uploadedEvalFile,
      evalSteps: state.evalSteps,
      datasetSliceStart: state.datasetSliceStart,
      datasetSliceEnd: state.datasetSliceEnd,
      setProjectName: state.setProjectName,
      setEpochs: state.setEpochs,
      setContextLength: state.setContextLength,
      setLearningRate: state.setLearningRate,
      setEmbeddingLearningRate: state.setEmbeddingLearningRate,
      setMaxSteps: state.setMaxSteps,
      setSaveSteps: state.setSaveSteps,
    })),
  );
  const hfToken = useHfTokenStore((state) => state.token);
  const [detectingContextLength, setDetectingContextLength] = useState(false);
  const hasSelectedDataset = Boolean(
    store.datasetSource === "huggingface" ? store.dataset : store.uploadedFile,
  );
  const autoDetectUnsupported =
    store.isEmbedding || store.isMultimodalDataset || store.skipsHeadRows;
  const canAutoDetectContextLength =
    Boolean(store.selectedModel) &&
    !autoDetectUnsupported &&
    hasSelectedDataset &&
    !detectingContextLength;

  const autoDetectContextLength = async () => {
    if (!canAutoDetectContextLength) {
      return;
    }
    setDetectingContextLength(true);
    const selection = (state = useTrainingConfigStore.getState()) =>
      JSON.stringify([
        state.selectedModel,
        state.datasetSource,
        state.dataset,
        state.uploadedFile,
        state.datasetSubset,
        state.datasetSplit,
      ]);
    const requested = selection();
    try {
      const response = await fetchTokenPreview({
        config: useTrainingConfigStore.getState(),
        hfToken,
        measurePool: true,
      });
      if (selection() !== requested) {
        return;
      }
      const recommended = response.recommended_max_seq_length;
      const maxTokens = response.max_row_tokens;
      if (!recommended || !maxTokens) {
        toast.error(t("studio.params.autoDetectFailed"));
        return;
      }
      store.setContextLength(recommended);
      setContextDraft({
        contextLength: recommended,
        value: String(recommended),
      });
      const formatArgs = {
        length: recommended.toLocaleString(),
        tokens: maxTokens.toLocaleString(),
      };
      if (maxTokens > recommended) {
        toast.warning(
          t("studio.params.autoDetectTruncatedWarning", formatArgs),
        );
      } else {
        toast.success(t("studio.params.autoDetectSuccess", formatArgs));
      }
    } catch (error) {
      toast.error(
        error instanceof Error
          ? error.message
          : t("studio.params.autoDetectError"),
      );
    } finally {
      setDetectingContextLength(false);
    }
  };
  useMlxTrainingConfigPolicy();

  const isCpt = store.trainingMethod === "cpt";
  const showAdvanced = mode === "advanced";
  const [contextDraft, setContextDraft] = useState(() => ({
    contextLength: store.contextLength,
    value: String(store.contextLength),
  }));
  const contextInput =
    contextDraft.contextLength === store.contextLength
      ? contextDraft.value
      : String(store.contextLength);
  const setContextInput = (value: string) => {
    setContextDraft({ contextLength: store.contextLength, value });
  };
  const contextAnchorRef = useRef<HTMLDivElement>(null);
  const contextItems = CONTEXT_LENGTHS.map(String);
  const [learningRateDraft, setLearningRateDraft] = useState(() => ({
    learningRate: store.learningRate,
    value: String(store.learningRate),
  }));
  const learningRateInput =
    learningRateDraft.learningRate === store.learningRate
      ? learningRateDraft.value
      : String(store.learningRate);
  const [embeddingLearningRateDraft, setEmbeddingLearningRateDraft] = useState(
    () => ({
      embeddingLearningRate: store.embeddingLearningRate,
      value: String(store.embeddingLearningRate ?? ""),
    }),
  );
  const embeddingLearningRateInput =
    embeddingLearningRateDraft.embeddingLearningRate ===
    store.embeddingLearningRate
      ? embeddingLearningRateDraft.value
      : String(store.embeddingLearningRate ?? "");

  const trySetContextLength = (input: string): number | null => {
    const value = Number(input);
    if (Number.isInteger(value) && value > 0) {
      store.setContextLength(value);
      return value;
    }
    return null;
  };

  const { useEpochs, toggleUseEpochs } = useMaxStepsEpochsToggle({
    maxSteps: store.maxSteps,
    epochs: store.epochs,
    saveSteps: store.saveSteps,
    setMaxSteps: store.setMaxSteps,
    setEpochs: store.setEpochs,
    setSaveSteps: store.setSaveSteps,
  });

  // batchSize is per device: data-parallel replicas multiply the rows per step, and an unknown
  // multi-GPU layout gives no hint rather than one that overestimates the steps.
  const dataParallelSize = useTrainingParallelStore((s) =>
    runDataParallelSize({
      capabilitiesStatus: s.capabilitiesStatus,
      gpuCount: s.capabilities ? s.capabilities.gpus.length : null,
      plan: s.plan,
      planFresh:
        s.planStatus === "ready" &&
        s.planRequestKey !== null &&
        s.planRequestKey === s.wantedPlanKey,
    }),
  );
  const slicedRows = trainedRowCount(
    store.datasetTotalRows,
    store.datasetSliceStart,
    store.datasetSliceEnd,
  );
  const trainingRows =
    slicedRows !== null &&
    store.datasetSource === "upload" &&
    !store.uploadedEvalFile &&
    store.evalSteps > 0
      ? rowsAfterAutomaticEvalHoldout(slicedRows, store, isMlx)
      : slicedRows;
  const stepGuidance = store.isDecision
    ? null
    : llmStepGuidance(
        trainingRows,
        store.batchSize,
        store.gradientAccumulation,
        dataParallelSize,
      );
  const stepGuidanceText = (() => {
    if (!stepGuidance) return null;
    const values = {
      steps: stepGuidance.suggestedSteps.toLocaleString(),
      passSteps: stepGuidance.passSteps.toLocaleString(),
      rows: stepGuidance.rows.toLocaleString(),
      batch: stepGuidance.effectiveBatch.toLocaleString(),
    };
    const main = useEpochs
      ? t("studio.params.stepGuidanceEpoch", values)
      : stepGuidance.kind === "floor"
        ? t("studio.params.stepGuidanceFloor", values)
        : stepGuidance.kind === "cap"
          ? t("studio.params.stepGuidanceCap", values)
          : t("studio.params.stepGuidancePass", values);
    return store.packing
      ? `${main} ${t("studio.params.stepGuidancePacking")}`
      : main;
  })();
  const canUseSuggestedSteps =
    stepGuidance != null &&
    !useEpochs &&
    store.maxSteps !== stepGuidance.suggestedSteps;

  const maxStepsSliderMax = Math.max(500, store.maxSteps, 30);
  const epochsSliderMax = Math.max(20, store.epochs, 1);
  const durationKey = useEpochs ? "epochs" : "steps";
  const durationValue = useEpochs ? store.epochs : store.maxSteps;
  const [durationDraft, setDurationDraft] = useState(() => ({
    key: durationKey,
    committedValue: durationValue,
    value: String(durationValue),
  }));
  const durationInput =
    durationDraft.key === durationKey &&
    durationDraft.committedValue === durationValue
      ? durationDraft.value
      : String(durationValue);

  return (
    <div className="min-w-0">
      <div className="flex flex-col gap-5">
        <div className="grid grid-cols-1 items-start gap-4 @xl/train-section:grid-cols-2 @xl/train-section:gap-x-6 @xl/train-section:gap-y-5">
          <div className="flex flex-col gap-2">
            <span className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
              {t("studio.params.projectName")}
              <span className="text-ui-10 font-normal text-muted-foreground/70">
                {t("studio.params.optional")}
              </span>
              <FieldHint
                text={t("studio.params.projectNameDescription")}
                label={t("studio.params.projectName")}
              />
            </span>
            <Input
              value={store.projectName || ""}
              onChange={(event) => store.setProjectName(event.target.value)}
              placeholder="customer-support-lora"
              maxLength={80}
            />
          </div>

          <div className="flex flex-col gap-2">
            <div
              key={useEpochs ? "epochs" : "steps"}
              className="flex flex-col gap-2 animate-in fade-in-0 slide-in-from-bottom-1 duration-200"
            >
              <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-1">
                <span className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
                  {useEpochs
                    ? t("studio.params.epochs")
                    : t("studio.params.maxSteps")}
                  <Tooltip disableHoverableContent={false}>
                    <TooltipTrigger asChild={true}>
                      <button
                        type="button"
                        className="text-foreground/70 hover:text-foreground"
                      >
                        <HugeiconsIcon
                          icon={InformationCircleIcon}
                          className="size-3"
                        />
                      </button>
                    </TooltipTrigger>
                    <TooltipContent>
                      {useEpochs
                        ? t("studio.params.epochsTooltip")
                        : t("studio.params.maxStepsTooltip")}{" "}
                      <a
                        href="https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide"
                        target="_blank"
                        rel="noopener noreferrer"
                        className="text-primary underline"
                      >
                        {t("studio.params.readMore")}
                      </a>
                    </TooltipContent>
                  </Tooltip>
                </span>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={toggleUseEpochs}
                    className="text-xs text-primary underline cursor-pointer"
                  >
                    {useEpochs
                      ? t("studio.params.useMaxSteps")
                      : t("studio.params.useEpochs")}
                  </button>
                  <input
                    type="number"
                    value={durationInput}
                    onChange={(event) => {
                      const raw = event.target.value;
                      setDurationDraft({
                        key: durationKey,
                        committedValue: durationValue,
                        value: raw,
                      });
                      const value = Number(raw);
                      if (raw === "" || !Number.isFinite(value) || value < 1) {
                        return;
                      }
                      if (useEpochs) {
                        store.setEpochs(value);
                      } else {
                        store.setMaxSteps(value);
                      }
                      setDurationDraft({
                        key: durationKey,
                        committedValue: value,
                        value: raw,
                      });
                    }}
                    onBlur={() => {
                      const value = Number(durationInput);
                      if (
                        durationInput === "" ||
                        !Number.isFinite(value) ||
                        value < 1
                      ) {
                        setDurationDraft({
                          key: durationKey,
                          committedValue: durationValue,
                          value: String(durationValue),
                        });
                      }
                    }}
                    min={1}
                    max={useEpochs ? epochsSliderMax : maxStepsSliderMax}
                    step={1}
                    // Same floor: a step count needs more room at 16px.
                    className="w-14 pointer-coarse:w-20 shrink-0 text-right font-mono text-xs font-medium bg-muted/50 border border-border rounded-full px-1.5 py-0.5 focus:outline-none focus:ring-1 focus:ring-ring [&::-webkit-inner-spin-button]:appearance-none"
                  />
                </div>
              </div>
              <Slider
                value={[
                  useEpochs
                    ? Math.min(epochsSliderMax, Math.max(1, store.epochs))
                    : Math.min(maxStepsSliderMax, Math.max(1, store.maxSteps)),
                ]}
                onValueChange={([value]) =>
                  useEpochs ? store.setEpochs(value) : store.setMaxSteps(value)
                }
                min={1}
                max={useEpochs ? epochsSliderMax : maxStepsSliderMax}
                step={1}
              />
              {stepGuidanceText && stepGuidance && (
                <p
                  className="text-ui-10 leading-snug text-muted-foreground"
                  data-testid="llm-step-guidance"
                >
                  {stepGuidanceText}
                  {canUseSuggestedSteps && (
                    <>
                      {" "}
                      <button
                        type="button"
                        onClick={() =>
                          store.setMaxSteps(stepGuidance.suggestedSteps)
                        }
                        className="text-primary underline cursor-pointer"
                      >
                        {t("studio.params.useSuggestedSteps", {
                          steps: stepGuidance.suggestedSteps.toLocaleString(),
                        })}
                      </button>
                    </>
                  )}
                </p>
              )}
            </div>
          </div>

          {store.showContextLength && (
            <div className="flex flex-col gap-2">
              <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-1">
                <span className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
                  {t("studio.params.contextLength")}
                  <Tooltip disableHoverableContent={false}>
                    <TooltipTrigger asChild={true}>
                      <button
                        type="button"
                        aria-label={t("studio.params.contextLengthHelp")}
                        className="text-foreground/70 hover:text-foreground"
                      >
                        <HugeiconsIcon
                          icon={InformationCircleIcon}
                          className="size-3"
                        />
                      </button>
                    </TooltipTrigger>
                    <TooltipContent>
                      {t("studio.params.contextLengthTooltip")}{" "}
                      <a
                        href="https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide"
                        target="_blank"
                        rel="noopener noreferrer"
                        className="text-primary underline"
                      >
                        {t("studio.params.readMore")}
                      </a>
                    </TooltipContent>
                  </Tooltip>
                </span>
                {autoDetectUnsupported ? null : (
                  <Tooltip disableHoverableContent={false}>
                    <TooltipTrigger asChild={true}>
                      <button
                        type="button"
                        data-testid="auto-detect-context-length"
                        disabled={!canAutoDetectContextLength}
                        onClick={() => void autoDetectContextLength()}
                        className="inline-flex items-center gap-1 text-xs text-primary underline cursor-pointer disabled:cursor-not-allowed disabled:no-underline disabled:opacity-50"
                      >
                        {detectingContextLength ? (
                          <>
                            <Spinner className="size-3" />
                            {t("studio.params.autoDetecting")}
                          </>
                        ) : (
                          t("studio.params.autoDetect")
                        )}
                      </button>
                    </TooltipTrigger>
                    <TooltipContent>
                      {hasSelectedDataset
                        ? t("studio.params.autoDetectTooltip")
                        : t("studio.params.autoDetectNeedDataset")}
                    </TooltipContent>
                  </Tooltip>
                )}
              </div>
              <div ref={contextAnchorRef}>
                <Combobox
                  items={contextItems}
                  filteredItems={contextItems}
                  filter={null}
                  value={String(store.contextLength)}
                  onValueChange={(value) => {
                    if (value && trySetContextLength(value)) {
                      setContextInput(value);
                    }
                  }}
                  onInputValueChange={setContextInput}
                  itemToStringValue={(id) => Number(id).toLocaleString()}
                  autoHighlight={false}
                >
                  <ComboboxInput
                    placeholder={String(store.contextLength)}
                    className="w-full font-mono"
                    onBlur={() => {
                      trySetContextLength(contextInput);
                      setContextInput(String(store.contextLength));
                    }}
                    onKeyDown={(event) => {
                      if (event.key !== "Enter") {
                        return;
                      }
                      const value = trySetContextLength(contextInput);
                      if (value === null) {
                        return;
                      }
                      if (!contextItems.includes(contextInput.trim())) {
                        event.stopPropagation();
                        event.preventDefault();
                      }
                      setContextInput(String(value));
                    }}
                  />
                  <ComboboxContent anchor={contextAnchorRef}>
                    <ComboboxEmpty>
                      {t("studio.params.customContextLength")}
                    </ComboboxEmpty>
                    <ComboboxList className="p-1">
                      {(id: string) => (
                        <ComboboxItem key={id} value={id} className="font-mono">
                          {Number(id).toLocaleString()}
                        </ComboboxItem>
                      )}
                    </ComboboxList>
                  </ComboboxContent>
                </Combobox>
              </div>
            </div>
          )}

          <div className="flex flex-col gap-2">
            <span className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
              {t("studio.params.learningRate")}
              <Tooltip disableHoverableContent={false}>
                <TooltipTrigger asChild={true}>
                  <button
                    type="button"
                    className="text-foreground/70 hover:text-foreground"
                  >
                    <HugeiconsIcon
                      icon={InformationCircleIcon}
                      className="size-3"
                    />
                  </button>
                </TooltipTrigger>
                <TooltipContent className="max-w-xs">
                  {t("studio.params.learningRateTooltip")}{" "}
                  {t("studio.params.learningRateDescription")}{" "}
                  <a
                    href="https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-primary underline"
                  >
                    {t("studio.params.readMore")}
                  </a>
                </TooltipContent>
              </Tooltip>
            </span>
            <Input
              type="number"
              step="0.00001"
              min="0"
              value={learningRateInput}
              onChange={(event) => {
                const input = event.target.value;
                setLearningRateDraft({
                  learningRate: store.learningRate,
                  value: input,
                });
                const learningRate = parsePositiveNumber(input);
                if (learningRate !== null) {
                  store.setLearningRate(learningRate);
                  setLearningRateDraft({ learningRate, value: input });
                }
              }}
              onBlur={() => {
                if (parsePositiveNumber(learningRateInput) === null) {
                  setLearningRateDraft({
                    learningRate: store.learningRate,
                    value: String(store.learningRate),
                  });
                }
              }}
              className="w-full font-mono"
            />
          </div>

          {isCpt && (
            <div className="flex flex-col gap-2">
              <span className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
                {t("studio.params.embeddingLearningRate")}
                <Tooltip>
                  <TooltipTrigger asChild={true}>
                    <button
                      type="button"
                      className="text-foreground/70 hover:text-foreground"
                    >
                      <HugeiconsIcon
                        icon={InformationCircleIcon}
                        className="size-3"
                      />
                    </button>
                  </TooltipTrigger>
                  <TooltipContent>
                    {t("studio.params.embeddingLearningRateTooltip")}
                  </TooltipContent>
                </Tooltip>
              </span>
              <Input
                type="number"
                step="0.00001"
                min="0"
                max="1"
                placeholder={`auto (${(store.learningRate / 10).toExponential(1)})`}
                value={embeddingLearningRateInput}
                onChange={(event) => {
                  const raw = event.target.value;
                  setEmbeddingLearningRateDraft({
                    embeddingLearningRate: store.embeddingLearningRate,
                    value: raw,
                  });
                  if (raw === "") {
                    store.setEmbeddingLearningRate(null);
                    setEmbeddingLearningRateDraft({
                      embeddingLearningRate: null,
                      value: raw,
                    });
                    return;
                  }
                  const value = parseEmbeddingLearningRate(raw);
                  if (value !== null) {
                    store.setEmbeddingLearningRate(value);
                    setEmbeddingLearningRateDraft({
                      embeddingLearningRate: value,
                      value: raw,
                    });
                  }
                }}
                onBlur={() => {
                  if (
                    embeddingLearningRateInput !== "" &&
                    parseEmbeddingLearningRate(embeddingLearningRateInput) ===
                      null
                  ) {
                    setEmbeddingLearningRateDraft({
                      embeddingLearningRate: store.embeddingLearningRate,
                      value: String(store.embeddingLearningRate ?? ""),
                    });
                  }
                }}
                className="w-full font-mono"
              />
            </div>
          )}
        </div>

        <GrpoSection />
        <PreferenceSection />
        {showAdvanced && <LoraParamsSection />}
        {showAdvanced && (
          <TrainingHyperparametersSection
            useEpochs={useEpochs}
            epochsSliderMax={epochsSliderMax}
          />
        )}
        {showAdvanced && <DrafterSection />}
      </div>
    </div>
  );
}
