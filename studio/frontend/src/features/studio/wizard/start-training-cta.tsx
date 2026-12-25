// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  type StartValidationResult,
  isRlRole,
  usePythonRewardRefusal,
  useTrainingActions,
  useTrainingConfigStore,
  useTrainingReadiness,
} from "@/features/training";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import type { DatasetSource } from "@/types/training";
import { Refresh01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { PlayIcon } from "@/lib/play-icon";
import { useShallow } from "zustand/react/shallow";
import { resolveStartTrainingButtonLabelKey } from "./start-training-cta-state";

function resolveStartTrainingError(input: {
  t: ReturnType<typeof useT>;
  startError: string | null | undefined;
  modelError: string | null;
  isIncompatible: boolean;
  isAudioModel: boolean;
  isDatasetAudio: boolean | null | undefined;
  datasetUnverified: boolean;
  hasModel: boolean;
  hasDataset: boolean;
  datasetSource: DatasetSource;
  configValidation: StartValidationResult;
  rlMissing: readonly string[];
  pythonRewardRefusal: string | null;
}): string | null {
  const {
    t,
    startError,
    modelError,
    isIncompatible,
    isAudioModel,
    isDatasetAudio,
    datasetUnverified,
    hasModel,
    hasDataset,
    datasetSource,
    configValidation,
    rlMissing,
    pythonRewardRefusal,
  } = input;
  if (isIncompatible) {
    return !isAudioModel && isDatasetAudio === true
      ? t("studio.training.audioIncompatible")
      : t("studio.training.visionIncompatible");
  }
  if (!hasModel) {
    return null;
  }
  if (!hasDataset) {
    if (datasetSource === "s3" && !configValidation.ok) {
      return t(configValidation.errorKey);
    }
    return null;
  }
  if (!configValidation.ok) {
    return t(configValidation.errorKey);
  }
  if (rlMissing.length > 0) {
    return t("rl.dataset.missing", {
      roles: rlMissing
        .map((name) => (isRlRole(name) ? t(`rl.dataset.role.${name}`) : name))
        .join(", "),
    });
  }
  if (pythonRewardRefusal) {
    return pythonRewardRefusal;
  }
  if (startError) {
    return startError;
  }
  if (modelError) {
    return t("studio.training.modelUnverified");
  }
  return datasetUnverified ? t("studio.training.datasetUnverified") : null;
}

export function StartTrainingCta() {
  const t = useT();
  const {
    isAudioModel,
    isDatasetAudio,
    datasetSource,
    ensureModelDefaultsLoaded,
  } = useTrainingConfigStore(
    useShallow((state) => ({
      isAudioModel: state.isAudioModel,
      isDatasetAudio: state.isDatasetAudio,
      datasetSource: state.datasetSource,
      ensureModelDefaultsLoaded: state.ensureModelDefaultsLoaded,
    })),
  );
  const {
    isReady,
    isLoadingModel,
    isCheckingDataset,
    isIncompatible,
    datasetUnverified,
    modelError,
    hasModel,
    hasDataset,
    configValidation,
    rlMissing,
  } = useTrainingReadiness();
  const { startError, startBlocked, stopRequested, startTrainingRun } =
    useTrainingActions();
  const pythonRewardRefusal = usePythonRewardRefusal();

  const disabled = startBlocked || !isReady || pythonRewardRefusal !== null;
  const buttonLabel = t(
    resolveStartTrainingButtonLabelKey({
      stopRequested,
      startBlocked,
      isLoadingModel,
      isCheckingDataset,
      hasModel,
      hasDataset,
    }),
  );
  const errorMessage = resolveStartTrainingError({
    t,
    startError,
    modelError,
    isIncompatible,
    isAudioModel,
    isDatasetAudio,
    datasetUnverified,
    hasModel,
    hasDataset,
    datasetSource,
    configValidation,
    rlMissing,
    pythonRewardRefusal,
  });
  const isWarning =
    !(
      startError ||
      isIncompatible ||
      !configValidation.ok ||
      rlMissing.length > 0
    ) &&
    !!(modelError || datasetUnverified);
  const showsModelWarning =
    !!modelError &&
    !startError &&
    !isIncompatible &&
    configValidation.ok &&
    hasModel &&
    hasDataset;

  return (
    <div className="flex flex-col gap-2">
      <Button
        size="lg"
        className={cn(
          "w-full justify-center rounded-full text-ui-13p5 font-semibold tracking-tight",
          "bg-action text-background shadow-sm",
          "hover:opacity-90",
          "disabled:bg-[color-mix(in_oklab,var(--foreground)_calc(8%*var(--contrast-wash-gain,1)),transparent)] disabled:text-muted-foreground disabled:shadow-none dark:disabled:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]",
          "transition-colors duration-200",
        )}
        onClick={() => {
          startTrainingRun().catch(() => undefined);
        }}
        disabled={disabled}
      >
        <PlayIcon strokeWidth={1.75} className="size-4" />
        {buttonLabel}
      </Button>
      {errorMessage && (
        <div
          className={cn(
            "flex items-start justify-between gap-2 text-ui-11p5 leading-relaxed",
            isWarning ? "text-status-warning" : "text-destructive",
          )}
        >
          <p
            role={isWarning ? "status" : "alert"}
            className="min-w-0 break-words"
          >
            {errorMessage}
          </p>
          {showsModelWarning && (
            <button
              type="button"
              onClick={ensureModelDefaultsLoaded}
              className="inline-flex shrink-0 items-center gap-1 rounded-full px-1.5 py-0.5 font-medium text-foreground transition-colors hover:bg-[color-mix(in_oklab,var(--foreground)_calc(6%*var(--contrast-wash-gain,1)),transparent)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring"
            >
              <HugeiconsIcon
                icon={Refresh01Icon}
                strokeWidth={1.75}
                className="size-3"
              />
              {t("picker.retry")}
            </button>
          )}
        </div>
      )}
    </div>
  );
}
