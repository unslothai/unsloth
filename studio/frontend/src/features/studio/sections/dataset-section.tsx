// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { DatasetSelector } from "@/features/dataset-picker";
import { useTrainingConfigStore } from "@/features/training";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { ChefHatIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import { type ReactNode, useEffect } from "react";
import { useShallow } from "zustand/react/shallow";
import { DatasetAdvancedSettingsSection } from "./dataset-advanced-settings-section";
import { DatasetSelectionSection } from "./dataset-selection";
import { DatasetUploadField } from "./dataset-upload";
import { FieldHint } from "./field-hint";
import { S3ConfigForm } from "./s3-config-form";
import { useDatasetUploads } from "./use-dataset-uploads";
import { useLocalDatasetInventory } from "./use-local-dataset-inventory";

function FieldLabel({
  children,
  hint,
  hintLabel,
}: {
  children: ReactNode;
  hint?: string;
  hintLabel?: string;
}) {
  return (
    <span className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
      {children}
      {hint ? <FieldHint text={hint} label={hintLabel ?? hint} /> : null}
    </span>
  );
}

export function DatasetPanel() {
  const t = useT();
  const navigate = useNavigate();
  const {
    datasetSource,
    restoreBrowseDatasetSource,
    isVisionModel,
    modelType,
  } = useTrainingConfigStore(
    useShallow((state) => ({
      datasetSource: state.datasetSource,
      restoreBrowseDatasetSource: state.restoreBrowseDatasetSource,
      isVisionModel: state.isVisionModel,
      modelType: state.modelType,
    })),
  );
  const localDatasetInventory = useLocalDatasetInventory(datasetSource);
  const uploads = useDatasetUploads();
  const isVisionTraining = (modelType ?? "text") === "vision" || isVisionModel;

  useEffect(() => {
    if (datasetSource === "s3" && isVisionTraining) {
      restoreBrowseDatasetSource();
      toast.info(t("studio.training.validation.s3MultimodalUnsupported"), {
        id: "training-s3-multimodal-source-reset",
      });
    }
  }, [datasetSource, isVisionTraining, restoreBrowseDatasetSource, t]);

  return (
    <div className="flex min-w-0 flex-col gap-5">
      {datasetSource === "s3" && <S3ConfigForm />}

      {datasetSource !== "s3" && (
        <div className="grid grid-cols-1 items-start gap-4 @lg/train-section:grid-cols-2 @lg/train-section:gap-5">
          <div className="flex flex-col gap-2">
            <div className="flex items-center justify-between gap-2">
              <FieldLabel
                hint={t("studio.wizard.datasetTooltip")}
                hintLabel={t("studio.wizard.datasetLabel")}
              >
                {t("studio.wizard.datasetLabel")}
              </FieldLabel>
              <Button
                type="button"
                variant="ghost"
                size="xs"
                className="-my-1 text-muted-foreground"
                onClick={() => void navigate({ to: "/data-recipes" })}
              >
                <HugeiconsIcon icon={ChefHatIcon} strokeWidth={1.75} />
                {t("studio.wizard.createDataset")}
              </Button>
            </div>
            <DatasetSelector />
          </div>
          <DatasetUploadField uploads={uploads} />
        </div>
      )}

      <DatasetSelectionSection
        localDatasets={localDatasetInventory.rows}
        localInventorySettled={localDatasetInventory.settled}
        uploads={uploads}
      />
      <DatasetAdvancedSettingsSection />
    </div>
  );
}
