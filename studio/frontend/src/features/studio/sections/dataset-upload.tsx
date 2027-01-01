// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { FieldHint } from "@/components/field-hint";
import { PICKER_FOCUS_VISIBLE_CLASS } from "@/components/resource-picker/picker-focus";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Spinner } from "@/components/ui/spinner";
import { datasetDisplayName } from "@/features/dataset-picker";
import {
  TRAINING_DATASET_UPLOAD_ACCEPT,
  useTrainingConfigStore,
} from "@/features/training";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import {
  Cancel01Icon,
  FileAttachmentIcon,
  PlusSignIcon,
  Upload01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type RefObject, Suspense, lazy, useId, useRef } from "react";
import { DocumentUploadRedirectDialog } from "./document-upload-redirect-dialog";
import {
  type DatasetUploads,
  TRAINING_UPLOAD_ACCEPT,
  TRAINING_UPLOAD_EXTENSIONS,
  TRAINING_UPLOAD_LABEL,
} from "./use-dataset-uploads";

const FolderBrowser = lazy(() =>
  import("@/features/model-picker").then((module) => ({
    default: module.FolderBrowser,
  })),
);

function DatasetBrowser({ uploads }: { uploads: DatasetUploads }) {
  const t = useT();
  const purpose = uploads.browsingFor;
  if (!purpose) {
    return null;
  }
  return (
    <Suspense fallback={null}>
      <FolderBrowser
        open={true}
        onOpenChange={(open) => {
          if (!open) uploads.setBrowsingFor(null);
        }}
        onSelect={(path) => uploads.addServerDataset(path, purpose)}
        files={TRAINING_UPLOAD_EXTENSIONS}
        title={t("studio.dataset.chooseTitle")}
        description={t("studio.dataset.inPlaceDetails")}
        confirmLabel={t("studio.dataset.chooseConfirm")}
        showModelHints={false}
      />
    </Suspense>
  );
}

function DatasetImportOption({
  label,
  checked,
  disabled,
  onChange,
}: {
  label: string;
  checked: boolean;
  disabled: boolean;
  onChange: (checked: boolean) => void;
}) {
  const id = useId();
  return (
    <label htmlFor={id} className="flex w-fit items-center gap-2 text-xs text-muted-foreground">
      <Checkbox
        id={id}
        checked={checked}
        disabled={disabled}
        onCheckedChange={(value) => onChange(value === true)}
      />
      {label}
    </label>
  );
}

/** Over an SSH tunnel the server looks local, but the file is on the computer with the browser. */
function UploadInstead({
  uploads,
  input,
}: {
  uploads: DatasetUploads;
  input: RefObject<HTMLInputElement | null>;
}) {
  const t = useT();
  if (!uploads.inPlace || uploads.nativePicker) {
    return null;
  }
  return (
    <button
      type="button"
      disabled={uploads.isUploading}
      onClick={() => input.current?.click()}
      className="shrink-0 cursor-pointer underline-offset-2 hover:text-foreground hover:underline"
    >
      {t("studio.wizard.uploadLocalLabel")}
    </button>
  );
}

export function DatasetUploadField({ uploads }: { uploads: DatasetUploads }) {
  const t = useT();
  const fileInputRef = useRef<HTMLInputElement>(null);
  return (
    <div className="flex flex-col gap-2">
      <span className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
        {uploads.inPlace
          ? t("studio.dataset.addLocalLabel")
          : t("studio.wizard.uploadLocalLabel")}
        <FieldHint
          text={
            uploads.inPlace
              ? t("studio.dataset.inPlaceDetails")
              : t("studio.dataset.uploadDetailsTooltip", {
                  limit: uploads.uploadLimitLabel,
                })
          }
          label={t("studio.dataset.uploadDetails")}
        />
      </span>
      <button
        id={uploads.datasetDropTargetId}
        type="button"
        disabled={uploads.isUploading}
        onClick={() => {
          if (!uploads.chooseDataset("train")) fileInputRef.current?.click();
        }}
        onDrop={uploads.handleDatasetDrop}
        onDragOver={uploads.handleDatasetDragOver}
        onDragLeave={() => uploads.setIsDatasetDragOver(false)}
        className={cn(
          "group relative flex h-9 w-full select-none items-center justify-center gap-2 rounded-full border border-dashed px-3 text-center transition-colors",
          "border-[color-mix(in_oklab,var(--foreground)_calc(15%*var(--contrast-edge-gain,1)),transparent)] dark:border-[rgb(255_255_255_/_calc(0.15*var(--contrast-edge-gain,1)))]",
          "hover:border-[color-mix(in_oklab,var(--foreground)_calc(30%*var(--contrast-edge-gain,1)),transparent)] hover:bg-[color-mix(in_oklab,var(--foreground)_calc(2%*var(--contrast-wash-gain,1)),transparent)] dark:hover:border-[rgb(255_255_255_/_calc(0.3*var(--contrast-edge-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.025*var(--contrast-wash-gain,1)))]",
          PICKER_FOCUS_VISIBLE_CLASS,
          uploads.isDatasetDragOver &&
            "border-[color-mix(in_oklab,var(--foreground)_calc(45%*var(--contrast-edge-gain,1)),transparent)] bg-[color-mix(in_oklab,var(--foreground)_calc(4%*var(--contrast-wash-gain,1)),transparent)] dark:border-[rgb(255_255_255_/_calc(0.4*var(--contrast-edge-gain,1)))] dark:bg-[rgb(255_255_255_/_calc(0.05*var(--contrast-wash-gain,1)))]",
          uploads.isUploading && "cursor-progress opacity-80",
        )}
      >
        {uploads.isUploading ? (
          <Spinner className="size-3.5 text-muted-foreground" />
        ) : (
          <HugeiconsIcon
            icon={PlusSignIcon}
            strokeWidth={1.5}
            className="size-3.5 text-muted-foreground"
          />
        )}
        <span className="truncate text-ui-12p5 text-foreground/85">
          {uploads.isUploading
            ? t("studio.dataset.uploading")
            : uploads.isDatasetDragOver
              ? t("studio.wizard.releaseToUpload")
              : uploads.inPlace
                ? t("studio.dataset.dropOrChoose")
                : t("studio.dataset.dropFileOrClick")}
        </span>
      </button>
      <div className="flex items-center justify-between gap-2 text-ui-10 text-muted-foreground">
        <p className="truncate">{TRAINING_UPLOAD_LABEL}</p>
        {uploads.nativePicker && (
          // The system's dialog shows either files or folders.
          <button
            type="button"
            disabled={uploads.isUploading}
            onClick={() => uploads.chooseDataset("train", true)}
            className="shrink-0 cursor-pointer underline-offset-2 hover:text-foreground hover:underline"
          >
            {t("studio.dataset.chooseFolder")}
          </button>
        )}
        <UploadInstead uploads={uploads} input={fileInputRef} />
      </div>
      <DatasetImportOption
        label={t("studio.dataset.importPandasJson")}
        checked={uploads.pandasJson}
        disabled={uploads.isUploading}
        onChange={uploads.setPandasJson}
      />
      <DatasetImportOption
        label={t("studio.dataset.importSemicolonCsv")}
        checked={uploads.semicolonCsv}
        disabled={uploads.isUploading}
        onChange={uploads.setSemicolonCsv}
      />
      <input
        ref={fileInputRef}
        type="file"
        accept={TRAINING_UPLOAD_ACCEPT}
        className="hidden"
        onChange={(event) => {
          uploads.handleDatasetFileChange(event).catch(() => undefined);
        }}
      />
      <DocumentUploadRedirectDialog
        open={uploads.documentRedirectOpen}
        onOpenChange={uploads.setDocumentRedirectOpen}
        fileName={uploads.redirectFileName}
        onOpenLearningRecipes={uploads.handleOpenLearningRecipes}
      />
      <DatasetBrowser uploads={uploads} />
    </div>
  );
}

export function EvaluationDatasetUpload({
  uploads,
}: {
  uploads: DatasetUploads;
}) {
  const t = useT();
  const evalFileInputRef = useRef<HTMLInputElement>(null);
  const datasetSource = useTrainingConfigStore((state) => state.datasetSource);
  const uploadedFile = useTrainingConfigStore((state) => state.uploadedFile);
  const uploadedEvalFile = useTrainingConfigStore(
    (state) => state.uploadedEvalFile,
  );
  const setUploadedEvalFile = useTrainingConfigStore(
    (state) => state.setUploadedEvalFile,
  );

  if (datasetSource !== "upload" || !uploadedFile) {
    return null;
  }

  return (
    <div className="rounded-lg border bg-muted/20 px-3.5 py-3">
      <p className="mb-2 text-xs font-medium text-muted-foreground">
        {t("studio.dataset.evalDataset")}
      </p>
      {uploadedEvalFile ? (
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 overflow-hidden">
            <HugeiconsIcon
              icon={FileAttachmentIcon}
              className="size-3.5 shrink-0 text-muted-foreground"
            />
            <span className="truncate text-xs">
              {datasetDisplayName(uploadedEvalFile)}
            </span>
          </div>
          <Button
            variant="ghost"
            size="sm"
            aria-label={`${t("studio.dataset.clear")} ${t(
              "studio.dataset.evalDataset",
            )}`}
            className="h-6 w-6 shrink-0 cursor-pointer p-0"
            onClick={() => setUploadedEvalFile(null)}
          >
            <HugeiconsIcon icon={Cancel01Icon} className="size-3.5" />
          </Button>
        </div>
      ) : (
        <div className="flex flex-col gap-1.5">
          <Button
            variant="outline"
            size="sm"
            className="w-full cursor-pointer gap-1.5"
            disabled={uploads.isUploading}
            onClick={() => {
              if (!uploads.chooseDataset("eval")) {
                evalFileInputRef.current?.click();
              }
            }}
          >
            {uploads.isUploading ? (
              <Spinner className="size-3.5" />
            ) : (
              <HugeiconsIcon icon={Upload01Icon} className="size-3.5" />
            )}
            {uploads.isUploading
              ? t("studio.dataset.uploading")
              : uploads.inPlace
                ? t("studio.dataset.chooseEvalFile")
                : t("studio.dataset.uploadEvalFile")}
          </Button>
          <p className="text-ui-10 text-muted-foreground/80">
            {t("studio.dataset.evalDatasetDescription")}
          </p>
          <div className="text-ui-10 text-muted-foreground empty:hidden">
            <UploadInstead uploads={uploads} input={evalFileInputRef} />
          </div>
          <DatasetImportOption
            label={t("studio.dataset.importPandasJson")}
            checked={uploads.pandasEvalJson}
            disabled={uploads.isUploading}
            onChange={uploads.setPandasEvalJson}
          />
          <DatasetImportOption
            label={t("studio.dataset.importSemicolonCsv")}
            checked={uploads.semicolonEvalCsv}
            disabled={uploads.isUploading}
            onChange={uploads.setSemicolonEvalCsv}
          />
        </div>
      )}
      <input
        ref={evalFileInputRef}
        type="file"
        accept={TRAINING_DATASET_UPLOAD_ACCEPT}
        className="hidden"
        onChange={(event) => {
          uploads.handleEvalFileChange(event).catch(() => undefined);
        }}
      />
    </div>
  );
}
