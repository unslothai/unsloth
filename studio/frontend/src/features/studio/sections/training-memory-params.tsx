// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Checkbox } from "@/components/ui/checkbox";
import { Switch } from "@/components/ui/switch";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { TabsContent } from "@/components/ui/tabs";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { usePlatformStore } from "@/config/env";
import {
  isRawTextDatasetFormat,
  useTrainingConfigStore,
} from "@/features/training";
import { useT } from "@/i18n";
import {
  FULL_FINETUNING_PRECISIONS,
  LORA_BASE_PRECISIONS,
  QAT_SCHEMES,
  type FullFinetuningPrecision,
  type GgufInt8Base,
  type GradientCheckpointing,
  type LoraBasePrecision,
  type QatScheme,
} from "@/types/training";
import { InformationCircleIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useEffect, useId, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import { ParamsRow, ParamsSliderRow } from "./params-section-controls";
import { OffloadLayersParams } from "./training-offload-params";
import {
  int8FullFinetuningSupported,
  lowPrecisionSupported,
  loraPrecisionRefusal,
  offloadHardwareSupported,
  offloadSupported,
  qatDistillAllowed,
} from "@/features/training/api/mappers";
import { useSystemInfo } from "@/hooks/use-system";

const VISION_IMAGE_SIZE_PRESETS = [256, 384, 512, 768, 1024, 1536, 2048];

function PackingOption({
  isMac,
  checked,
  onChange,
}: {
  isMac: boolean;
  checked: boolean;
  onChange: (value: boolean) => void;
}): ReactElement {
  const t = useT();
  return (
    <div className="flex items-center gap-2">
      <Checkbox
        id="packing"
        checked={checked && !isMac}
        disabled={isMac}
        onCheckedChange={(value) => onChange(!!value)}
      />
      <label
        htmlFor="packing"
        className={`text-xs text-muted-foreground ${
          isMac ? "cursor-not-allowed opacity-60" : "cursor-pointer"
        }`}
      >
        {t("studio.params.enablePacking")}
      </label>
      {isMac && (
        <Tooltip>
          <TooltipTrigger asChild={true}>
            <button
              type="button"
              className="text-foreground/70 hover:text-foreground"
            >
              <HugeiconsIcon icon={InformationCircleIcon} className="size-3" />
            </button>
          </TooltipTrigger>
          <TooltipContent>
            Packing is not supported on Apple Silicon (MLX).
          </TooltipContent>
        </Tooltip>
      )}
    </div>
  );
}

function TrainOnCompletionsOption({
  checked,
  disabled,
  onChange,
}: {
  checked: boolean;
  disabled: boolean;
  onChange: (value: boolean) => void;
}): ReactElement {
  const t = useT();
  return (
    <div className="flex items-center gap-2">
      <Checkbox
        id="trainOnCompletions"
        checked={checked}
        disabled={disabled}
        onCheckedChange={(value) => onChange(!!value)}
      />
      <label
        htmlFor="trainOnCompletions"
        aria-disabled={disabled || undefined}
        title={
          disabled
            ? t("studio.dataset.streaming.completionsUnavailable")
            : undefined
        }
        className={`text-xs text-muted-foreground ${
          disabled ? "cursor-not-allowed opacity-60" : "cursor-pointer"
        }`}
      >
        {t("studio.params.assistantCompletionsOnly")}
      </label>
    </div>
  );
}

const LOW_PRECISION_LABELS: Record<string, string> = {
  fp8_lora: "FP8 LoRA",
  fp8: "FP8",
  fp8_block: "FP8 block",
  fp8_block_experts: "FP8 block + MoE",
  nvfp4: "NVFP4",
  mxfp4: "MXFP4",
  int4: "INT4",
  int8: "INT8",
  "int8-int4": "INT8 / INT4",
  "fp8-int4": "FP8 / INT4",
  "fp8-fp8": "FP8 / FP8",
  mxfp8: "MXFP8",
  cactus: "Cactus",
};

export function TrainingMemoryParams(): ReactElement {
  const t = useT();
  const isMac = usePlatformStore((state) => state.deviceType === "mac");
  // Core's LoRA precision verdict arrives some seconds after the Train page first asks for it: poll until it does.
  const [precisionPending, setPrecisionPending] = useState(false);
  const system = useSystemInfo({
    pollMs: precisionPending ? 5000 : undefined,
    probeLoraPrecision: true,
  });
  const precisionUnknown =
    system.status === "ready" && system.lora_precision_support === null;
  useEffect(() => setPrecisionPending(precisionUnknown), [precisionUnknown]);
  const store = useTrainingConfigStore(
    useShallow((state) => ({
      selectedModel: state.selectedModel,
      trainingMethod: state.trainingMethod,
      datasetFormat: state.datasetFormat,
      datasetStreaming: state.datasetStreaming,
      packing: state.packing,
      trainOnCompletions: state.trainOnCompletions,
      gradientCheckpointing: state.gradientCheckpointing,
      ggufInt8Base: state.ggufInt8Base,
      loraBasePrecision: state.loraBasePrecision,
      qatScheme: state.qatScheme,
      qatDistill: state.qatDistill,
      fullFinetuningPrecision: state.fullFinetuningPrecision,
      offloadOptimizerState: state.offloadOptimizerState,
      trainingGguf: state.trainingGguf,
      isVisionModel: state.isVisionModel,
      isEmbeddingModel: state.isEmbeddingModel,
      isAudioModel: state.isAudioModel,
      isDecision: state.modelType === "decision",
      modelType: state.modelType,
      isDatasetImage: state.isDatasetImage,
      visionImageSize: state.visionImageSize,
      setVisionImageSize: state.setVisionImageSize,
      setPacking: state.setPacking,
      setTrainOnCompletions: state.setTrainOnCompletions,
      setGradientCheckpointing: state.setGradientCheckpointing,
      setGgufInt8Base: state.setGgufInt8Base,
      setLoraBasePrecision: state.setLoraBasePrecision,
      setQatScheme: state.setQatScheme,
      setQatDistill: state.setQatDistill,
      setFullFinetuningPrecision: state.setFullFinetuningPrecision,
      setOffloadOptimizerState: state.setOffloadOptimizerState,
    })),
  );
  const showVisionLora = store.isVisionModel && store.isDatasetImage === true;
  const selectedModelLower = (store.selectedModel ?? "").toLowerCase();
  const showVisionImageSize =
    showVisionLora &&
    !(
      selectedModelLower.includes("deepseek") &&
      selectedModelLower.includes("ocr")
    );
  const showPacking = !(
    showVisionLora ||
    store.isEmbeddingModel ||
    store.isDecision
  );
  // Packed GGUF LoRA is NVIDIA / ROCm only.
  const showGgufInt8Base =
    !isMac &&
    store.trainingGguf != null &&
    store.trainingGguf.model === store.selectedModel;
  // Core's reason when its int8 / fp8 frozen-base kernels cannot run on this GPU: the pick is disabled, not hidden.
  const ggufInt8Refusal = loraPrecisionRefusal(system, "gguf_int8_base");
  const fp8LoraRefusal = loraPrecisionRefusal(system, "fp8_lora");
  const trainsOnCpu = usePlatformStore((state) => state.isCpuTrainingHost());
  const showLowPrecision = !isMac && lowPrecisionSupported(store, system, trainsOnCpu);
  const showLoraBasePrecision = showLowPrecision && store.trainingMethod !== "full";
  // INT8 Full Finetuning: NVIDIA compute capability 8.0+ with a Core that has it (from /api/system).
  const showFullFinetuningPrecision =
    showLowPrecision && int8FullFinetuningSupported(store, system, trainsOnCpu);
  const offloadOptimizerStateId = useId();
  // Unified-memory APUs already keep this state in RAM.
  const showOffloadOptimizerState = !isMac && offloadHardwareSupported(system);
  const showTrainOnCompletions = !(
    store.isEmbeddingModel ||
    store.isDecision ||
    store.trainingMethod === "cpt" ||
    isRawTextDatasetFormat(store.datasetFormat)
  );

  return (
    <TabsContent value="memory" className="mt-3 flex flex-col gap-3">
      {showVisionImageSize && (
        <ParamsRow
          label="Image Size"
          tooltip={
            <>
              Resize images by maximum side length. Default uses the model image
              size. Larger images use up more context. Does not upscale or
              change aspect ratio.{" "}
              <a
                href="https://unsloth.ai/docs/basics/vision-fine-tuning"
                target="_blank"
                rel="noopener noreferrer"
                className="text-primary underline"
              >
                Read more
              </a>
            </>
          }
        >
          <Select
            value={
              store.visionImageSize == null
                ? "default"
                : String(store.visionImageSize)
            }
            onValueChange={(value) =>
              store.setVisionImageSize(
                value === "default" ? null : Number(value),
              )
            }
          >
            <SelectTrigger className="w-32">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="default">Default</SelectItem>
              {store.visionImageSize != null &&
                !VISION_IMAGE_SIZE_PRESETS.includes(store.visionImageSize) && (
                  <SelectItem value={String(store.visionImageSize)}>
                    {store.visionImageSize}
                  </SelectItem>
                )}
              {VISION_IMAGE_SIZE_PRESETS.map((size) => (
                <SelectItem key={size} value={String(size)}>
                  {size}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </ParamsRow>
      )}
      <ParamsRow
        label={t("studio.params.gradCheckpoint")}
        tooltip={
          <>
            {t("studio.params.gradCheckpointTooltip")}{" "}
            <a
              href="https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide"
              target="_blank"
              rel="noopener noreferrer"
              className="text-primary underline"
            >
              {t("studio.params.readMore")}
            </a>
          </>
        }
      >
        <Select
          value={store.gradientCheckpointing}
          onValueChange={(value) =>
            store.setGradientCheckpointing(value as GradientCheckpointing)
          }
        >
          <SelectTrigger className="w-32">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="none">{t("studio.params.none")}</SelectItem>
            <SelectItem value="true">{t("studio.params.standard")}</SelectItem>
            {isMac ? (
              <SelectItem value="mlx">MLX</SelectItem>
            ) : (
              <SelectItem value="unsloth">Unsloth</SelectItem>
            )}
          </SelectContent>
        </Select>
      </ParamsRow>
      {showGgufInt8Base && (
        <>
          <ParamsRow
            label={t("studio.params.ggufInt8Base")}
            tooltip={t("studio.params.ggufInt8BaseTooltip")}
          >
            <Select
              value={store.ggufInt8Base}
              onValueChange={(value) =>
                store.setGgufInt8Base(value as GgufInt8Base)
              }
            >
              <SelectTrigger className="w-32" data-testid="gguf-int8-base">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="auto">
                  {t("studio.params.offloadAuto")}
                </SelectItem>
                <SelectItem
                  value="on"
                  disabled={ggufInt8Refusal != null}
                  title={ggufInt8Refusal ?? undefined}
                >
                  {t("studio.params.ggufInt8On")}
                </SelectItem>
                <SelectItem value="off">
                  {t("studio.params.offloadOff")}
                </SelectItem>
              </SelectContent>
            </Select>
          </ParamsRow>
          {ggufInt8Refusal != null && (
            <p
              className="-mt-2 text-xs text-muted-foreground"
              data-testid="gguf-int8-base-refusal"
            >
              {ggufInt8Refusal}
            </p>
          )}
        </>
      )}
      {showLoraBasePrecision && (
        <>
          <ParamsRow
            label={t("studio.params.loraBasePrecision")}
            tooltip={t("studio.params.loraBasePrecisionTooltip")}
          >
            <Select
              value={store.loraBasePrecision}
              onValueChange={(value) =>
                store.setLoraBasePrecision(value as LoraBasePrecision)
              }
            >
              <SelectTrigger className="w-40" data-testid="lora-base-precision">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {LORA_BASE_PRECISIONS.map((value) => (
                  <SelectItem
                    key={value}
                    value={value}
                    disabled={value === "fp8_lora" && fp8LoraRefusal != null}
                    title={
                      value === "fp8_lora"
                        ? (fp8LoraRefusal ?? undefined)
                        : undefined
                    }
                  >
                    {value === "default"
                      ? t("studio.params.precisionDefault")
                      : LOW_PRECISION_LABELS[value]}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </ParamsRow>
          {fp8LoraRefusal != null && store.loraBasePrecision === "fp8_lora" && (
            <p
              className="-mt-2 text-xs text-muted-foreground"
              data-testid="fp8-lora-refusal"
            >
              {fp8LoraRefusal}
            </p>
          )}
        </>
      )}
      {showFullFinetuningPrecision && (
        <ParamsRow
          label={t("studio.params.fullFinetuningPrecision")}
          tooltip={t("studio.params.fullFinetuningPrecisionTooltip")}
        >
          <Select
            value={store.fullFinetuningPrecision}
            onValueChange={(value) =>
              store.setFullFinetuningPrecision(value as FullFinetuningPrecision)
            }
          >
            <SelectTrigger
              className="w-32"
              data-testid="full-finetuning-precision"
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {FULL_FINETUNING_PRECISIONS.map((value) => (
                <SelectItem key={value} value={value}>
                  {value === "default"
                    ? t("studio.params.precisionDefault")
                    : LOW_PRECISION_LABELS[value]}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </ParamsRow>
      )}
      {showLowPrecision && (
        <>
          <ParamsRow
            label={t("studio.params.qatScheme")}
            tooltip={t("studio.params.qatSchemeTooltip")}
          >
            <Select
              value={store.qatScheme}
              onValueChange={(value) => store.setQatScheme(value as QatScheme)}
            >
              <SelectTrigger className="w-32" data-testid="qat-scheme">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {QAT_SCHEMES.map((value) => (
                  <SelectItem key={value} value={value}>
                    {value === "none"
                      ? t("studio.params.offloadOff")
                      : LOW_PRECISION_LABELS[value]}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </ParamsRow>
          <ParamsSliderRow
            label={t("studio.params.qatDistill")}
            tooltip={t("studio.params.qatDistillTooltip")}
            value={qatDistillAllowed(store) ? store.qatDistill : 0}
            onChange={store.setQatDistill}
            min={0}
            max={1}
            step={0.05}
            disabled={!qatDistillAllowed(store)}
            testId="qat-distill"
          />
        </>
      )}
      {!isMac &&
        offloadHardwareSupported(system) &&
        offloadSupported(store) && <OffloadLayersParams />}
      {showOffloadOptimizerState && (
        <ParamsRow
          label={t("studio.params.offloadOptimizerState")}
          htmlFor={offloadOptimizerStateId}
          tooltip={t("studio.params.offloadOptimizerStateTooltip")}
        >
          <Switch
            id={offloadOptimizerStateId}
            data-testid="offload-optimizer-state"
            checked={store.offloadOptimizerState}
            onCheckedChange={(checked) =>
              store.setOffloadOptimizerState(checked)
            }
          />
        </ParamsRow>
      )}
      {showPacking && (
        <PackingOption
          isMac={isMac}
          checked={store.packing}
          onChange={store.setPacking}
        />
      )}
      {showTrainOnCompletions && (
        <TrainOnCompletionsOption
          checked={store.trainOnCompletions}
          disabled={store.datasetStreaming}
          onChange={store.setTrainOnCompletions}
        />
      )}
    </TabsContent>
  );
}
