// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Checkbox } from "@/components/ui/checkbox";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import { Input } from "@/components/ui/input";
import { usePlatformStore } from "@/config/env";
import {
  getUiTargetModules,
  isCptTargetModuleActive,
  toggleCptTargetModule,
} from "@/config/training";
import {
  isTrainingLoraVariantSupportedOnDevice,
  showsAudioLoraSwitch,
  showsImageLoraSwitches,
  useTrainingConfigStore,
} from "@/features/training";
import { useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { isAdapterMethod } from "@/types/training";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import {
  HYPERPARAMETERS_GUIDE_URL,
  ParamsRow,
  ParamsSliderRow,
} from "./params-section-controls";
import { selectableOptionStateClassName } from "./params-section-styles";

export function LoraParamsSection(): ReactElement | null {
  const t = useT();
  const deviceType = usePlatformStore((state) => state.deviceType);
  const store = useTrainingConfigStore(
    useShallow((state) => ({
      trainingMethod: state.trainingMethod,
      modelType: state.modelType,
      isDecision: state.modelType === "decision",
      isEmbeddingModel: state.isEmbeddingModel,
      isEmbedding: state.isEmbeddingModel || state.modelType === "embeddings",
      isVisionModel: state.isVisionModel,
      isDatasetImage: state.isDatasetImage,
      isAudioInputModel: state.isAudioInputModel,
      isDatasetAudio: state.isDatasetAudio,
      loraRank: state.loraRank,
      loraAlpha: state.loraAlpha,
      loraDropout: state.loraDropout,
      loraVariant: state.loraVariant,
      loraPlusRatio: state.loraPlusRatio,
      finetuneVisionLayers: state.finetuneVisionLayers,
      finetuneLanguageLayers: state.finetuneLanguageLayers,
      finetuneAttentionModules: state.finetuneAttentionModules,
      finetuneMLPModules: state.finetuneMLPModules,
      finetuneAudioLayers: state.finetuneAudioLayers,
      targetModules: state.targetModules,
      setLoraRank: state.setLoraRank,
      setLoraAlpha: state.setLoraAlpha,
      setLoraDropout: state.setLoraDropout,
      setLoraVariant: state.setLoraVariant,
      setLoraPlusRatio: state.setLoraPlusRatio,
      setFinetuneVisionLayers: state.setFinetuneVisionLayers,
      setFinetuneLanguageLayers: state.setFinetuneLanguageLayers,
      setFinetuneAttentionModules: state.setFinetuneAttentionModules,
      setFinetuneMLPModules: state.setFinetuneMLPModules,
      setFinetuneAudioLayers: state.setFinetuneAudioLayers,
      setTargetModules: state.setTargetModules,
    })),
  );
  // Only mounted in advanced mode, so start expanded.
  const [open, setOpen] = useState(true);
  const isCpt = store.trainingMethod === "cpt";
  const showVisionLora = showsImageLoraSwitches(store);
  const showAudioLora = showsAudioLoraSwitch(store, deviceType === "mac");
  // `isVisionModel` can go stale, so this blocks only a NEW selection.
  const doraNeedsVisionOff =
    deviceType === "mac" && showVisionLora && store.finetuneVisionLayers;

  if (!isAdapterMethod(store.trainingMethod)) {
    return null;
  }

  return (
    <Collapsible open={open} onOpenChange={setOpen}>
      <CollapsibleTrigger className="flex w-full cursor-pointer items-center gap-1.5 text-xs text-muted-foreground">
        <HugeiconsIcon
          icon={ChevronDownStandardIcon}
          className={`size-3.5 transition-transform ${open ? "rotate-180" : ""}`}
        />
        {t("studio.params.loraSettings")}
      </CollapsibleTrigger>
      <CollapsibleContent className="mt-3 data-[state=open]:overflow-visible">
        <div className="pt-1.5 flex flex-col gap-4">
          <ParamsSliderRow
            label={t("studio.params.rank")}
            tooltip={t("studio.params.rankTooltip")}
            docsHref={HYPERPARAMETERS_GUIDE_URL}
            value={store.loraRank}
            onChange={store.setLoraRank}
            min={4}
            max={128}
            step={4}
          />
          <ParamsSliderRow
            label={t("studio.params.alpha")}
            tooltip={t("studio.params.alphaTooltip")}
            docsHref={HYPERPARAMETERS_GUIDE_URL}
            value={store.loraAlpha}
            onChange={store.setLoraAlpha}
            min={4}
            max={256}
            step={4}
          />
          <ParamsSliderRow
            label={t("studio.params.dropout")}
            tooltip={t("studio.params.dropoutTooltip")}
            docsHref={HYPERPARAMETERS_GUIDE_URL}
            value={store.loraDropout}
            onChange={store.setLoraDropout}
            min={0}
            max={0.5}
            step={0.01}
          />
          {!store.isDecision && !store.isEmbedding && deviceType !== "mac" && (
            <ParamsRow
              label={t("studio.params.loraPlusRatio")}
              tooltip={t("studio.params.loraPlusRatioTooltip")}
            >
              <Input
                type="number"
                step="1"
                min="0"
                max="1024"
                placeholder="-"
                value={store.loraPlusRatio ?? ""}
                onChange={(event) => {
                  const raw = event.target.value.trim();
                  store.setLoraPlusRatio(raw === "" ? null : Number(raw));
                }}
                className="w-28 font-mono"
              />
            </ParamsRow>
          )}

          {(showVisionLora || showAudioLora) && (
            <div className="flex flex-col gap-2 pt-1">
              {(
                [
                  [
                    "finetuneVisionLayers",
                    t("studio.params.visionLayers"),
                    store.finetuneVisionLayers,
                    store.setFinetuneVisionLayers,
                    showVisionLora,
                  ],
                  [
                    "finetuneLanguageLayers",
                    t("studio.params.languageLayers"),
                    store.finetuneLanguageLayers,
                    store.setFinetuneLanguageLayers,
                    true,
                  ],
                  [
                    "finetuneAudioLayers",
                    t("studio.params.audioLayers"),
                    store.finetuneAudioLayers,
                    store.setFinetuneAudioLayers,
                    showAudioLora,
                  ],
                  [
                    "finetuneAttentionModules",
                    t("studio.params.attentionModules"),
                    store.finetuneAttentionModules,
                    store.setFinetuneAttentionModules,
                    true,
                  ],
                  [
                    "finetuneMLPModules",
                    t("studio.params.mlpModules"),
                    store.finetuneMLPModules,
                    store.setFinetuneMLPModules,
                    true,
                  ],
                ] as const
              )
                .filter(([, , , , shown]) => shown)
                .map(([key, label, value, setter]) => (
                <div key={key} className="flex items-center gap-2">
                  <Checkbox
                    id={key}
                    checked={value}
                    onCheckedChange={(nextValue) => setter(!!nextValue)}
                  />
                  <label
                    htmlFor={key}
                    className="text-xs cursor-pointer text-muted-foreground"
                  >
                    {label}
                  </label>
                </div>
              ))}
            </div>
          )}

          {!(showVisionLora || showAudioLora || store.isDecision) && (
            <div className="flex flex-col gap-2 pt-1">
              <span className="text-xs font-medium text-muted-foreground">
                {t("studio.params.targetModules")}
              </span>
              <div className="flex flex-wrap gap-1.5">
                {getUiTargetModules(isCpt).map((module) => {
                  const active = isCptTargetModuleActive(
                    store.targetModules,
                    module,
                  );
                  return (
                    <button
                      key={module}
                      type="button"
                      aria-pressed={active}
                      onClick={() =>
                        store.setTargetModules(
                          toggleCptTargetModule(store.targetModules, module),
                        )
                      }
                      className={`cursor-pointer rounded-full border px-2.5 py-0.5 text-ui-11 font-mono transition-colors ${selectableOptionStateClassName(active)} ${
                        active ? "text-foreground" : "text-muted-foreground"
                      }`}
                    >
                      {module}
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {!store.isDecision && (
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              {(
                [
                  {
                    value: "lora",
                    label: t("studio.params.enableLora"),
                    desc: t("studio.params.trainWithLora"),
                  },
                  {
                    value: "rslora",
                    label: "RS-LoRA",
                    desc: t("studio.params.stableRank"),
                  },
                  {
                    value: "loftq",
                    label: "LoftQ",
                    desc: t("studio.params.memoryEfficient"),
                  },
                  {
                    value: "dora",
                    label: "DoRA",
                    desc: t("studio.params.weightDecomposed"),
                  },
                  {
                    value: "pissa",
                    label: "PiSSA",
                    desc: t("studio.params.pissaInit"),
                  },
                ] as const
              )
                .filter(
                  (option) => option.value !== "pissa" || !store.isEmbedding,
                )
                .map((option) => {
                  const unsupportedOnMlx =
                    !isTrainingLoraVariantSupportedOnDevice(
                      option.value,
                      store.trainingMethod,
                      deviceType,
                    );
                  const needsVisionOff =
                    option.value === "dora" && doraNeedsVisionOff;
                  const needs16bit =
                    option.value === "pissa" &&
                    store.trainingMethod === "qlora";
                  return (
                    <button
                      key={option.value}
                      type="button"
                      disabled={
                        unsupportedOnMlx || needsVisionOff || needs16bit
                      }
                      aria-pressed={store.loraVariant === option.value}
                      onClick={() => store.setLoraVariant(option.value)}
                      className={`flex-1 corner-squircle rounded-md border px-3 py-2 text-left transition-colors cursor-pointer disabled:cursor-not-allowed disabled:opacity-60 ${selectableOptionStateClassName(store.loraVariant === option.value)}`}
                    >
                      <p className="text-xs font-medium">{option.label}</p>
                      <p className="text-ui-10 text-muted-foreground">
                        {unsupportedOnMlx
                          ? t("studio.params.notSupportedAppleSilicon")
                          : needsVisionOff
                            ? t("studio.params.doraNeedsVisionLayersOff")
                            : needs16bit
                              ? t("studio.params.pissaNeeds16bit")
                              : option.desc}
                      </p>
                    </button>
                  );
                })}
            </div>
          )}
        </div>
      </CollapsibleContent>
    </Collapsible>
  );
}
