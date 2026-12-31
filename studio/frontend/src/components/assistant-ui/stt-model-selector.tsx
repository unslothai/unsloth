// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isAudioCppFolderId } from "@/features/audio/audio-cpp-catalog";
import { audioModelsForTask } from "@/features/audio/catalog";
import { isNpuSttModel, npuSttModels } from "@/features/audio/npu-speech";
import { audioRowMatchesWorkflow } from "@/features/audio/picker-filter";
import {
  sttRepoIdForSidecarKey,
  sttSidecarKeyFor,
} from "@/features/audio/stt-artifacts";
import { fetchSttStatusLight } from "@/features/chat/adapters/studio-model-dictation-adapter";
import { ModelSelector } from "@/features/model-picker";
import { AUDIO_CATALOG } from "@/features/model-picker/components/model-selector/model-catalog";
import {
  MTMD_STT_MODELS,
  STT_PICKER_MODELS,
  type SttModel,
  sttModelName,
} from "@/features/settings/stores/stt-model-catalog";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { type FC, useEffect, useMemo, useState } from "react";

interface SttModelSelectorProps {
  value: string;
  ggufVariant?: string;
  onValueChange: (id: string, variant?: string) => void;
  disabled?: boolean;
  ready?: boolean;
  className?: string;
}

const transcribeRow = (row: Parameters<typeof audioRowMatchesWorkflow>[0]) =>
  audioRowMatchesWorkflow(row, "transcribe");

function sttRepoForKey(key: string): string {
  if (isAudioCppFolderId(key) || isNpuSttModel(key)) return key;
  if (key.startsWith("audiocpp-"))
    return sttRepoIdForSidecarKey(key, "audiocpp");
  if (MTMD_STT_MODELS.has(key as SttModel))
    return sttRepoIdForSidecarKey(key, "mtmd");
  return sttRepoIdForSidecarKey(key, "transformers");
}

export const SttModelSelector: FC<SttModelSelectorProps> = ({
  value,
  ggufVariant,
  onValueChange,
  disabled = false,
  ready = false,
  className,
}) => {
  const [open, setOpen] = useState(false);
  const [npuModels, setNpuModels] = useState<readonly string[]>([]);
  useEffect(() => {
    if (!open) return;
    fetchSttStatusLight().then(
      (status) => setNpuModels(npuSttModels(status)),
      () => setNpuModels([]),
    );
  }, [open]);
  const models = useMemo(
    () => [
      ...npuModels.map((id) => ({
        id,
        name: sttModelName(id),
        description: "Speech-to-text",
      })),
      ...audioModelsForTask("stt"),
    ],
    [npuModels],
  );
  const repo = sttRepoForKey(value);

  return (
    <div
      className={cn(
        "flex min-w-0 items-center gap-1",
        disabled && "pointer-events-none opacity-50",
      )}
      aria-disabled={disabled || undefined}
      title={disabled ? "Select a chat model first" : undefined}
    >
      <ModelSelector
        models={models}
        rowFilter={transcribeRow}
        value={repo}
        activeGgufVariant={ggufVariant || undefined}
        loaded={ready}
        loadedModelIdOverride={ready ? repo : undefined}
        onValueChange={(picked, meta) => {
          const key = sttSidecarKeyFor(picked);
          if (
            !isAudioCppFolderId(key) &&
            !isNpuSttModel(key) &&
            !STT_PICKER_MODELS.includes(key as SttModel)
          ) {
            toast.info("Voice mode can't listen with that model yet.");
            return;
          }
          onValueChange(key, meta.ggufVariant);
        }}
        variant="ghost"
        className={cn("!h-8.5", className)}
        task={["automatic-speech-recognition"]}
        catalog={AUDIO_CATALOG}
        placeholder="Select listening model"
        open={!disabled && open}
        onOpenChange={(next) => setOpen(!disabled && next)}
      />
    </div>
  );
};
