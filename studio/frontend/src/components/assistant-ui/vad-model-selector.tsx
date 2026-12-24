// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isAudioCppFolderId } from "@/features/audio/audio-cpp-catalog";
import { audioModelsForTask } from "@/features/audio/catalog";
import { audioRowMatchesWorkflow } from "@/features/audio/picker-filter";
import { ModelSelector } from "@/features/model-picker";
import { AUDIO_CATALOG } from "@/features/model-picker/components/model-selector/model-catalog";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { type FC, useMemo, useState } from "react";

interface VadModelSelectorProps {
  value: string;
  ggufVariant?: string;
  onValueChange: (id: string, variant?: string) => void;
  disabled?: boolean;
  loaded?: boolean;
  className?: string;
}

const detectRow = (row: Parameters<typeof audioRowMatchesWorkflow>[0]) =>
  audioRowMatchesWorkflow(row, "detect");

export const VadModelSelector: FC<VadModelSelectorProps> = ({
  value,
  ggufVariant,
  onValueChange,
  disabled = false,
  loaded = false,
  className,
}) => {
  const [open, setOpen] = useState(false);
  const models = useMemo(() => audioModelsForTask("vad"), []);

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
        rowFilter={detectRow}
        value={value}
        activeGgufVariant={ggufVariant || undefined}
        loaded={loaded}
        loadedModelIdOverride={loaded ? value : undefined}
        onValueChange={(id, meta) => {
          if (!isAudioCppFolderId(id)) {
            toast.info(
              "Voice mode detects speech with the GGUF audio detectors only.",
            );
            return;
          }
          onValueChange(id, meta.ggufVariant);
        }}
        variant="ghost"
        className={cn("!h-8.5", className)}
        task={["voice-activity-detection"]}
        catalog={AUDIO_CATALOG}
        placeholder="Select speech detector"
        open={!disabled && open}
        onOpenChange={(next) => setOpen(!disabled && next)}
      />
    </div>
  );
};
