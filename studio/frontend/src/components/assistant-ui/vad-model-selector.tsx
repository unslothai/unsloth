// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isAudioCppFolderId } from "@/features/audio/audio-cpp-catalog";
import { audioModelsForTask } from "@/features/audio/catalog";
import { audioRowMatchesWorkflow } from "@/features/audio/picker-filter";
import { ModelSelector } from "@/features/model-picker";
import { AUDIO_CATALOG } from "@/features/model-picker/components/model-selector/model-catalog";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { type FC, useMemo } from "react";

interface VadModelSelectorProps {
  value: string;
  ggufVariant?: string;
  onValueChange: (id: string, variant?: string) => void;
  loaded?: boolean;
  onClose?: () => void;
}

const detectRow = (row: Parameters<typeof audioRowMatchesWorkflow>[0]) =>
  audioRowMatchesWorkflow(row, "detect");

export const VadModelSelector: FC<VadModelSelectorProps> = ({
  value,
  ggufVariant,
  onValueChange,
  loaded = false,
  onClose,
}) => {
  const t = useT();
  const models = useMemo(() => audioModelsForTask("vad"), []);
  return (
    <ModelSelector
      models={models}
      rowFilter={detectRow}
      value={value}
      activeGgufVariant={ggufVariant || undefined}
      loaded={loaded}
      loadedModelIdOverride={loaded ? value : undefined}
      onValueChange={(id, meta) => {
        if (!isAudioCppFolderId(id)) {
          toast.info(t("voicePanel.ggufDetectorsOnly"));
          return;
        }
        onValueChange(id, meta.ggufVariant);
      }}
      variant="ghost"
      className="!h-8.5"
      task={["voice-activity-detection"]}
      catalog={AUDIO_CATALOG}
      embedded={true}
      open={true}
      onOpenChange={(next) => {
        if (!next) onClose?.();
      }}
    />
  );
};
