// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { GpuIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { usePlatformStore } from "@/config/env";
import { useInferenceGpuDevices, useInferenceGpuInfo } from "@/hooks/use-gpu-info";
import { useT } from "@/i18n";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { isExternalModelId } from "../external-providers";
import {
  placementChip,
  placementPool,
  placementResident,
} from "../lib/partial-offload";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";

/** Where the loaded GGUF's weights landed, for as long as it stays loaded (#24609). The load toast says it once;
 *  this keeps "N of M layers on the GPU" and the VRAM / RAM / mmap split one hover away, and a click copies it. */
export function LoadedPlacementChip() {
  const t = useT();
  const placement = useChatRuntimeStore((s) => s.loadedPlacement);
  const checkpoint = useChatRuntimeStore((s) => s.params.checkpoint);
  const variant = useChatRuntimeStore((s) => s.activeGgufVariant);
  const loadedModels = useChatRuntimeStore((s) => s.loadedModels);
  const loading = useChatRuntimeStore((s) => s.modelLoading);
  const loadedGpuIds = useChatRuntimeStore((s) => s.loadedGpuIds);
  const loadedGpuIndexKind = useChatRuntimeStore((s) => s.loadedGpuIndexKind);
  const appleSilicon = usePlatformStore((s) => s.appleSilicon);
  const gpu = useInferenceGpuInfo(placement !== null);
  // llama.cpp's inventory: on a cross-vendor host the torch list names other GPUs.
  const devices = useInferenceGpuDevices();
  if (placement === null || loading || isExternalModelId(checkpoint)) return null;
  if (!placementResident(loadedModels, checkpoint, variant)) return null;
  // Without a GPU, "all layers on the CPU" is the only placement there is, not news.
  if (!gpu.available && !appleSilicon) return null;
  const pool = placementPool({ appleSilicon, devices, loadedGpuIds, loadedGpuIndexKind });
  const chip = placementChip(placement, t, pool);
  if (chip === null) return null;
  const title = t("generationStats.placement.title");
  const copy = async () => {
    if (await copyToClipboard(chip.summary)) {
      toast.success(t("generationStats.placement.copied"));
    }
  };
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          data-slot="loaded-placement-chip"
          data-tone={chip.tone}
          aria-label={`${title}: ${chip.summary}`}
          onClick={() => void copy()}
          className={cn(
            "flex h-9 shrink-0 items-center gap-1 rounded-full px-2 text-ui-12 tabular-nums transition-colors hover:bg-accent",
            chip.tone === "warn"
              ? "text-amber-700 dark:text-amber-400"
              : "text-muted-foreground",
          )}
        >
          <HugeiconsIcon
            icon={GpuIcon}
            strokeWidth={1.75}
            className="size-[calc(16px*var(--ui-space-scale,1))] shrink-0"
            aria-hidden={true}
          />
          {chip.label !== null && <span>{chip.label}</span>}
        </button>
      </TooltipTrigger>
      <TooltipContent side="top" className="flex max-w-80 flex-col gap-0.5">
        <span className="font-medium">{title}</span>
        {chip.layers !== null && <span>{chip.layers}</span>}
        {chip.memory !== null && (
          <span className="tabular-nums">{chip.memory}</span>
        )}
        <span className="opacity-70">
          {t("generationStats.placement.clickToCopy")}
        </span>
      </TooltipContent>
    </Tooltip>
  );
}
