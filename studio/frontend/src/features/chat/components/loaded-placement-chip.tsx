// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { subscribeInferenceStatus } from "@/lib/model-lifecycle-events";
import { useCallback, useEffect, useRef } from "react";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { isTouchClick } from "@/components/ui/touch-click";
import { pinnedCheckpoint, servedCheckpoint } from "../../hub/lib/model-identity";
import { syncInferenceStatusToStore } from "../hooks/use-chat-model-runtime";
import type { InferenceStatusResponse } from "../types/api";
import { getInferenceStatus } from "../api/chat-api";
import { GpuIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { usePlatformStore } from "@/config/env";
import {
  cachedPinnableGpuIndexKind,
  useInferenceGpuDevices,
  useInferenceGpuInfo,
} from "@/hooks/use-gpu-info";
import { useT } from "@/i18n";
import { copyToClipboardFrom } from "@/lib/copy-to-clipboard";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { isExternalModelId } from "../external-providers";
import {
  placementChip,
  placementForSelection,
  placementPool,
  placementResident,
  samePlacement,
  selectionRecovering,
} from "../lib/partial-offload";
import {
  type LoadedPlacement,
  useChatRuntimeStore,
} from "../stores/chat-runtime-store";

/** Where the loaded GGUF's weights landed, for as long as it stays loaded (#24609). The load toast says it once;
 *  this keeps "N of M layers on the GPU" and the VRAM / RAM / mmap split one hover away, and a tap opens the same details with a copy action. */
export function LoadedPlacementChip() {
  const t = useT();
  const placement = useChatRuntimeStore((s) => s.loadedPlacement);
  const checkpoint = useChatRuntimeStore((s) => s.params.checkpoint);
  const variant = useChatRuntimeStore((s) => s.activeGgufVariant);
  const loadedModels = useChatRuntimeStore((s) => s.loadedModels);
  const loading = useChatRuntimeStore((s) => s.modelLoading);
  const diffusion = useChatRuntimeStore((s) => s.loadedIsDiffusion);
  const appleSilicon = usePlatformStore((s) => s.appleSilicon);
  const gpu = useInferenceGpuInfo(placement !== null);
  // llama.cpp's inventory: on a cross-vendor host the torch list names other GPUs.
  const devices = useInferenceGpuDevices();
  const served = servedCheckpoint(loadedModels, checkpoint, variant);
  const touchPress = useRef(false);
  const pending = useRef<AbortController | null>(null);
  const lastRead = useRef(0);
  const applyStatus = useCallback(
    (status: InferenceStatusResponse, shared: boolean) => {
      const current = useChatRuntimeStore.getState();
      if (
        current.modelLoading ||
        current.loadedModels !== loadedModels ||
        current.loadedPlacement !== placement ||
        current.params.checkpoint !== checkpoint ||
        current.activeGgufVariant !== variant
      )
        return null;
      // A recovering slot can briefly have no buffers.
      if (selectionRecovering(status, served, variant)) return null;
      const next = placementForSelection(status, served, variant);
      // The inventory also reports other slots. Only a targeted request can
      // treat a missing match as evidence that this selection is gone.
      if (shared && (!next || (variant && !status.gguf_variant))) return null;
      if (!samePlacement(next, placement)) {
        useChatRuntimeStore.setState({ loadedPlacement: next });
      }
      // Reconcile the picker through the normal sequenced sync only on a lost slot.
      if (!status.active_model) {
        void syncInferenceStatusToStore({
          includeLoras: false,
          preserveIdleUnloaded: true,
          quiet: true,
        });
      }
      return next;
    },
    [checkpoint, loadedModels, placement, served, variant],
  );

  const refresh = useCallback(async () => {
    lastRead.current = performance.now();
    pending.current?.abort();
    const request = new AbortController();
    pending.current = request;
    const timeout = window.setTimeout(() => request.abort(), 5000);
    try {
      // Pinned: another quant loaded since then answers to the bare repo id.
      const status = await getInferenceStatus(request.signal, pinnedCheckpoint(served, variant));
      return request.signal.aborted ? null : applyStatus(status, false);
    } catch {
      // Keep the last display on transient failures, but never copy unverified placement.
      return null;
    } finally {
      window.clearTimeout(timeout);
      if (pending.current === request) pending.current = null;
    }
  }, [applyStatus, served, variant]);

  const visible =
    placement !== null &&
    !loading &&
    !isExternalModelId(checkpoint) &&
    placementResident(loadedModels, checkpoint, variant) &&
    (gpu.available || appleSilicon);
  useEffect(() => {
    if (!visible) return;
    // A visible inventory already reads status every five seconds. Only fall
    // back to a targeted read after ten seconds without this slot's placement.
    lastRead.current = performance.now();
    let timer: number;
    const schedule = () => {
      window.clearTimeout(timer);
      timer = window.setTimeout(() => {
        if (!document.hidden && !pending.current) void refresh();
        schedule();
      }, 10_000);
    };
    schedule();
    const unsubscribe = subscribeInferenceStatus((status, started) => {
      if (document.hidden || pending.current || started <= lastRead.current)
        return;
      if (!applyStatus(status, true)) return;
      lastRead.current = started;
      schedule();
    });
    return () => {
      unsubscribe();
      window.clearTimeout(timer);
      pending.current?.abort();
    };
  }, [visible, refresh, applyStatus]);

  if (!visible) return null;
  // Ids mean nothing where GPUs cannot be pinned, so read those loads as unpinned.
  const indexKind = cachedPinnableGpuIndexKind(diffusion) ?? null;
  const poolOf = (p: LoadedPlacement) =>
    placementPool({
      appleSilicon,
      devices,
      loadedGpuIds: indexKind === null ? null : (p.gpuIds ?? null),
      loadedGpuIndexKind: indexKind,
    });
  const chip = placementChip(placement, t, poolOf(placement));
  if (chip === null) return null;
  const title = t("generationStats.placement.title");
  const copy = async () => {
    const copied = await copyToClipboardFrom(async () => {
      const latest = await refresh();
      return (latest && placementChip(latest, t, poolOf(latest))?.summary) ?? "";
    });
    if (copied) {
      toast.success(t("generationStats.placement.copied"));
    }
  };
  const details = (
    <>
      <span className="font-medium">{title}</span>
      {chip.layers !== null && <span>{chip.layers}</span>}
      {chip.memory !== null && (
        <span className="tabular-nums">{chip.memory}</span>
      )}
    </>
  );
  return (
    <Popover key={JSON.stringify([served, variant])}>
      <Tooltip>
        <TooltipTrigger asChild disableClickToggle>
          <PopoverTrigger asChild>
            <button
              type="button"
              data-slot="loaded-placement-chip"
              data-tone={chip.tone}
              aria-label={`${title}: ${chip.summary}`}
              // WebKit can synthesize a mouse click after a touch pointerdown.
              onPointerDown={(event) => {
                touchPress.current = event.pointerType === "touch";
              }}
              onClick={(event) => {
                const touch =
                  event.detail !== 0 &&
                  (touchPress.current || isTouchClick(event));
                touchPress.current = false;
                if (touch) return;
                event.preventDefault();
                void copy();
              }}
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
          </PopoverTrigger>
        </TooltipTrigger>
        <TooltipContent side="top" className="flex max-w-80 flex-col gap-0.5">
          {details}
          <span className="opacity-70">
            {t("generationStats.placement.clickToCopy")}
          </span>
        </TooltipContent>
      </Tooltip>
      <PopoverContent
        side="top"
        sideOffset={6}
        aria-label={title}
        className="gap-1"
      >
        {details}
        <button
          type="button"
          data-slot="placement-copy"
          className="mt-1 min-h-9 rounded-md bg-muted"
          onClick={() => void copy()}
        >
          {t("chatMenu.copy")}
        </button>
      </PopoverContent>
    </Popover>
  );
}
