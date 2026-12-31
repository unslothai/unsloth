// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { usePlatformStore } from "@/config/env";
import {
  listCachedGguf,
  listCachedModels,
  listGgufVariants,
} from "@/features/hub/inventory/api";
import { getHfToken, hfApiToken } from "@/features/hub/stores/hf-token-store";
import type { HostClass } from "@/features/model-picker/components/model-selector/host-artifact-policy";
import {
  loadScopedGpu,
  withMediaLoadRam,
} from "@/features/model-picker/components/model-selector/recommended-fit";
import { useGpuInfo, useInferenceGpuInfo } from "@/hooks/use-gpu-info";
import { useEffect, useMemo, useState } from "react";
import type { MediaScope, StarterEntry, StarterVariant } from "./media-catalog";
import {
  NO_STARTER_DOWNLOADS,
  type StarterCard,
  type StarterDownloads,
  type StarterHost,
  starterCards,
} from "./starter-choice";
import { useMediaCatalog, useStarters } from "./use-media-catalog";
import { useVulkanMediaCardGb } from "./use-media-gguf-host";

const DOWNLOADS_WAIT_MS = 2000;
const RAM_DRIFT_GB = 2;

async function readDownloads(entries: readonly StarterEntry[]): Promise<StarterDownloads> {
  const token = hfApiToken(getHfToken());
  const listings = await Promise.allSettled([listCachedModels(token), listCachedGguf(token)]);
  const repos = new Set<string>();
  for (const listing of listings) {
    if (listing.status !== "fulfilled") continue;
    for (const repo of listing.value) if (!repo.partial) repos.add(repo.repo_id.toLowerCase());
  }
  const ggufs = entries
    .flatMap((entry) => entry.files)
    .filter((file) => file.variants && repos.has(file.repoId.toLowerCase()));
  const variants: Record<string, StarterVariant[]> = {};
  await Promise.allSettled(
    ggufs.map(async ({ repoId }) => {
      const listing = await listGgufVariants(repoId, token, { localOnly: true });
      variants[repoId.toLowerCase()] = listing.variants
        .filter((v) => v.downloaded && !v.partial)
        .map((v) => ({ quant: v.quant, filename: v.filename, sizeBytes: v.size_bytes }));
    }),
  );
  return { repos, variants };
}

function useStarterHost(hostClass: HostClass): StarterHost {
  const gpuInfo = useGpuInfo();
  const isMac = usePlatformStore((s) => s.fetched && s.deviceType === "mac");
  const vulkanCardGb = useVulkanMediaCardGb();
  const ownMemory = useInferenceGpuInfo().dedicatedMemoryTotalGb > 0;
  return useMemo(() => {
    const gpu = loadScopedGpu(withMediaLoadRam(gpuInfo), true);
    return {
      hostClass,
      isMac,
      mediaOffers: gpuInfo.mediaOffers,
      budgetKnown: gpu.budgetKnown,
      budget: {
        gpuGb: gpu.memoryTotalGb,
        systemRamGb: gpu.systemRamAvailableGb,
        hostPooledMemory: gpu.loadDeviceSharesHostMemory,
        vulkanCardGb,
        vulkanCardHasOwnMemory: vulkanCardGb !== undefined && ownMemory,
        mediaGgufMaxGb: gpu.loadDeviceSharesHostMemory ? gpu.mediaGgufMaxGb : undefined,
        denseQuantSchemes: gpu.denseQuantSchemes,
        quantisedStreaming: gpu.quantisedStreaming,
        extraOffloadFitTiers: gpu.extraOffloadFitTiers,
      },
    };
  }, [gpuInfo, hostClass, isMac, ownMemory, vulkanCardGb]);
}

function useSteadyStarterHost(hostClass: HostClass): StarterHost {
  const live = useStarterHost(hostClass);
  const [host, setHost] = useState(live);
  const { systemRamGb: before, ...steady } = host.budget;
  const { systemRamGb: now, ...reported } = live.budget;
  const moved =
    host.hostClass !== live.hostClass ||
    host.isMac !== live.isMac ||
    host.mediaOffers !== live.mediaOffers ||
    host.budgetKnown !== live.budgetKnown ||
    Math.abs(now - before) >= RAM_DRIFT_GB ||
    JSON.stringify(steady) !== JSON.stringify(reported);
  if (moved) setHost(live);
  return moved ? live : host;
}

export function useStarterCards(scope: MediaScope, hostClass: HostClass): StarterCard[] {
  const catalog = useMediaCatalog();
  const entries = useStarters(scope);
  const host = useSteadyStarterHost(hostClass);
  const [downloads, setDownloads] = useState<StarterDownloads | null>(null);
  useEffect(() => {
    if (!entries.length) return;
    let live = true;
    const giveUp = setTimeout(
      () => live && setDownloads((known) => known ?? NO_STARTER_DOWNLOADS),
      DOWNLOADS_WAIT_MS,
    );
    void readDownloads(entries).then((found) => {
      clearTimeout(giveUp);
      if (live) setDownloads(found);
    });
    return () => {
      live = false;
      clearTimeout(giveUp);
    };
  }, [entries]);
  return useMemo(
    () => (downloads ? starterCards(entries, catalog, host, downloads) : []),
    [catalog, downloads, entries, host],
  );
}
