// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { usePlatformStore } from "@/config/env";
import { listGgufVariants } from "../hub/inventory/api";
import { getHfToken, hfApiToken } from "../hub/stores/hf-token-store";
import { ggufQuantLabel } from "@/features/model-picker";
import { leadingMediaGguf } from "../model-picker/components/model-selector/leading-gguf";
import {
  loadScopedGpu,
  withMediaLoadRam,
} from "../model-picker/components/model-selector/recommended-fit";
import { useGpuInfo } from "@/hooks/use-gpu-info";
import { useMediaHost } from "@/hooks/use-host-class";
import { measuredSystemInfo } from "@/hooks/use-system";
import { gpuOnCard } from "@/lib/media-load-cards";
import { useCallback, useEffect, useRef } from "react";
import { currentMediaCatalog } from "./catalog-store";
import { type DownloadOffer, type OfferPick, offersOfPick } from "./download-offers";
import type { MediaScope } from "./media-catalog";
import type { DownloadOffersRequest, OfferPlan, PickedEngine } from "./offer-plans";

type PlanOffer = (offer: DownloadOffer, engine?: PickedEngine) => Promise<Omit<OfferPlan, "offer">>;

/** The builds of a picked model for this PC, ready for the download window; null when there is nothing to choose. */
export function useDownloadOffers(scope: MediaScope, card?: number | null) {
  const gpu = useGpuInfo();
  const host = useMediaHost(card);
  const isMac = usePlatformStore((s) => s.fetched && s.deviceType === "mac");
  const now = useRef({ gpu, host, card, isMac });
  useEffect(() => {
    now.current = { gpu, host, card, isMac };
  });
  const withFile = useCallback(
    async (offer: DownloadOffer): Promise<DownloadOffer> => {
      if (offer.kind !== "gguf" || offer.filename) return offer;
      const { gpu, card, isMac } = now.current;
      const listing = await listGgufVariants(offer.repoId, hfApiToken(getHfToken()));
      const on = loadScopedGpu(withMediaLoadRam(gpuOnCard(gpu, card)), true);
      const pooled = on.loadDeviceSharesHostMemory;
      const file = leadingMediaGguf(
        offer.repoId,
        listing.variants,
        listing.default_variant ?? null,
        scope === "image",
        {
          gpuGb: on.available ? on.memoryTotalGb : 0,
          systemRamGb: on.systemRamAvailableGb,
          hostPooledMemory: pooled,
          budgetKnown: on.budgetKnown,
          largestMediaGb: pooled ? on.mediaGgufMaxGb?.[offer.repoId.toLowerCase()] : undefined,
          isMac,
        },
      );
      if (!file) throw new Error("This repository lists no GGUF file.");
      return { ...offer, filename: file.filename, quant: ggufQuantLabel(file.filename), variant: file.quant };
    },
    [scope],
  );
  return useCallback(
    async (pick: OfferPick, plan: PlanOffer): Promise<DownloadOffersRequest | null> => {
      if (!now.current.host.mediaOffers && (await measuredSystemInfo())?.media_offers) {
        for (let i = 0; i < 100 && !now.current.host.mediaOffers; i++)
          await new Promise((drawn) => setTimeout(drawn, 50));
      }
      const found = offersOfPick(
        { ...pick, quant: pick.filename && pick.kind === "gguf" ? ggufQuantLabel(pick.filename) : null },
        currentMediaCatalog()[scope],
        now.current.host,
      );
      if (!found) return null;
      return {
        ...found,
        planOf: async (offer, engine) => {
          const ready = await withFile(offer);
          return { ...(await plan(ready, engine)), offer: ready };
        },
      };
    },
    [scope, withFile],
  );
}
