// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { listGgufVariants } from "../hub/inventory/api";
import { getHfToken, hfApiToken } from "../hub/stores/hf-token-store";
import { ggufQuantLabel } from "@/features/model-picker";
import { leadingMediaGguf } from "../model-picker/components/model-selector/leading-gguf";
import { type H3Task, h3TaskOfFile } from "../model-picker/components/model-selector/variant-presentation";
import { useMediaHost } from "@/hooks/use-host-class";
import { measuredSystemInfo } from "@/hooks/use-system";
import { useCallback, useEffect, useRef } from "react";
import { currentMediaCatalog } from "./catalog-store";
import { type DownloadOffer, type OfferPick, offersOfPick } from "./download-offers";
import type { MediaScope } from "./media-catalog";
import { leadingEnginePlan, pickedEngine } from "../images/lib/engine-choice";
import type { DownloadOffersRequest, OfferPlan, PickedEngine } from "./offer-plans";
import { useMediaGgufHost } from "./use-media-gguf-host";

type PlanOffer = (offer: DownloadOffer, engine?: PickedEngine) => Promise<Omit<OfferPlan, "offer">>;

/** The builds of a picked model for this PC, ready for the download window; null when there is nothing to choose. */
export function useDownloadOffers(scope: MediaScope, card?: number | null) {
  const host = useMediaHost(card);
  const ggufHost = useMediaGgufHost(card);
  const now = useRef({ host, ggufHost });
  useEffect(() => {
    now.current = { host, ggufHost };
  });
  const withFile = useCallback(
    async (offer: DownloadOffer, h3Task?: H3Task): Promise<DownloadOffer> => {
      if (offer.kind !== "gguf" || offer.filename) return offer;
      const listing = await listGgufVariants(offer.repoId, hfApiToken(getHfToken()));
      // A MiniMax-H3 file does one task, and refuses the other once it is loaded.
      const variants = h3Task ? listing.variants.filter((v) => h3TaskOfFile(v.filename) === h3Task) : listing.variants;
      const file = leadingMediaGguf(
        offer.repoId,
        variants,
        listing.default_variant ?? null,
        scope === "image",
        now.current.ggufHost(offer.repoId),
      );
      if (!file) throw new Error("This repository lists no GGUF file.");
      return { ...offer, filename: file.filename, quant: ggufQuantLabel(file.filename), variant: file.quant };
    },
    [scope],
  );
  return useCallback(
    async (pick: OfferPick, plan: PlanOffer, h3Task?: H3Task): Promise<DownloadOffersRequest | null> => {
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
          const ready = await withFile(offer, h3Task);
          const ask = async (on?: PickedEngine) => ({ ...(await plan(ready, on)), offer: ready });
          const auto = await ask(engine);
          const weigh = !engine && offer.weighEngines && !pickedEngine(ready.repoId, ready.filename);
          return weigh ? leadingEnginePlan(auto, ask) : auto;
        },
      };
    },
    [scope, withFile],
  );
}
