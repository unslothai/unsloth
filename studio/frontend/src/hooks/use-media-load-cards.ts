// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import {
  type MediaLoadCards,
  cardsDiffer,
  normalizeMediaLoadCards,
} from "@/lib/media-load-cards";
import { useCallback, useEffect, useMemo, useState } from "react";
import { useGpuInfo } from "./use-gpu-info";

export interface MediaListCards {
  /** Null: not known (one card, equal cards, an older backend), so the lists keep the first card. */
  answer: MediaLoadCards | null;
  /** Rows the page does not know itself: searched, community and downloaded models. */
  ask: (ids: readonly string[]) => void;
}

/** Which card a load of each row of the Images or Video list takes: the ticked one, else the backend's choice. */
export function useMediaLoadCards(
  kind: "image" | "video",
  {
    open,
    catalog,
    gpu = "auto",
    transformerQuant,
    textEncoderQuant,
    speedMode,
  }: {
    open: boolean;
    /** The page's own list; `ask` adds the rest. */
    catalog: readonly { artifacts: readonly { repoId: string }[] }[];
    gpu?: string;
    transformerQuant?: string;
    textEncoderQuant?: string;
    speedMode?: string;
  },
): MediaListCards {
  const { backend, mediaCards } = useGpuInfo();
  // A stored pick of a card that is gone loads on Automatic.
  const automatic = !mediaCards?.some((card) => String(card.index) === gpu);
  // An older backend answers 404, which leaves the lists as they were.
  const wanted = automatic && backend === "cuda" && cardsDiffer(mediaCards);
  const [asked, setAsked] = useState<readonly string[]>([]);
  const [answer, setAnswer] = useState<MediaLoadCards | null>(null);
  const ask = useCallback((ids: readonly string[]) => {
    setAsked((held) => {
      const known = new Set(held);
      const fresh = ids.filter((id) => !known.has(id));
      return fresh.length ? [...held, ...new Set(fresh)] : held;
    });
  }, []);
  // Different formats per card change the labels outside the list too, so that PC asks before it opens.
  const enabled = wanted && (open || mediaCards?.some((card) => card.runs) === true);
  useEffect(() => {
    if (!enabled) return;
    const abort = new AbortController();
    authFetch("/api/inference/media/load-cards", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        kind,
        models: [
          ...new Set([
            ...catalog.flatMap((group) => group.artifacts.map((artifact) => artifact.repoId)),
            ...asked,
          ]),
        ].slice(0, 1000),
        transformer_quant: transformerQuant,
        text_encoder_quant: textEncoderQuant,
        speed_mode: speedMode,
      }),
      signal: abort.signal,
    })
      .then((response) => (response.ok ? response.json() : null))
      .then((raw) => {
        if (!abort.signal.aborted) setAnswer(normalizeMediaLoadCards(raw));
      })
      .catch(() => {});
    return () => abort.abort();
  }, [enabled, open, kind, catalog, asked, transformerQuant, textEncoderQuant, speedMode]);
  return useMemo(
    () => ({
      answer: automatic ? (wanted ? answer : null) : { card: Number(gpu), cards: {} },
      ask,
    }),
    [automatic, wanted, answer, gpu, ask],
  );
}
