// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useRef, useState } from "react";

import {
  type PrecisionChoice,
  type RestoredPrecision,
  precisionBeforeRestore,
  precisionForLoad,
  recipeModelToReload,
  reseedRestored,
  restorePrecision,
  withChosen,
} from "@/lib/recipe-precision";

type Recipe = Parameters<typeof recipeModelToReload>[0];
type Status = Parameters<typeof recipeModelToReload>[1];

/** The precision selects show a restored recipe's choice, but only loads of its own model use it. */
export function useRestoredPrecision<T, E>(
  now: PrecisionChoice<T, E>,
  show: (choice: PrecisionChoice<T, E>) => void,
  status: Status,
  variantOf: (filename: string) => string,
) {
  const [stored, setRestored] = useState<RestoredPrecision<T, E> | null>(null);
  const restored = stored && withChosen(now, stored);
  if (restored !== stored) setRestored(restored);
  const latest = useRef({ now, show, restored });
  useEffect(() => {
    latest.current = { now, show, restored };
  });
  const runsOther = (of: RestoredPrecision<T, E>) => recipeModelToReload(of.recipe, status, variantOf) !== null;
  const showPrecisionOf = useCallback((recipe: Recipe, made: PrecisionChoice<T | null, E | null>) => {
    const next = restorePrecision(recipe, made, latest.current.now, latest.current.restored);
    latest.current = { ...latest.current, now: next.set, restored: next };
    setRestored(next);
    latest.current.show(next.set);
  }, []);
  const precisionFor = useCallback(
    (id: string, filename?: string | null, loadId?: string | null, h3Task?: string | null) =>
      precisionForLoad(latest.current.now, latest.current.restored, id, filename, loadId, h3Task),
    [],
  );
  // Revert only once another model is resident: a load can still be cancelled.
  const resident = status?.loaded ? JSON.stringify([status.repo_id, status.gguf_filename, status.model_kind, status.h3_task]) : "";
  useEffect(() => {
    const { now, show, restored } = latest.current;
    if (!resident || !restored || !runsOther(restored)) return;
    const own = precisionBeforeRestore(now, restored);
    latest.current = { now: own, show, restored: null };
    setRestored(null);
    show(own);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- resident stands for the status
  }, [resident]);
  const reseedPrecision = (record: PrecisionChoice<T | null, E | null>, afterFailedLoad: boolean) => {
    const { now, show, restored } = latest.current;
    if (afterFailedLoad && restored && runsOther(restored)) {
      const next = reseedRestored(record, now, restored);
      latest.current = { show, ...next };
      setRestored(next.restored);
      show(next.now);
      return;
    }
    show({
      transformerQuant: record.transformerQuant ?? now.transformerQuant,
      textEncoderQuant: record.textEncoderQuant ?? now.textEncoderQuant,
    });
  };
  const waiting = restored && runsOther(restored) ? restored : null;
  const residentPrecision = waiting ? precisionBeforeRestore(now, waiting) : now;
  const restoredModel = waiting?.recipe.model?.trim() || null;
  return { showPrecisionOf, precisionFor, residentPrecision, reseedPrecision, restoredModel };
}
