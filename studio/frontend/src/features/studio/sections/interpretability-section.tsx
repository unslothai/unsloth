// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useActivationData } from "@/features/training";
import { useT } from "@/i18n";
import type { ReactElement } from "react";
import { NeuronHeatmapSection } from "./neuron-heatmap-section";

/** The Interpretability tab of a run, live or finished. `enabled` is the run's own capture setting. */
export function InterpretabilitySection({
  runId,
  isTraining,
  enabled,
}: {
  runId: string | null;
  isTraining: boolean;
  enabled: boolean;
}): ReactElement {
  const t = useT();
  const { records, loading } = useActivationData(enabled ? runId : null, isTraining);
  if (records.length > 0) return <NeuronHeatmapSection isTraining={isTraining} records={records} />;

  const [hintBefore, hintAfter] = t("studio.interpretability.captureDisabledHint").split("{setting}");
  return (
    <div className="flex flex-col items-center justify-center min-h-[calc(300px*var(--ui-space-scale,1))] gap-3 text-center text-muted-foreground">
      {enabled ? (
        <p className="text-sm">
          {isTraining
            ? t("studio.interpretability.heatmap.emptyHint")
            : !loading && t("studio.interpretability.noRunData")}
        </p>
      ) : (
        <>
          <p className="text-sm">{t("studio.interpretability.captureDisabled")}</p>
          <p className="text-xs max-w-sm">
            {hintBefore}
            <span className="font-medium text-foreground">{t("studio.params.activationCapture")}</span>
            {hintAfter}
          </p>
        </>
      )}
    </div>
  );
}
