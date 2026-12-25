// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { SegmentedTabsList } from "@/components/segmented-tabs";
import { Tabs } from "@/components/ui/tabs";
import { usePlatformStore } from "@/config/env";
import {
  effectiveTrainingObjective,
  methodSetsObjective,
  rlObjectiveSupported,
  useTrainingConfigStore,
} from "@/features/training";
import { type TranslationKey, useT } from "@/i18n";
import type { TrainingObjective } from "@/types/training";
import { type ReactElement, useEffect } from "react";

const HINT_KEYS: Record<TrainingObjective, TranslationKey> = {
  sft: "rl.objective.sftHint",
  dpo: "rl.objective.dpoHint",
  orpo: "rl.objective.orpoHint",
  grpo: "rl.objective.grpoHint",
};

export function ObjectiveSelect(): ReactElement {
  const t = useT();
  const selected = useTrainingConfigStore(effectiveTrainingObjective);
  const trainingMethod = useTrainingConfigStore((s) => s.trainingMethod);
  const setObjective = useTrainingConfigStore((s) => s.setTrainingObjective);
  const isMac = usePlatformStore((s) => s.deviceType) === "mac";
  const modelLocked = !useTrainingConfigStore(rlObjectiveSupported);
  const preferenceLocked = useTrainingConfigStore((s) => s.isVisionModel);
  // MLX has no RL trainer; CPT and the GRPO and preference methods are objectives of their own.
  const rlLocked = isMac || methodSetsObjective(trainingMethod) || modelLocked;
  const lockedReason = isMac
    ? t("rl.objective.macLocked")
    : modelLocked
      ? t("rl.objective.modelLocked")
      : trainingMethod === "cpt"
        ? t("rl.objective.cptLocked")
        : t("rl.objective.methodLocked");
  // A locked selector shows what the run will use, not a stored RL choice it ignores.
  const objective = rlLocked ? "sft" : selected;
  // A draft saved on another machine can carry an RL objective MLX can't train; make the run SFT too.
  const stored = useTrainingConfigStore((s) => s.trainingObjective);
  useEffect(() => {
    if (isMac && stored !== "sft") setObjective("sft");
  }, [isMac, stored, setObjective]);

  return (
    <div className="flex flex-col gap-1.5">
      <Tabs
        value={objective}
        onValueChange={(value) => setObjective(value as TrainingObjective)}
        className="contents"
      >
        <SegmentedTabsList
          value={objective}
          ariaLabel={t("rl.objective.ariaLabel")}
          size="compact"
          options={[
            { value: "sft", label: t("rl.objective.sft") },
            {
              value: "dpo",
              label: t("rl.objective.dpo"),
              disabled: rlLocked || preferenceLocked,
            },
            {
              value: "orpo",
              label: t("rl.objective.orpo"),
              disabled: rlLocked || preferenceLocked,
            },
            {
              value: "grpo",
              label: t("rl.objective.grpo"),
              disabled: rlLocked,
            },
          ]}
        />
      </Tabs>
      <p className="text-ui-11p5 leading-ui-15 text-muted-foreground/85">
        {rlLocked ? lockedReason : t(HINT_KEYS[objective])}
      </p>
    </div>
  );
}
