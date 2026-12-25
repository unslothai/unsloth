// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback } from "react";
import { useShallow } from "zustand/react/shallow";
import { useSystemInfo } from "@/hooks/use-system";
import { autoOffloads } from "../api/mappers";
import type { ModelTypeCapabilityFlags } from "../lib/model-type-capabilities";
import {
  layoutAllowsOffload,
  parallelRequestFields,
} from "../lib/parallel-plan";
import { useTrainingConfigStore } from "../stores/training-config-store";
import { useTrainingParallelStore } from "../stores/training-parallel-store";

/** Whether picking a model of this type would train it with Offload layers: Auto. */
export function useAutoOffload(): (model: ModelTypeCapabilityFlags) => boolean {
  const system = useSystemInfo();
  const config = useTrainingConfigStore(
    useShallow((s) => ({
      trainingMethod: s.trainingMethod,
      gradientCheckpointing: s.gradientCheckpointing,
      offloadLayers: s.offloadLayers,
    })),
  );
  const layoutAllows = useTrainingParallelStore((s) =>
    layoutAllowsOffload(
      parallelRequestFields(s.override, s.capabilities),
      s.capabilities,
    ),
  );
  return useCallback(
    (model) => layoutAllows && autoOffloads(config, model, system),
    [config, layoutAllows, system],
  );
}
