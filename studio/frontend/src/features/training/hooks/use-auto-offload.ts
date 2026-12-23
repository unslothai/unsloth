// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useSystemInfo } from "@/hooks/use-system";
import { offloadPayload } from "../api/mappers";
import {
  layoutAllowsOffload,
  parallelRequestFields,
} from "../lib/parallel-plan";
import { useTrainingConfigStore } from "../stores/training-config-store";
import { useTrainingParallelStore } from "../stores/training-parallel-store";

/** True when the run would keep the layers the GPU has no room for in system RAM (Offload layers: Auto). */
export function useAutoOffload(): boolean {
  const system = useSystemInfo();
  const auto = useTrainingConfigStore(
    (s) => offloadPayload(s, [], system).offload_layers === "auto",
  );
  const layoutAllows = useTrainingParallelStore((s) =>
    layoutAllowsOffload(parallelRequestFields(s.override, s.capabilities)),
  );
  return auto && layoutAllows;
}
