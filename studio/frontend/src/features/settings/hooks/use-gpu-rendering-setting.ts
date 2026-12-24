// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useState } from "react";
import {
  type GpuRenderingSetting,
  loadGpuRendering,
  relaunchToApplyGpuRendering,
  updateGpuRendering,
} from "../api/gpu-rendering";
import { useServerSetting } from "./use-server-setting";

interface GpuRenderingSettingOptions {
  enabled: boolean;
  loadError: string;
  saveError: string;
  restartError: string;
}

export function useGpuRenderingSetting({
  enabled,
  loadError,
  saveError,
  restartError,
}: GpuRenderingSettingOptions) {
  const setting = useServerSetting({
    enabled,
    load: loadGpuRendering,
    loadError,
    saveError,
  });
  const { settings: status, error, setError, saving } = setting;
  const [restarting, setRestarting] = useState(false);

  // Re-selecting the current value is how "Try GPU again" clears the fallback.
  const update = (next: GpuRenderingSetting) =>
    setting.save(() => updateGpuRendering(next));

  const relaunch = useCallback(async () => {
    setRestarting(true);
    setError(null);
    try {
      // False means a quit is already pending and its dialog is showing.
      await relaunchToApplyGpuRendering();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : restartError);
    } finally {
      setRestarting(false);
    }
  }, [restartError, setError]);

  return { status, error, saving, restarting, update, relaunch };
}
