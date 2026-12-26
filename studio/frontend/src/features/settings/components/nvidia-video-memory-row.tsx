// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import { useT } from "@/i18n";
import { useEffect, useState } from "react";
import { relaunchToApplyGpuRendering } from "../api/gpu-rendering";
import {
  type NvidiaVideoMemoryStatus,
  loadNvidiaVideoMemory,
  updateNvidiaVideoMemory,
} from "../api/nvidia-video-memory";
import { SettingsRow } from "./settings-row";

/** Linux with an NVIDIA driver only; hidden elsewhere and with an older shell. */
export function NvidiaVideoMemoryRow() {
  const t = useT();
  const [status, setStatus] = useState<NvidiaVideoMemoryStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    let cancelled = false;
    void loadNvidiaVideoMemory()
      .then((loaded) => !cancelled && setStatus(loaded))
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  if (!status?.available) return null;

  const run = async (action: () => Promise<unknown>) => {
    setBusy(true);
    setError(null);
    try {
      await action();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setBusy(false);
    }
  };

  return (
    <SettingsRow
      label={t("settings.appearance.gpuRendering.releaseMemory")}
      description={t("settings.appearance.gpuRendering.releaseMemoryDescription")}
      below={
        status.restartRequired || error ? (
          <div className="flex items-center justify-end gap-2 text-xs">
            {error ? (
              <span role="alert" className="text-destructive">
                {error}
              </span>
            ) : (
              <span className="text-muted-foreground">
                {t("settings.appearance.gpuRendering.restartPending")}
              </span>
            )}
            {status.restartRequired ? (
              <Button
                type="button"
                variant="outline"
                size="sm"
                disabled={busy}
                onClick={() => void run(relaunchToApplyGpuRendering)}
              >
                {t("settings.appearance.gpuRendering.restartNow")}
              </Button>
            ) : null}
          </div>
        ) : null
      }
    >
      <Switch
        checked={status.release}
        onCheckedChange={(release) =>
          void run(async () => setStatus(await updateNvidiaVideoMemory(release)))
        }
        disabled={busy}
      />
    </SettingsRow>
  );
}
