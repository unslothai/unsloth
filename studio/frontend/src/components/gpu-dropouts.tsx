// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useMonitorOverlayStore } from "@/features/settings/stores/monitor-overlay-store";
import type { GpuDropout, SystemInfoResponse } from "@/hooks/use-system";
import { useLocale, useT } from "@/i18n";
import { useTimeFormat } from "@/lib/time-format";
import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { dropoutKey, dropoutTime, shownDropouts } from "./gpu-dropout-times";

export function useGpuDropouts(system: Pick<SystemInfoResponse, "gpu"> | null): GpuDropout[] {
  const dismissed = useMonitorOverlayStore((state) => state.dismissedDropouts);
  return shownDropouts(system?.gpu?.dropouts, dismissed);
}

export function GpuDropoutNote({ drop }: { drop: GpuDropout }) {
  const t = useT();
  const locale = useLocale();
  useTimeFormat();
  const lost = dropoutTime(drop.lost_at, locale);
  return (
    <span role="status" className="block whitespace-normal text-amber-600 dark:text-amber-400">
      {drop.returned_at === null
        ? t("settings.resources.liveMonitor.gpuMissingDetail", { lost })
        : t("settings.resources.liveMonitor.gpuReturnedDetail", {
            lost,
            back: dropoutTime(drop.returned_at, locale),
          })}
    </span>
  );
}

export function DismissDropout({ drop }: { drop: GpuDropout }) {
  const t = useT();
  const dismiss = useMonitorOverlayStore((state) => state.dismissDropout);
  const label = t("settings.resources.gpu.dismissNotice");
  return (
    <button
      type="button"
      onClick={() => dismiss(dropoutKey(drop))}
      aria-label={label}
      title={label}
      className="-mt-1 -mb-1.5 -me-1.5 flex size-6 items-center justify-center rounded-full text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring"
    >
      <HugeiconsIcon icon={Cancel01Icon} strokeWidth={1.75} className="size-3.5" />
    </button>
  );
}
