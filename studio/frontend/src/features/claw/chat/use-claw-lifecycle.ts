// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { useState } from "react";
import { toast } from "sonner";
import { useT } from "@/i18n";
import { browserTimeZone } from "@/lib/time-format";
import { patchClawSettings, startClaw, stopClaw } from "../api";
import { refreshClawStatus, useClawStore } from "../store";
import { firstStartZone } from "../time-zone";

/** Start and Stop, shared by the header, the setup card and the stopped composer. */
export function useClawLifecycle(): {
  busy: "start" | "stop" | null;
  start: (options?: { zoneChosen?: boolean }) => Promise<void>;
  stop: () => Promise<void>;
} {
  const t = useT();
  const [busy, setBusy] = useState<"start" | "stop" | null>(null);
  const name = useClawStore((state) => state.status?.name) || t("claw.defaultName");
  const start = async ({ zoneChosen = false }: { zoneChosen?: boolean } = {}) => {
    setBusy("start");
    try {
      // A first start from the header skips the setup card: schedules still get this computer's
      // zone, not UTC.
      const zone = zoneChosen ? null : firstStartZone(useClawStore.getState().status, browserTimeZone());
      if (zone) await patchClawSettings({ timezone: zone }).catch(() => undefined);
      useClawStore.getState().setStatus(await startClaw());
    } catch (error) {
      toast.error(t("claw.actions.startFailed", { name }), {
        description: error instanceof Error ? error.message : undefined,
      });
    } finally {
      setBusy(null);
      void refreshClawStatus();
    }
  };
  const stop = async () => {
    setBusy("stop");
    try {
      useClawStore.getState().setStatus(await stopClaw());
    } catch (error) {
      toast.error(t("claw.actions.stopFailed", { name }), {
        description: error instanceof Error ? error.message : undefined,
      });
    } finally {
      setBusy(null);
      void refreshClawStatus();
    }
  };
  return { busy, start, stop };
}
