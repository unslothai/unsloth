// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { useState } from "react";
import { toast } from "sonner";
import { useT } from "@/i18n";
import { startClaw, stopClaw } from "../api";
import { refreshClawStatus, useClawStore } from "../store";

/** Start and Stop, shared by the header, the setup card and the stopped composer. */
export function useClawLifecycle(): {
  busy: "start" | "stop" | null;
  start: () => Promise<void>;
  stop: () => Promise<void>;
} {
  const t = useT();
  const [busy, setBusy] = useState<"start" | "stop" | null>(null);
  const start = async () => {
    setBusy("start");
    try {
      useClawStore.getState().setStatus(await startClaw());
    } catch (error) {
      toast.error(t("claw.actions.startFailed"), {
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
      toast.error(t("claw.actions.stopFailed"), {
        description: error instanceof Error ? error.message : undefined,
      });
    } finally {
      setBusy(null);
      void refreshClawStatus();
    }
  };
  return { busy, start, stop };
}
