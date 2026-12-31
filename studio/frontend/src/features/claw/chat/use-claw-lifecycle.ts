// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/agent";
import { useState } from "react";
import { toast } from "sonner";
import { useT } from "@/i18n";
import { browserTimeZone } from "@/lib/time-format";
import { eraseClaw, patchClawSettings, rebootClaw, startClaw, stopClaw } from "../api";
import { dispatch, forgetClaw, refreshClawStatus, useClawStore } from "../store";
import { firstStartZone } from "../time-zone";

export function useClawLifecycle(): {
  busy: "start" | "stop" | "reboot" | "delete" | null;
  start: (options?: { zoneChosen?: boolean }) => Promise<void>;
  stop: () => Promise<void>;
  reboot: () => Promise<void>;
  erase: () => Promise<boolean>;
} {
  const t = useT();
  const [busy, setBusy] = useState<"start" | "stop" | "reboot" | "delete" | null>(null);
  const name = useClawStore((state) => state.status?.name) || t("claw.defaultName");
  const start = async ({ zoneChosen = false }: { zoneChosen?: boolean } = {}) => {
    setBusy("start");
    try {
      const zone = zoneChosen ? null : firstStartZone(useClawStore.getState().status, browserTimeZone());
      if (zone) await patchClawSettings({ timezone: zone }).catch(() => undefined);
      useClawStore.getState().setStatus(await startClaw());
      // Before the first start no events are followed, so open settings would keep what they read then.
      dispatch([{ kind: "settingsChanged" }]);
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
  const reboot = async () => {
    setBusy("reboot");
    const note = toast.loading(t("claw.actions.rebooting", { name }));
    try {
      useClawStore.getState().setStatus(await rebootClaw());
      toast.success(t("claw.actions.rebooted", { name }), { id: note });
    } catch (error) {
      toast.error(t("claw.actions.rebootFailed", { name }), {
        id: note,
        description: error instanceof Error ? error.message : undefined,
      });
    } finally {
      setBusy(null);
      void refreshClawStatus();
    }
  };
  const erase = async () => {
    setBusy("delete");
    try {
      const status = await eraseClaw();
      forgetClaw();
      useClawStore.getState().setStatus(status);
      toast.success(t("claw.actions.deleted", { name }));
      return true;
    } catch (error) {
      toast.error(t("claw.actions.deleteFailed", { name }), {
        description: error instanceof Error ? error.message : undefined,
      });
      return false;
    } finally {
      setBusy(null);
      void refreshClawStatus();
    }
  };
  return { busy, start, stop, reboot, erase };
}
