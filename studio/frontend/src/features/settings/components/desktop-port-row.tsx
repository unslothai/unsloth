// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useT } from "@/i18n";
import { useEffect, useState } from "react";
import {
  DEFAULT_DESKTOP_PORT,
  type DesktopPortStatus,
  loadDesktopPort,
  parseDesktopPort,
  updateDesktopPort,
} from "../api/desktop-port";
import { relaunchToApplyGpuRendering } from "../api/gpu-rendering";
import { SettingsRow } from "./settings-row";

/** Desktop only; hidden with an older shell that has no port command. */
export function DesktopPortRow() {
  const t = useT();
  const [status, setStatus] = useState<DesktopPortStatus | null>(null);
  const [draft, setDraft] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    let cancelled = false;
    void loadDesktopPort()
      .then((loaded) => {
        if (cancelled) return;
        setStatus(loaded);
        setDraft(loaded.port === null ? "" : String(loaded.port));
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  if (!status) return null;

  const parsed = parseDesktopPort(draft);
  const locked = status.envOverride !== null;
  const run = async (action: () => Promise<unknown>) => {
    setBusy(true);
    setError(null);
    try {
      await action();
    } catch (cause) {
      const message = cause instanceof Error ? cause.message : String(cause);
      setError(
        message === "invalid_port"
          ? t("settings.general.desktopApp.serverPortInvalid")
          : message,
      );
    } finally {
      setBusy(false);
    }
  };
  const save = () => {
    if (parsed === undefined) {
      setError(t("settings.general.desktopApp.serverPortInvalid"));
      return;
    }
    void run(async () => setStatus(await updateDesktopPort(parsed)));
  };

  return (
    <SettingsRow
      label={t("settings.general.desktopApp.serverPort")}
      description={
        locked
          ? t("settings.general.desktopApp.serverPortEnvOverride", {
              name: "UNSLOTH_DESKTOP_PORT",
              port: status.envOverride ?? "",
            })
          : t("settings.general.desktopApp.serverPortDescription", {
              port: String(DEFAULT_DESKTOP_PORT),
            })
      }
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
      <div className="flex items-center justify-end gap-2">
        <Input
          inputMode="numeric"
          value={locked ? (status.envOverride ?? "") : draft}
          placeholder={String(DEFAULT_DESKTOP_PORT)}
          onChange={(event) => {
            setDraft(event.target.value);
            setError(null);
          }}
          onKeyDown={(event) => {
            if (event.key === "Enter") {
              save();
            }
          }}
          aria-label={t("settings.general.desktopApp.serverPort")}
          aria-invalid={parsed === undefined}
          disabled={locked || busy}
          className="w-24"
        />
        <Button
          type="button"
          variant="outline"
          size="sm"
          onClick={save}
          disabled={locked || busy || parsed === status.port}
        >
          {busy ? t("common.saving") : t("common.save")}
        </Button>
      </div>
    </SettingsRow>
  );
}
