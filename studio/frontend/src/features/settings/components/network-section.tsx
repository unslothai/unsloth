// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { type ReactElement, useEffect, useState } from "react";
import { settingsRequest } from "../api/request";
import { SavedTextField } from "./saved-text-field";
import { SettingsRow } from "./settings-row";
import { SettingsSection } from "./settings-section";

const PATH = "/api/settings/network";
type ProxyMode = "system" | "custom" | "none";

type NetworkSettings = {
  proxy_mode: ProxyMode;
  proxy_url: string;
  proxy_bypass: string[];
  inherited_proxy: boolean;
  restart_required: boolean;
};

export function NetworkSection(): ReactElement | null {
  const t = useT();
  const [settings, setSettings] = useState<NetworkSettings | null>(null);
  const [pickedCustom, setPickedCustom] = useState(false);
  const [address, setAddress] = useState<string | null>(null);
  const [bypass, setBypass] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [testing, setTesting] = useState(false);

  useEffect(() => {
    let cancelled = false;
    settingsRequest<NetworkSettings>(PATH, "").then(
      (loaded) => !cancelled && setSettings(loaded),
      () => undefined,
    );
    return () => {
      cancelled = true;
    };
  }, []);

  if (!settings) return null;

  const save = async (body: Record<string, unknown>): Promise<boolean> => {
    setBusy(true);
    try {
      setSettings(
        await settingsRequest<NetworkSettings>(
          PATH,
          t("settings.general.network.saveError"),
          { method: "PUT", body },
        ),
      );
      if ("proxy_mode" in body) {
        setPickedCustom(false);
        if (body.proxy_mode !== "custom") {
          setAddress(null);
          setBypass(null);
        }
      }
      return true;
    } catch (error) {
      toast.error(t("settings.general.network.saveError"), {
        description: error instanceof Error ? error.message : undefined,
      });
      return false;
    } finally {
      setBusy(false);
    }
  };

  const test = async () => {
    setTesting(true);
    try {
      const result = await settingsRequest<{
        ok: boolean;
        via: "proxy" | "direct";
        milliseconds: number | null;
        error: string | null;
      }>(`${PATH}/test`, t("common.error"), { method: "POST" });
      if (result.ok) {
        toast.success(
          t(
            result.via === "proxy"
              ? "settings.general.network.okProxy"
              : "settings.general.network.okDirect",
            { ms: result.milliseconds ?? 0 },
          ),
        );
      } else toast.error(result.error ?? t("common.error"));
    } catch (error) {
      toast.error(error instanceof Error ? error.message : t("common.error"));
    } finally {
      setTesting(false);
    }
  };

  const mode: ProxyMode = pickedCustom ? "custom" : settings.proxy_mode;
  const savedBypass = settings.proxy_bypass.join(", ");
  const dirty =
    (address !== null && address.trim() !== settings.proxy_url) ||
    (bypass !== null && bypass.trim() !== savedBypass);
  const disabled = busy || testing;
  const pick = (next: ProxyMode) => {
    if (next === "custom" && !settings.proxy_url) setPickedCustom(true);
    else void save({ proxy_mode: next });
  };

  return (
    <SettingsSection title={t("settings.general.network.sectionTitle")}>
      <SettingsRow
        label={t("settings.general.network.proxy")}
        description={t("settings.general.network.proxyDescription")}
        below={
          settings.restart_required ? (
            <span className="text-right text-xs text-muted-foreground">
              {t("settings.general.network.restart")}
            </span>
          ) : settings.inherited_proxy && settings.proxy_mode !== "system" ? (
            <span className="text-right text-xs text-muted-foreground">
              {t("settings.general.network.overridesInherited")}
            </span>
          ) : null
        }
      >
        <div className="flex max-w-full items-center gap-2">
          <Button
            variant="outline"
            size="sm"
            disabled={disabled || pickedCustom || dirty}
            onClick={() => void test()}
          >
            {testing
              ? t("settings.general.network.testing")
              : t("settings.general.network.test")}
          </Button>
          <Select value={mode} disabled={disabled} onValueChange={(next) => pick(next as ProxyMode)}>
            <SelectTrigger
              size="sm"
              className="w-32"
              aria-label={t("settings.general.network.proxy")}
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent align="end">
              <SelectItem value="system">{t("settings.general.network.system")}</SelectItem>
              <SelectItem value="custom">{t("settings.general.network.custom")}</SelectItem>
              <SelectItem value="none">{t("settings.general.network.none")}</SelectItem>
            </SelectContent>
          </Select>
        </div>
      </SettingsRow>
      {mode === "custom" ? (
        <>
          <SettingsRow label={t("settings.general.network.address")}>
            <SavedTextField
              label={t("settings.general.network.address")}
              value={settings.proxy_url}
              draft={address}
              setDraft={setAddress}
              placeholder="http://proxy.example.com:8080"
              disabled={disabled}
              onSave={(url) => save({ proxy_mode: url ? "custom" : "system", proxy_url: url })}
            />
          </SettingsRow>
          <SettingsRow
            label={t("settings.general.network.bypass")}
            description={t("settings.general.network.bypassDescription")}
          >
            <SavedTextField
              label={t("settings.general.network.bypass")}
              value={savedBypass}
              draft={bypass}
              setDraft={setBypass}
              placeholder="intranet.example.com"
              disabled={disabled}
              onSave={(sites) =>
                save({ proxy_bypass: sites.split(/[\s,]+/).filter(Boolean) })
              }
            />
          </SettingsRow>
        </>
      ) : null}
    </SettingsSection>
  );
}
