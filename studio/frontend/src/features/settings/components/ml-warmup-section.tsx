// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Switch } from "@/components/ui/switch";
import { useT } from "@/i18n";
import type { ReactNode } from "react";
import {
  type MlWarmupFeature,
  hardwareWarmupRequired,
  keepsMediaAutomatic,
  loadMlWarmupSettings,
  updateMlWarmupSettings,
  updateWarmupSelection,
} from "../api/ml-warmup";
import { useServerSetting } from "../hooks/use-server-setting";
import { SettingsRow } from "./settings-row";
import { SettingsSection } from "./settings-section";

const FEATURE_ROWS = [
  ["hardware", "hardwareLabel", "hardwareDescription"],
  ["text", "textLabel", "textDescription"],
  ["datasets", "datasetsLabel", "datasetsDescription"],
  ["media", "mediaLabel", "mediaDescription"],
  ["quantization", "quantizationLabel", "quantizationDescription"],
] as const;

/** Installation-wide choices; mounted only for the owner and applied on restart. */
export function MlWarmupSection({ children }: { children?: ReactNode } = {}) {
  const t = useT();
  const { settings, error, saving, save } = useServerSetting({
    load: loadMlWarmupSettings,
    loadError: t("settings.general.mlWarmup.loadError"),
    saveError: t("settings.general.mlWarmup.saveError"),
  });

  const toggle = (feature: MlWarmupFeature, enabled: boolean) => {
    if (!settings || saving) return;
    const selected = updateWarmupSelection(settings.features, feature, enabled);
    const keep = keepsMediaAutomatic(settings, feature);
    void save(() => updateMlWarmupSettings(selected, keep));
  };

  const hardwareRequired = hardwareWarmupRequired(settings?.features ?? []);
  const note =
    error ??
    (settings?.disabledByEnv
      ? t("settings.general.mlWarmup.disabledByEnv")
      : null);

  return (
    <SettingsSection
      title={t("settings.general.mlWarmup.sectionTitle")}
      description={
        t("settings.general.mlWarmup.description") +
        " " +
        t("settings.general.mlWarmup.restartRequired")
      }
    >
      {FEATURE_ROWS.map(([feature, label, description]) => {
        const required = feature === "hardware" && hardwareRequired;
        const row = (
          <SettingsRow
            label={t(`settings.general.mlWarmup.${label}`)}
            description={
              <>
                {t(`settings.general.mlWarmup.${description}`)}
                {required
                  ? " " + t("settings.general.mlWarmup.requiredBySelections")
                  : null}
                {settings?.automaticFeatures.includes(feature) ? (
                  <span className="block">
                    {t("settings.general.mlWarmup.mediaAutomatic")}
                  </span>
                ) : null}
              </>
            }
          >
            <Switch
              aria-label={t(`settings.general.mlWarmup.${label}`)}
              checked={settings?.effectiveFeatures.includes(feature) ?? false}
              disabled={!settings || saving || settings.disabledByEnv || required}
              onCheckedChange={(enabled) => toggle(feature, enabled)}
            />
          </SettingsRow>
        );
        return feature === "quantization" ? (
          <div key={feature}>
            {children}
            <div className="mt-2">
              <p className="text-xs font-medium text-muted-foreground">
                {t("settings.general.mlWarmup.advanced")}
              </p>
              {row}
            </div>
          </div>
        ) : (
          <div key={feature}>{row}</div>
        );
      })}
      {note ? (
        <p
          role={error ? "alert" : undefined}
          className={
            error
              ? "mt-1 text-xs text-destructive"
              : "mt-1 text-xs text-muted-foreground"
          }
        >
          {note}
        </p>
      ) : null}
    </SettingsSection>
  );
}
