// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Switch } from "@/components/ui/switch";
import { useT } from "@/i18n";
import { useState } from "react";
import {
  loadManagedProviderUrls,
  updateManagedProviderUrls,
} from "../api/managed-provider-urls";
import { isSettingsRouteAbsent } from "../api/settings-route-absent";
import { useServerSetting } from "../hooks/use-server-setting";
import { SettingsRow } from "./settings-row";
import { SettingsSection } from "./settings-section";

// Owner only: rendered from the Accounts tab.
export function ManagedProviderUrlsSection() {
  const t = useT();
  const [absent, setAbsent] = useState(false);
  const { settings, error, saving, save } = useServerSetting({
    load: () =>
      loadManagedProviderUrls().catch((cause) => {
        if (isSettingsRouteAbsent(cause)) setAbsent(true);
        throw cause;
      }),
    loadError: t("settings.general.managedProviderUrls.loadError"),
    saveError: t("settings.general.managedProviderUrls.saveError"),
  });

  if (absent) return null;

  return (
    <SettingsSection
      title={t("settings.general.managedProviderUrls.sectionTitle")}
    >
      <SettingsRow
        label={t("settings.general.managedProviderUrls.enableLabel")}
        description={t(
          "settings.general.managedProviderUrls.enableDescription",
        )}
        below={
          settings?.lockedByEnvironment || error ? (
            <div className="flex flex-col items-end gap-1">
              {settings?.lockedByEnvironment ? (
                <span className="max-w-[calc(260px*var(--ui-space-scale,1))] text-right text-xs text-muted-foreground">
                  {t(
                    "settings.general.managedProviderUrls.lockedByEnvironment",
                  )}
                </span>
              ) : null}
              {error ? (
                <span className="max-w-[calc(260px*var(--ui-space-scale,1))] text-right text-xs text-destructive">
                  {error}
                </span>
              ) : null}
            </div>
          ) : null
        }
      >
        <Switch
          checked={settings?.allowed ?? false}
          disabled={!settings || saving || settings.lockedByEnvironment}
          onCheckedChange={(allowed) =>
            void save(() => updateManagedProviderUrls(allowed))
          }
        />
      </SettingsRow>
    </SettingsSection>
  );
}
