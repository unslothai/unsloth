// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Switch } from "@/components/ui/switch";
import { useBrowserPrefsStore, useNativeBrowser } from "@/features/browser";
import { useT } from "@/i18n";
import { ProtectionSwitchRow } from "./protection-switch-row";
import { SettingsRow } from "./settings-row";

/** Only the desktop app's own browser can refuse servers. On the Browser and the Security page. */
export function BrowserBlockingRows() {
  const t = useT();
  const native = useNativeBrowser((state) => state.enabled);
  const blockAds = useBrowserPrefsStore((state) => state.blockAds);
  const blockHarmful = useBrowserPrefsStore((state) => state.blockHarmful);
  const { setBlockAds, setBlockHarmful } = useBrowserPrefsStore.getState();
  if (!native) return null;
  return (
    <>
      <SettingsRow label={t("browser.blockAdsSetting")} description={t("browser.blockAdsSettingDescription")}>
        <Switch aria-label={t("browser.blockAdsSetting")} checked={blockAds} onCheckedChange={setBlockAds} />
      </SettingsRow>
      <ProtectionSwitchRow
        label={t("browser.blockHarmfulSetting")}
        description={t("browser.blockHarmfulSettingDescription")}
        checked={blockHarmful}
        onChange={setBlockHarmful}
        offTitle={t("browser.blockHarmfulOffTitle")}
        offDescription={t("browser.blockHarmfulOffDescription")}
      />
    </>
  );
}
