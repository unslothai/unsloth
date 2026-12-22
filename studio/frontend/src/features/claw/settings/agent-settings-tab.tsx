// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { type ReactElement, useEffect, useRef } from "react";
import { Spinner } from "@/components/ui/spinner";
import { useSettingsDialogStore } from "@/features/settings";
import { useT } from "@/i18n";
import { ClawSettingsSections, SaveBadge } from "./claw-settings-pane";
import { PlainSectionsContext } from "./settings-ui";
import { useClawSettings } from "./use-claw-settings";

/** The agent's own settings page, as a tab of the app's Settings. */
export function AgentSettingsTab(): ReactElement {
  const t = useT();
  const { settings, loadError, save, saveState } = useClawSettings();
  const ref = useRef<HTMLDivElement>(null);
  const scrollTarget = useSettingsDialogStore((state) => state.scrollTarget);
  const consumeScrollTarget = useSettingsDialogStore((state) => state.consumeScrollTarget);
  const loaded = settings !== null;
  useEffect(() => {
    if (scrollTarget !== "agent-menu" || !loaded) return;
    const frame = window.requestAnimationFrame(() => {
      ref.current?.querySelector('[data-claw-settings-section="menu"]')?.scrollIntoView({ block: "start" });
      consumeScrollTarget("agent-menu");
    });
    return () => window.cancelAnimationFrame(frame);
  }, [consumeScrollTarget, loaded, scrollTarget]);
  return (
    <div ref={ref} className="@container" data-agent-settings-tab="">
      <div className="settings-page">
        <h1 className="text-xl font-semibold font-heading">{t("shell.navigation.claw")}</h1>
        {settings ? (
          <PlainSectionsContext.Provider value={true}>
            <ClawSettingsSections settings={settings} save={save} />
          </PlainSectionsContext.Provider>
        ) : (
          <div className="flex justify-center p-6 text-sm text-muted-foreground">
            {loadError ?? <Spinner className="size-5" />}
          </div>
        )}
      </div>
      <SaveBadge state={saveState} />
    </div>
  );
}
