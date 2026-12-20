// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { PowerIcon, TelegramIcon } from "@hugeicons/core-free-icons";
import { SlothIcon } from "@/features/claw/sloth-icon";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useState } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { CompactRowsContext } from "@/features/settings/components/settings-row";
import { useT } from "@/i18n";
import { browserTimeZone } from "@/lib/time-format";
import { cn } from "@/lib/utils";
import { patchClawSettings } from "../api";
import { ClawModelRow, ClawZonePicker } from "../pickers";
import { ClawAccessChoice } from "../settings/access-select";
import { SELECT_TRIGGER, SettingsRow } from "../settings/settings-ui";
import { useClawStore } from "../store";
import { useClawLifecycle } from "./use-claw-lifecycle";
import { CLAW_PANE_TOP } from "./claw-stage";
import { useClawView } from "./use-claw-view";

export function ClawSetupCard(): ReactElement {
  const t = useT();
  const status = useClawStore((state) => state.status);
  const { busy, start } = useClawLifecycle();
  const { setPane } = useClawView();
  const [model, setModel] = useState<string | null>(status?.model.id ?? null);
  const [access, setAccess] = useState<"sandbox" | "full">(status?.access ?? "sandbox");
  const detected = browserTimeZone();
  const [now] = useState(() => Date.now());
  const [zone, setZone] = useState(
    status?.timezone && status.timezone !== "UTC" ? status.timezone : detected,
  );
  const [keepRunning, setKeepRunning] = useState(true);
  const [saving, setSaving] = useState(false);
  const telegram = status?.channels.telegram;
  const name = status?.name || t("claw.defaultName");
  const begin = async () => {
    setSaving(true);
    try {
      await patchClawSettings({ model, access, timezone: zone });
    } catch (error) {
      toast.error(t("claw.settings.saveFailed"), {
        description: error instanceof Error ? error.message : undefined,
      });
      setSaving(false);
      return;
    }
    await start({ zoneChosen: true });
    if (!keepRunning) {
      await patchClawSettings({ enabled: false }).catch(() => undefined);
    }
    setSaving(false);
  };
  return (
    <div className={cn("flex flex-1 items-start justify-center overflow-y-auto px-4 pb-10", CLAW_PANE_TOP)}>
      <section className="mt-[6vh] flex w-full max-w-xl flex-col gap-8" data-claw-setup="">
        <div className="flex flex-col items-center gap-2 text-center">
          <span className="mb-2 flex size-12 items-center justify-center rounded-2xl bg-muted text-foreground/70">
            <HugeiconsIcon icon={SlothIcon} strokeWidth={1.75} className="size-6" />
          </span>
          <h2 className="font-heading text-2xl tracking-[-0.02em]">{t("claw.setup.title")}</h2>
          <p className="text-sm text-muted-foreground">{t("claw.setup.intro")}</p>
        </div>
        <div className="flex flex-col gap-4">
          <CompactRowsContext.Provider value={true}>
            <div className="flex flex-col rounded-2xl bg-muted/80 p-2 dark:bg-muted/40 [&_[data-settings-label]]:px-3 [&_[data-settings-label]]:py-3">
              <ClawModelRow name={name} value={model} onChange={setModel} />
              <ClawAccessChoice value={access} onChange={setAccess} />
              <SettingsRow label={t("claw.setup.timezone")} hint={t("claw.settings.timezone.hint")}>
                <span className="flex items-center gap-2">
                  {zone === detected ? (
                    <span className="text-xs text-muted-foreground">{t("claw.setup.detected")}</span>
                  ) : null}
                  <ClawZonePicker value={zone} onChange={setZone} disabled={false} now={now} className={SELECT_TRIGGER} />
                </span>
              </SettingsRow>
              <SettingsRow
                label={t("claw.setup.telegram")}
                hint={telegram?.paired ? undefined : t("claw.setup.telegramOptional", { name })}
              >
                {telegram?.paired ? (
                  <span className="flex items-center gap-1.5 text-sm text-muted-foreground">
                    <HugeiconsIcon icon={TelegramIcon} strokeWidth={1.75} className="size-4 text-[#229ED9]" />
                    {t("claw.setup.telegramConnected", { bot: telegram.bot_username })}
                  </span>
                ) : (
                  <Button variant="outline" size="sm" className="rounded-full" onClick={() => setPane("settings")}>
                    <HugeiconsIcon icon={TelegramIcon} strokeWidth={1.75} className="size-4" />
                    {t("claw.setup.telegramConnect")}
                  </Button>
                )}
              </SettingsRow>
              <SettingsRow label={t("claw.setup.keepRunning", { name })}>
                <Switch
                  checked={keepRunning}
                  onCheckedChange={setKeepRunning}
                  aria-label={t("claw.setup.keepRunning", { name })}
                />
              </SettingsRow>
            </div>
          </CompactRowsContext.Provider>
          <Button
            variant="primary"
            size="lg"
            className="w-full rounded-full"
            disabled={saving || busy !== null}
            onClick={() => void begin()}
            data-claw-action="setup-start"
          >
            {saving || busy ? (
              <Spinner className="size-4" />
            ) : (
              <HugeiconsIcon icon={PowerIcon} strokeWidth={1.75} className="size-icon" />
            )}
            {t("claw.setup.start", { name })}
          </Button>
        </div>
      </section>
    </div>
  );
}
