// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { CrabIcon, PowerIcon, TelegramIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useState } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Label } from "@/components/ui/label";
import { Spinner } from "@/components/ui/spinner";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { patchClawSettings } from "../api";
import { ClawModelPicker, ClawZonePicker } from "../pickers";
import { browserTimeZone } from "../time-zone";
import { ClawAccessChoice } from "../settings/access-select";
import { BARE_SELECT, CARD, SettingsRow } from "../settings/settings-ui";
import { useClawStore } from "../store";
import { useClawLifecycle } from "./use-claw-lifecycle";
import { CLAW_PANE_TOP } from "./claw-stage";
import { useClawView } from "./use-claw-view";

/** The Chat tab before the claw's first start: the few choices that matter, then Start. */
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
      <section className="mt-[5vh] flex w-full max-w-xl flex-col gap-6" data-claw-setup="">
        <div className="flex flex-col items-center gap-3 text-center">
          <span className="flex size-12 items-center justify-center rounded-2xl bg-muted text-foreground">
            <HugeiconsIcon icon={CrabIcon} strokeWidth={1.75} className="size-6" />
          </span>
          <h2 className="font-heading text-ui-26 font-semibold tracking-[-0.02em]">{t("claw.setup.title")}</h2>
          <p className="max-w-md text-ui-15 leading-relaxed text-muted-foreground">{t("claw.setup.intro")}</p>
        </div>
        <div className={CARD}>
          <SettingsRow label={t("claw.setup.model")} description={t("claw.settings.model.hint", { name })}>
            <div className="flex min-w-0 max-w-full items-center justify-end [&>button:first-child]:min-w-0">
              <ClawModelPicker value={model} onChange={setModel} />
            </div>
          </SettingsRow>
          <ClawAccessChoice value={access} onChange={setAccess} />
          <SettingsRow label={t("claw.setup.timezone")} description={t("claw.settings.timezone.hint")}>
            <span className="flex items-center gap-1">
              {zone === detected ? (
                <span className="text-ui-12 text-muted-foreground">{t("claw.setup.detected")}</span>
              ) : null}
              <ClawZonePicker value={zone} onChange={setZone} disabled={false} now={now} className={BARE_SELECT} />
            </span>
          </SettingsRow>
          <SettingsRow
            label={t("claw.setup.telegram")}
            description={telegram?.paired ? undefined : t("claw.setup.telegramOptional", { name })}
          >
            {telegram?.paired ? (
              <span className="flex items-center gap-1.5 text-ui-15 text-muted-foreground">
                <HugeiconsIcon icon={TelegramIcon} strokeWidth={1.75} className="size-4 text-[#229ED9]" />
                {t("claw.setup.telegramConnected", { bot: telegram.bot_username })}
              </span>
            ) : (
              <Button variant="outline" size="sm" onClick={() => setPane("settings")}>
                <HugeiconsIcon icon={TelegramIcon} strokeWidth={1.75} className="size-4" />
                {t("claw.setup.telegramConnect")}
              </Button>
            )}
          </SettingsRow>
        </div>
        <div className="flex flex-col-reverse items-stretch gap-4 px-1 sm:flex-row sm:items-center sm:justify-between">
          <Label className="flex items-center gap-2 text-ui-14 font-normal text-foreground/85">
            <Checkbox checked={keepRunning} onCheckedChange={(value) => setKeepRunning(value === true)} />
            {t("claw.setup.keepRunning", { name })}
          </Label>
          <Button
            variant="primary"
            size="lg"
            className="rounded-full"
            disabled={saving || busy !== null}
            onClick={() => void begin()}
            data-claw-action="setup-start"
          >
            {saving || busy ? (
              <Spinner className="size-4" />
            ) : (
              <HugeiconsIcon icon={PowerIcon} strokeWidth={2} className="size-4" />
            )}
            {t("claw.setup.start", { name })}
          </Button>
        </div>
      </section>
    </div>
  );
}
