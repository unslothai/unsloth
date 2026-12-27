// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { SegmentedControl } from "@/components/segmented-control";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { ZonePicker } from "@/features/scheduled-tasks/zone-picker";
import { SettingsRow } from "@/features/settings/components/settings-row";
import { useLocale, useT } from "@/i18n";
import { browserTimeZone, getTimeZone } from "@/lib/time-format";
import { type FormEvent, useState } from "react";
import { tokenLimitErrorText } from "./error-text";
import {
  type Amount,
  type AmountUnit,
  type TokenLimit,
  amountOf,
  tokensOf,
} from "./limit";
import { changeTokenLimit, setTokenLimitPassword } from "./store";

const MIN_PASSWORD_LENGTH = 4;

function AmountRow({
  label,
  amount,
  onChange,
  placeholder,
}: {
  label: string;
  amount: Amount;
  onChange: (amount: Amount) => void;
  placeholder?: string;
}) {
  const t = useT();
  return (
    <SettingsRow label={label}>
      <div className="flex items-center gap-1.5">
        <Input
          inputMode="decimal"
          autoComplete="off"
          aria-label={label}
          value={amount.text}
          placeholder={placeholder}
          onChange={(event) =>
            onChange({ ...amount, text: event.target.value })
          }
          className="h-control w-24"
        />
        <Select
          value={amount.unit}
          onValueChange={(unit) =>
            onChange({ ...amount, unit: unit as AmountUnit })
          }
        >
          <SelectTrigger size="sm" aria-label={label}>
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="thousand">{t("tokenLimit.thousand")}</SelectItem>
            <SelectItem value="million">{t("tokenLimit.million")}</SelectItem>
          </SelectContent>
        </Select>
      </div>
    </SettingsRow>
  );
}

export function TokenLimitDialog({
  limit,
  onClose,
}: {
  limit: TokenLimit;
  onClose: () => void;
}) {
  const t = useT();
  const locale = useLocale();
  const [period, setPeriod] = useState(limit.period);
  const [separate, setSeparate] = useState(limit.separate);
  const [total, setTotal] = useState(() => amountOf(limit.tokens, locale));
  const [local, setLocal] = useState(() =>
    amountOf(limit.local_tokens, locale),
  );
  const [cloud, setCloud] = useState(() =>
    amountOf(limit.cloud_tokens, locale),
  );
  const [counting, setCounting] = useState(limit.counting);
  const [zone, setZone] = useState(
    limit.enabled ? limit.time_zone : (getTimeZone() ?? browserTimeZone()),
  );
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const noLimit = t("tokenLimit.noLimit");

  const run = async (action: () => Promise<unknown>) => {
    setBusy(true);
    setError("");
    try {
      await action();
      onClose();
    } catch (cause) {
      setError(tokenLimitErrorText(cause));
      setBusy(false);
    }
  };
  // Without one set, a typed password is a new one to save, not one to check.
  const current = (limit.has_password && password) || undefined;

  const save = (event: FormEvent) => {
    event.preventDefault();
    // Not the dialogs this one is opened from.
    event.stopPropagation();
    const caps = separate
      ? { local_tokens: tokensOf(local), cloud_tokens: tokensOf(cloud) }
      : { tokens: tokensOf(total) };
    const amounts = Object.values(caps);
    if (amounts.some(Number.isNaN) || amounts.every((cap) => cap === null)) {
      setError(t("tokenLimit.invalid"));
      return;
    }
    void run(async () => {
      await changeTokenLimit({
        enabled: true,
        period,
        separate,
        ...caps,
        counting,
        time_zone: zone,
        password: current,
      });
      if (password && !limit.has_password)
        await setTokenLimitPassword(password);
    });
  };

  return (
    <Dialog open={true} onOpenChange={(open) => !open && !busy && onClose()}>
      <DialogContent className="sm:max-w-lg">
        <form onSubmit={save}>
          <DialogHeader>
            <DialogTitle>{t("tokenLimit.title")}</DialogTitle>
            <DialogDescription>{t("tokenLimit.finishes")}</DialogDescription>
          </DialogHeader>
          <div className="mt-4 flex flex-col">
            <SegmentedControl
              value={period}
              onValueChange={setPeriod}
              ariaLabel={t("tokenLimit.title")}
              className="mb-2"
              options={[
                { value: "daily", label: t("scheduledTasks.form.daily") },
                { value: "weekly", label: t("scheduledTasks.form.weekly") },
                { value: "monthly", label: t("scheduledTasks.form.monthly") },
              ]}
            />
            {separate ? (
              <>
                <AmountRow
                  label={t("settings.connectors.kindLocal")}
                  amount={local}
                  onChange={setLocal}
                  placeholder={noLimit}
                />
                <AmountRow
                  label={t("tokenLimit.cloudModels")}
                  amount={cloud}
                  onChange={setCloud}
                  placeholder={noLimit}
                />
              </>
            ) : (
              <AmountRow
                label={t("tokenLimit.amount")}
                amount={total}
                onChange={setTotal}
              />
            )}
            <SettingsRow label={t("tokenLimit.separate")}>
              <Switch
                aria-label={t("tokenLimit.separate")}
                checked={separate}
                onCheckedChange={setSeparate}
              />
            </SettingsRow>
            <SettingsRow
              label={t("tokenLimit.counting")}
              hint={t("tokenLimit.countingHint")}
            >
              <Select
                value={counting}
                onValueChange={(next) =>
                  setCounting(next as TokenLimit["counting"])
                }
              >
                <SelectTrigger size="sm" aria-label={t("tokenLimit.counting")}>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="all">
                    {t("tokenLimit.countingAll")}
                  </SelectItem>
                  <SelectItem value="new">
                    {t("tokenLimit.countingNew")}
                  </SelectItem>
                </SelectContent>
              </Select>
            </SettingsRow>
            <SettingsRow label={t("scheduledTasks.form.timeZone")}>
              <ZonePicker
                value={zone}
                onChange={setZone}
                disabled={busy}
                now={limit.resets_at}
                className="h-control gap-1.5 rounded-full border border-border bg-background px-3.5 text-sm dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]"
              />
            </SettingsRow>
            <SettingsRow
              label={t("settings.general.password")}
              description={t("tokenLimit.passwordHint")}
              below={
                limit.has_password ? (
                  <Button
                    type="button"
                    variant="link"
                    size="xs"
                    disabled={busy || !password}
                    onClick={() =>
                      void run(() => setTokenLimitPassword(null, password))
                    }
                  >
                    {t("tokenLimit.removePassword")}
                  </Button>
                ) : null
              }
            >
              <Input
                type="password"
                autoComplete={limit.has_password ? "off" : "new-password"}
                aria-label={t("settings.general.password")}
                minLength={MIN_PASSWORD_LENGTH}
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                className="h-control w-40"
              />
            </SettingsRow>
            {error ? (
              <p role="alert" className="pt-1 text-xs text-destructive">
                {error}
              </p>
            ) : null}
          </div>
          <DialogFooter className="mt-4">
            {limit.enabled ? (
              <Button
                type="button"
                variant="ghost"
                className="sm:mr-auto"
                disabled={busy}
                onClick={() =>
                  void run(() =>
                    changeTokenLimit({ enabled: false, password: current }),
                  )
                }
              >
                {t("tokenLimit.turnOff")}
              </Button>
            ) : null}
            <Button
              type="button"
              variant="outline"
              disabled={busy}
              onClick={onClose}
            >
              {t("common.cancel")}
            </Button>
            <Button type="submit" variant="dark" disabled={busy}>
              {t(busy ? "common.saving" : "common.save")}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
