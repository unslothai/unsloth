// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { SegmentedControl } from "@/components/segmented-control";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { useProfileStats } from "@/features/profile/hooks/use-profile-stats";
import {
  formatCompactNumber,
  formatFullNumber,
} from "@/features/profile/utils/stats-format";
import { ZonePicker } from "@/features/scheduled-tasks/zone-picker";
import { SettingsRow } from "@/features/settings/components/settings-row";
import { useLocale, useT } from "@/i18n";
import { browserTimeZone, getTimeZone } from "@/lib/time-format";
import { useState } from "react";
import { DialogForm } from "./dialog-form";
import {
  type Amount,
  type AmountUnit,
  PERIOD_LABELS,
  type TokenLimit,
  amountOf,
  tokensOf,
} from "./limit";
import { CurrentPassword, ErrorText, PasswordInput } from "./password-field";
import {
  changeTokenLimit,
  passwordRefused,
  setTokenLimitPassword,
  tokenLimitErrorText,
} from "./store";

const MIN_PASSWORD_LENGTH = 4;

type Change = {
  label: string;
  run: (password?: string) => Promise<unknown>;
  /** Leaves the form open with what was typed. */
  stays?: boolean;
};

function AmountRow({
  label,
  hint,
  amount,
  onChange,
  placeholder,
  invalid,
}: {
  label: string;
  hint?: string;
  amount: Amount;
  onChange: (amount: Amount) => void;
  placeholder?: string;
  invalid: boolean;
}) {
  const t = useT();
  const locale = useLocale();
  // Spelled out: a decimal point or the wrong unit is easy to miss.
  const tokens = tokensOf(amount);
  const total = tokens
    ? t("generationStats.tokens", { count: formatFullNumber(tokens, locale) })
    : hint;
  return (
    <SettingsRow label={label} description={total}>
      <div className="flex items-center gap-1.5">
        <Input
          inputMode="decimal"
          autoComplete="off"
          aria-label={label}
          aria-invalid={invalid || undefined}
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
          <SelectTrigger size="sm" aria-label={t("tokenLimit.unit")}>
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
  // Something to size the first limit by.
  const peakDay = useProfileStats().stats?.peakDay;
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
  const [newPassword, setNewPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [badAmount, setBadAmount] = useState(false);
  // The change waiting for the password, once the server has asked for it.
  const [locked, setLocked] = useState<Change | null>(null);
  const [password, setPassword] = useState("");

  const backToForm = () => {
    setLocked(null);
    setPassword("");
    setError("");
  };

  const make = async (change: Change) => {
    setBusy(true);
    setError("");
    try {
      await change.run(password || undefined);
      if (!change.stays) return onClose();
      backToForm();
      setBusy(false);
    } catch (cause) {
      const asked = passwordRefused(cause);
      if (asked) setLocked(change);
      setError(asked && !password ? "" : tokenLimitErrorText(cause));
      setBusy(false);
    }
  };

  const save = () => {
    const caps = separate
      ? { local_tokens: tokensOf(local), cloud_tokens: tokensOf(cloud) }
      : { tokens: tokensOf(total) };
    const amounts = Object.values(caps);
    if (amounts.some(Number.isNaN) || amounts.every((cap) => cap === null)) {
      setBadAmount(true);
      return;
    }
    void make({
      label: t("common.save"),
      run: async (current) => {
        await changeTokenLimit({
          enabled: true,
          period,
          separate,
          ...caps,
          counting,
          time_zone: zone,
          password: current,
        });
        if (newPassword) await setTokenLimitPassword(newPassword);
      },
    });
  };

  const typed = (set: (amount: Amount) => void) => (amount: Amount) => {
    set(amount);
    setBadAmount(false);
  };

  const switchSeparate = (next: boolean) => {
    setSeparate(next);
    setBadAmount(false);
    if (next && !local.text && !cloud.text) {
      setLocal(total);
      setCloud(total);
    }
  };

  return (
    <DialogForm
      title={t(locked ? "tokenLimit.enterPassword" : "tokenLimit.title")}
      description={t(locked ? "tokenLimit.locked" : "tokenLimit.finishes")}
      submitLabel={locked?.label ?? t(busy ? "common.saving" : "common.save")}
      busy={busy}
      wide={!locked}
      footerStart={
        limit.enabled && !locked ? (
          <Button
            type="button"
            variant="ghost"
            className="sm:-ms-3 sm:me-auto"
            disabled={busy}
            onClick={() =>
              void make({
                label: t("tokenLimit.turnOff"),
                run: (current) =>
                  changeTokenLimit({ enabled: false, password: current }),
              })
            }
          >
            {t("tokenLimit.turnOff")}
          </Button>
        ) : null
      }
      onSubmit={() => (locked ? void make(locked) : save())}
      onCancel={locked ? backToForm : undefined}
      onClose={onClose}
    >
      {locked ? (
        <CurrentPassword
          value={password}
          onChange={setPassword}
          error={error}
        />
      ) : (
        <div className="mt-5 flex flex-col">
          <SegmentedControl
            value={period}
            onValueChange={setPeriod}
            ariaLabel={t("tokenLimit.title")}
            className="mb-2"
            options={[
              { value: "daily", label: t(PERIOD_LABELS.daily) },
              { value: "weekly", label: t(PERIOD_LABELS.weekly) },
              { value: "monthly", label: t(PERIOD_LABELS.monthly) },
            ]}
          />
          {separate ? (
            <>
              <AmountRow
                label={t("settings.connectors.kindLocal")}
                amount={local}
                onChange={typed(setLocal)}
                placeholder={t("tokenLimit.noLimit")}
                invalid={badAmount}
              />
              <AmountRow
                label={t("tokenLimit.cloudModels")}
                amount={cloud}
                onChange={typed(setCloud)}
                placeholder={t("tokenLimit.noLimit")}
                invalid={badAmount}
              />
            </>
          ) : (
            <AmountRow
              label={t("tokenLimit.amount")}
              hint={
                peakDay
                  ? `${t("settings.profile.stats.peakTokens")}: ${formatCompactNumber(peakDay.tokens, locale)}`
                  : undefined
              }
              amount={total}
              onChange={typed(setTotal)}
              invalid={badAmount}
            />
          )}
          <ErrorText>{badAmount ? t("tokenLimit.invalid") : ""}</ErrorText>
          <SettingsRow label={t("tokenLimit.separate")}>
            <Switch
              aria-label={t("tokenLimit.separate")}
              checked={separate}
              onCheckedChange={switchSeparate}
            />
          </SettingsRow>
          <SettingsRow
            label={t("tokenLimit.counting")}
            description={t(
              counting === "all"
                ? "tokenLimit.countingAllHint"
                : "tokenLimit.countingNewHint",
            )}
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
          >
            {limit.has_password ? (
              <Button
                type="button"
                size="sm"
                variant="outline"
                disabled={busy}
                onClick={() =>
                  void make({
                    label: t("tokenLimit.removePassword"),
                    run: (current) => setTokenLimitPassword(null, current),
                    stays: true,
                  })
                }
              >
                {t("tokenLimit.removePassword")}
              </Button>
            ) : (
              <PasswordInput
                autoComplete="new-password"
                minLength={MIN_PASSWORD_LENGTH}
                placeholder={t("studio.params.optional")}
                value={newPassword}
                onChange={(event) => setNewPassword(event.target.value)}
                className="w-44"
              />
            )}
          </SettingsRow>
          <ErrorText>{error}</ErrorText>
        </div>
      )}
    </DialogForm>
  );
}
