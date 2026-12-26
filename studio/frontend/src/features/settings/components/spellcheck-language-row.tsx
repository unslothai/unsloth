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
import { useLocale, useT } from "@/i18n";
import { useEffect, useState } from "react";
import { relaunchToApplyGpuRendering } from "../api/gpu-rendering";
import {
  type SpellCheckLanguageStatus,
  loadSpellCheckLanguage,
  spellCheckLanguageOptions,
  updateSpellCheckLanguage,
} from "../api/spellcheck-language";
import { SettingsRow } from "./settings-row";

// Radix Select has no empty value.
const SYSTEM = "system";

/** Desktop only; hidden where the language can't change and with an older shell. */
export function SpellCheckLanguageRow({ disabled }: { disabled: boolean }) {
  const t = useT();
  const locale = useLocale();
  const [status, setStatus] = useState<SpellCheckLanguageStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    let cancelled = false;
    void loadSpellCheckLanguage()
      .then((loaded) => !cancelled && setStatus(loaded))
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  if (!status?.configurable) return null;

  const run = async (action: () => Promise<unknown>) => {
    setBusy(true);
    setError(null);
    try {
      await action();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setBusy(false);
    }
  };
  const pick = (value: string) =>
    run(async () =>
      setStatus(await updateSpellCheckLanguage(value === SYSTEM ? null : value)),
    );

  return (
    <SettingsRow
      label={t("settings.appearance.language.spellCheckLanguage")}
      below={
        status.restartRequired || error ? (
          <div className="flex items-center justify-end gap-2 text-xs">
            {error ? (
              <span className="text-destructive">{error}</span>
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
      <Select
        value={status.language ?? SYSTEM}
        onValueChange={(value) => void pick(value)}
        disabled={disabled || busy}
      >
        <SelectTrigger
          aria-label={t("settings.appearance.language.spellCheckLanguage")}
          className="w-56 data-[size=default]:h-control"
        >
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value={SYSTEM}>
            {t("settings.appearance.language.spellCheckLanguageSystem")}
          </SelectItem>
          {spellCheckLanguageOptions(locale, status.language).map((option) => (
            <SelectItem key={option.value} value={option.value}>
              {option.label}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </SettingsRow>
  );
}
