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
import { setSystemLanguages, useLocale, useT } from "@/i18n";
import { useEffect, useState } from "react";
import { relaunchToApplyGpuRendering } from "../api/gpu-rendering";
import {
  type SpellCheckLanguageStatus,
  autoLocaleLanguages,
  loadSpellCheckLanguage,
  spellCheckLanguageOptions,
  updateSpellCheckLanguage,
} from "../api/spellcheck-language";
import { SettingsRow } from "./settings-row";

// Radix Select has no empty value, so the system language gets its own.
const SYSTEM = "system";
const NOTE_CLASS =
  "max-w-[calc(280px*var(--ui-space-scale,1))] text-right text-xs";

/** Desktop only: the dictionary the web view underlines words with. Hidden where it can't change. */
export function SpellCheckLanguageRow({ disabled }: { disabled: boolean }) {
  const t = useT();
  const locale = useLocale();
  const [status, setStatus] = useState<SpellCheckLanguageStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    let cancelled = false;
    // An older shell lacks the command; the row then stays hidden.
    void loadSpellCheckLanguage()
      .then((loaded) => {
        if (cancelled) return;
        setSystemLanguages(autoLocaleLanguages(loaded));
        setStatus(loaded);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  if (!status?.configurable) return null;

  const pick = async (value: string) => {
    setBusy(true);
    setError(null);
    try {
      const saved = await updateSpellCheckLanguage(
        value === SYSTEM ? null : value,
      );
      // On Windows a picked language also replaces navigator.languages after the restart.
      setSystemLanguages(autoLocaleLanguages(saved));
      setStatus(saved);
    } catch (cause) {
      setError(
        cause instanceof Error
          ? cause.message
          : t("settings.appearance.language.spellCheckLanguageSaveError"),
      );
    } finally {
      setBusy(false);
    }
  };

  const relaunch = async () => {
    setBusy(true);
    setError(null);
    try {
      // False means a quit is already pending and its dialog is showing.
      await relaunchToApplyGpuRendering();
    } catch (cause) {
      setError(
        cause instanceof Error
          ? cause.message
          : t("settings.appearance.gpuRendering.restartError"),
      );
    } finally {
      setBusy(false);
    }
  };

  const below =
    status.restartRequired || error ? (
      <div className="flex flex-col items-end gap-1.5">
        {status.restartRequired ? (
          <div className="flex items-center gap-2">
            <span className={`${NOTE_CLASS} text-muted-foreground`}>
              {t("settings.appearance.gpuRendering.restartPending")}
            </span>
            <Button
              type="button"
              variant="outline"
              size="sm"
              disabled={busy}
              onClick={() => void relaunch()}
            >
              {t("settings.appearance.gpuRendering.restartNow")}
            </Button>
          </div>
        ) : null}
        {error ? (
          <span className={`${NOTE_CLASS} text-destructive`}>{error}</span>
        ) : null}
      </div>
    ) : null;

  return (
    <SettingsRow
      label={t("settings.appearance.language.spellCheckLanguage")}
      description={t(
        "settings.appearance.language.spellCheckLanguageDescription",
      )}
      below={below}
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
