// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { usePersistedToggle } from "@/hooks/use-persisted-toggle";
import { useT } from "@/i18n";
import { useEffect, useState } from "react";
import {
  loadDownloadSpeedLimitSettings,
  updateDownloadSpeedLimitSettings,
} from "../api/download-speed-limit";
import { formatLimit, parseLimit } from "../lib/download-limit-units";
import { SettingsRow } from "./settings-row";

export function DownloadSpeedLimitRow() {
  const t = useT();
  const [useBits, setUseBits] = usePersistedToggle(
    "unsloth:downloads:use-bits",
  );
  const unit = useBits ? "Mbit/s" : "MB/s";
  const [saved, setSaved] = useState<number | null>();
  const [draft, setDraft] = useState<string | null>(null);
  const value = draft ?? formatLimit(saved ?? null, unit);
  const [error, setError] = useState<string | null>(null);
  const [isSaving, setIsSaving] = useState(false);

  useEffect(() => {
    let cancelled = false;
    loadDownloadSpeedLimitSettings()
      .then((settings) => {
        if (!cancelled) {
          setSaved((current) =>
            current === undefined ? settings.mbps : current,
          );
        }
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, []);

  const save = async () => {
    const mbps = parseLimit(value, unit);
    if (Number.isNaN(mbps)) {
      setError(t("settings.general.downloads.speedLimitInvalid", { unit }));
      return;
    }
    setIsSaving(true);
    setError(null);
    try {
      const settings = await updateDownloadSpeedLimitSettings(mbps);
      setSaved(settings.mbps);
      setDraft(null);
    } catch (saveError) {
      setError(
        saveError instanceof Error
          ? saveError.message
          : t("settings.general.downloads.speedLimitInvalid", { unit }),
      );
    } finally {
      setIsSaving(false);
    }
  };

  return (
    <SettingsRow
      label={t("settings.general.downloads.speedLimit")}
      description={t("settings.general.downloads.speedLimitDescription")}
      below={
        error ? (
          <span className="max-w-[calc(260px*var(--ui-space-scale,1))] text-right text-xs text-destructive">
            {error}
          </span>
        ) : null
      }
    >
      <div className="flex items-center gap-2">
        <div className="flex items-center gap-1.5">
          <Input
            type="number"
            min={0}
            step="any"
            disabled={isSaving}
            value={value}
            placeholder={t("settings.general.downloads.speedLimitNoLimit")}
            aria-label={`${t("settings.general.downloads.speedLimit")} (${unit})`}
            onChange={(event) => {
              setError(null);
              setDraft(event.target.value);
            }}
            className="h-control w-24"
          />
          <Select
            value={unit}
            disabled={isSaving}
            onValueChange={(next) => {
              if (next !== "MB/s" && next !== "Mbit/s") {
                return;
              }
              if (draft !== null) {
                const mbps = parseLimit(draft, unit);
                if (Number.isNaN(mbps)) {
                  setError(
                    t("settings.general.downloads.speedLimitInvalid", { unit }),
                  );
                  return;
                }
                setDraft(formatLimit(mbps, next));
              }
              setError(null);
              setUseBits(next === "Mbit/s");
            }}
          >
            <SelectTrigger
              size="sm"
              aria-label={t("settings.general.downloads.speedLimit")}
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent align="end">
              <SelectItem value="MB/s">MB/s</SelectItem>
              <SelectItem value="Mbit/s">Mbit/s</SelectItem>
            </SelectContent>
          </Select>
        </div>
        <Button
          variant="outline"
          size="sm"
          disabled={isSaving || (saved === undefined && draft === null)}
          onClick={save}
        >
          {isSaving ? t("common.saving") : t("common.save")}
        </Button>
      </div>
    </SettingsRow>
  );
}
