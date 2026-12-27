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
import { Textarea } from "@/components/ui/textarea";
import { useT } from "@/i18n";
import { type ReactElement, useState } from "react";
import { useSettingsForm } from "../hooks/use-settings-form";
import { SettingsRow } from "./settings-row";

type WebSearchSettings = {
  max_results: number;
  blocked_sites: string[];
};

const RESULT_CHOICES = [3, 5, 8, 10, 15, 20];

export function WebSearchRows(): ReactElement | null {
  const t = useT();
  const { settings, saving, update } = useSettingsForm<WebSearchSettings>(
    "/api/settings/web-search", t("settings.chat.webSearch.saveError"),
  );
  const [sites, setSites] = useState<string | null>(null);
  if (!settings) return null;
  const savedSites = settings.blocked_sites.join("\n");

  return (
    <>
      <SettingsRow
        label={t("settings.chat.webSearch.results")}
        description={t("settings.chat.webSearch.resultsDescription")}
      >
        <Select
          value={String(settings.max_results)}
          disabled={saving}
          onValueChange={(next) => void update({ max_results: Number(next) })}
        >
          <SelectTrigger size="sm" aria-label={t("settings.chat.webSearch.results")}>
            <SelectValue />
          </SelectTrigger>
          <SelectContent align="end">
            {[...new Set([...RESULT_CHOICES, settings.max_results])]
              .sort((a, b) => a - b)
              .map((count) => (
                <SelectItem key={count} value={String(count)}>
                  {count}
                </SelectItem>
              ))}
          </SelectContent>
        </Select>
      </SettingsRow>
      <SettingsRow
        label={t("settings.chat.webSearch.blocked")}
        description={t("settings.chat.webSearch.blockedDescription")}
      >
        <div className="flex max-w-full items-center gap-2">
          <Textarea
            rows={2}
            spellCheck={false}
            aria-label={t("settings.chat.webSearch.blocked")}
            placeholder="example.com"
            value={sites ?? savedSites}
            disabled={saving}
            onChange={(event) => setSites(event.target.value)}
            className="max-h-40 min-h-0 w-60 min-w-0"
          />
          <Button
            variant="outline"
            size="sm"
            disabled={saving || sites === null || sites.trim() === savedSites}
            onClick={() =>
              void update({
                blocked_sites: (sites ?? "")
                  .split(/\s+/)
                  .flatMap((site) => site.includes("://") ? [site] : site.split(","))
                  .filter(Boolean),
              }).then((saved) => saved && setSites(null))
            }
          >
            {t("common.save")}
          </Button>
        </div>
      </SettingsRow>
    </>
  );
}
