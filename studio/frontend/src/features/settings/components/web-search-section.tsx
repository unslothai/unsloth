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
import { toast } from "@/lib/toast";
import { type ReactElement, type ReactNode, useEffect, useState } from "react";
import { settingsRequest } from "../api/request";
import { SettingsRow } from "./settings-row";
import { SettingsSection } from "./settings-section";

const PATH = "/api/settings/web-search";

type WebSearchSettings = {
  max_results: number;
  blocked_sites: string[];
};

const RESULT_CHOICES = [3, 5, 8, 10, 15, 20];

export function WebSearchSection({
  editable,
  children,
}: {
  editable: boolean;
  children?: ReactNode;
}): ReactElement {
  const t = useT();
  const [settings, setSettings] = useState<WebSearchSettings | null>(null);
  const [sites, setSites] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!editable) return;
    let cancelled = false;
    settingsRequest<WebSearchSettings>(PATH, "").then(
      (loaded) => !cancelled && setSettings(loaded),
      () => undefined,
    );
    return () => {
      cancelled = true;
    };
  }, [editable]);

  const save = async (body: Record<string, unknown>): Promise<boolean> => {
    setBusy(true);
    try {
      setSettings(
        await settingsRequest<WebSearchSettings>(
          PATH,
          t("settings.chat.webSearch.saveError"),
          { method: "PUT", body },
        ),
      );
      return true;
    } catch (error) {
      toast.error(t("settings.chat.webSearch.saveError"), {
        description: error instanceof Error ? error.message : undefined,
      });
      return false;
    } finally {
      setBusy(false);
    }
  };

  const savedSites = settings?.blocked_sites.join("\n") ?? "";

  return (
    <SettingsSection title={t("settings.chat.webSearch.sectionTitle")}>
      {settings ? (
        <>
          <SettingsRow
            label={t("settings.chat.webSearch.results")}
            description={t("settings.chat.webSearch.resultsDescription")}
          >
            <Select
              value={String(settings.max_results)}
              disabled={busy}
              onValueChange={(next) => void save({ max_results: Number(next) })}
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
                disabled={busy}
                onChange={(event) => setSites(event.target.value)}
                className="max-h-40 min-h-0 w-60 min-w-0"
              />
              <Button
                variant="outline"
                size="sm"
                disabled={busy || sites === null || sites.trim() === savedSites}
                onClick={() =>
                  void save({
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
      ) : null}
      {children}
    </SettingsSection>
  );
}
