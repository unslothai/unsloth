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
import { SavedTextField } from "./saved-text-field";
import { SettingsRow } from "./settings-row";
import { SettingsSection } from "./settings-section";

const PATH = "/api/settings/web-search";
const KEYED = { brave: "Brave Search", tavily: "Tavily", exa: "Exa" } as const;
type KeyedProvider = keyof typeof KEYED;
type Provider = "auto" | "searxng" | KeyedProvider;

type WebSearchSettings = {
  provider: Provider;
  searxng_url: string;
  max_results: number;
  blocked_sites: string[];
  saved_keys: Record<KeyedProvider, boolean>;
};

const RESULT_CHOICES = [3, 5, 8, 10, 15, 20];

const isKeyed = (provider: Provider): provider is KeyedProvider => provider in KEYED;

export function WebSearchSection({
  editable,
  children,
}: {
  editable: boolean;
  children?: ReactNode;
}): ReactElement {
  const t = useT();
  const [settings, setSettings] = useState<WebSearchSettings | null>(null);
  // A provider that still needs its key or address is only picked, and search keeps using the saved one.
  const [picked, setPicked] = useState<Provider | null>(null);
  const [sites, setSites] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [testing, setTesting] = useState(false);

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
      if ("provider" in body) setPicked(null);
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

  const test = async () => {
    setTesting(true);
    try {
      const result = await settingsRequest<{ ok: boolean; error: string | null }>(
        `${PATH}/test`,
        t("common.error"),
        { method: "POST" },
      );
      if (result.ok) toast.success(t("settings.chat.webSearch.testOk"));
      else toast.error(result.error ?? t("common.error"));
    } catch (error) {
      toast.error(error instanceof Error ? error.message : t("common.error"));
    } finally {
      setTesting(false);
    }
  };

  const provider = picked ?? settings?.provider ?? "auto";
  const pick = (next: Provider) => {
    const ready =
      next === "auto" ||
      (next === "searxng"
        ? Boolean(settings?.searxng_url)
        : Boolean(settings?.saved_keys[next]));
    if (ready) void save({ provider: next });
    else setPicked(next);
  };
  const savedSites = settings?.blocked_sites.join("\n") ?? "";

  return (
    <SettingsSection title={t("settings.chat.webSearch.sectionTitle")}>
      {settings ? (
        <>
          <SettingsRow
            label={t("settings.chat.webSearch.provider")}
            description={t("settings.chat.webSearch.providerDescription")}
          >
            <div className="flex max-w-full items-center gap-2">
              <Button
                variant="outline"
                size="sm"
                disabled={busy || testing || picked !== null}
                onClick={() => void test()}
              >
                {testing
                  ? t("settings.chat.webSearch.testing")
                  : t("settings.chat.webSearch.test")}
              </Button>
              <Select
                value={provider}
                disabled={busy}
                onValueChange={(next) => pick(next as Provider)}
              >
                <SelectTrigger
                  size="sm"
                  className="w-36"
                  aria-label={t("settings.chat.webSearch.provider")}
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent align="end">
                  <SelectItem value="auto">{t("settings.chat.webSearch.automatic")}</SelectItem>
                  <SelectItem value="searxng">SearXNG</SelectItem>
                  {Object.entries(KEYED).map(([value, label]) => (
                    <SelectItem key={value} value={value}>
                      {label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          </SettingsRow>
          {provider === "searxng" ? (
            <SettingsRow
              label={t("settings.chat.webSearch.searxngUrl")}
              description={t("settings.chat.webSearch.searxngDescription")}
            >
              <SavedTextField
                key="searxng"
                label={t("settings.chat.webSearch.searxngUrl")}
                value={settings.searxng_url}
                placeholder="http://localhost:8080"
                disabled={busy}
                saveLabel={picked ? t("settings.chat.webSearch.useProvider") : undefined}
                onSave={(url) => save({ provider: "searxng", searxng_url: url })}
              />
            </SettingsRow>
          ) : null}
          {isKeyed(provider) ? (
            <SettingsRow
              label={t("settings.chat.webSearch.apiKey", { provider: KEYED[provider] })}
              description={t("settings.chat.webSearch.apiKeyDescription")}
              wideControl={true}
            >
              <div className="flex max-w-full items-center gap-2">
                <SavedTextField
                  key={provider}
                  label={t("settings.chat.webSearch.apiKey", { provider: KEYED[provider] })}
                  value=""
                  secret={true}
                  placeholder={
                    settings.saved_keys[provider]
                      ? t("settings.chat.webSearch.keySaved")
                      : undefined
                  }
                  disabled={busy}
                  saveLabel={picked ? t("settings.chat.webSearch.useProvider") : undefined}
                  onSave={(key) => save({ provider, api_keys: { [provider]: key } })}
                />
                {settings.saved_keys[provider] ? (
                  <Button
                    variant="ghost"
                    size="sm"
                    disabled={busy}
                    onClick={() =>
                      void save({ provider: "auto", api_keys: { [provider]: null } })
                    }
                  >
                    {t("settings.chat.webSearch.removeKey")}
                  </Button>
                ) : null}
              </div>
            </SettingsRow>
          ) : null}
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
                    blocked_sites: (sites ?? "").split(/[\s,]+/).filter(Boolean),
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
