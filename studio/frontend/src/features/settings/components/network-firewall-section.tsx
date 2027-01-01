// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { SegmentedPill } from "@/components/segmented-control";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { formatBytes } from "@/features/hub";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { useEffect, useId, useState } from "react";
import {
  NETWORK_MODES,
  type NetworkConnection,
  type NetworkFirewall,
  addNetworkSite,
  loadNetworkConnections,
  loadNetworkFirewall,
  parseSites,
  updateNetworkFirewall,
} from "../api/network-firewall";
import { isSettingsRouteAbsent } from "../api/settings-route-absent";
import { BrowserBlockingRows } from "./browser-blocking-rows";
import { SettingsSection } from "./settings-section";

type SiteList = "allowed" | "blocked";
const lists = ["allowed", "blocked"] as const;

export function NetworkFirewallSection() {
  const t = useT();
  const id = useId();
  const [saved, setSaved] = useState<NetworkFirewall | null>(null);
  const [draft, setDraft] = useState<Partial<Record<SiteList, string>>>({});
  const [connections, setConnections] = useState<NetworkConnection[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    let live = true;
    loadNetworkFirewall(t("settings.sandbox.network.loadError"))
      .then((stored) => {
        if (live) {
          setSaved(stored);
          setError(null);
        }
      })
      .catch((err) => {
        if (live && !isSettingsRouteAbsent(err)) setError(err.message ?? String(err));
      });
    void loadNetworkConnections().catch(() => []).then((rows) => {
      if (live) setConnections(rows.slice(0, 12));
    });
    return () => { live = false; };
  }, [t]);

  if (!saved && !error) return null;
  const mode = saved?.mode ?? "open";
  const strict = mode !== "open";
  const failed = t("settings.sandbox.network.saveError");
  const changed = (key: SiteList) => {
    const text = draft[key];
    if (text === undefined) return;
    const sites = parseSites(text);
    return sites.join("\n") === saved?.[`${key}Sites`].join("\n") ? undefined : sites;
  };
  const pendingAllowed = changed("allowed");
  const allowedSites = strict ? pendingAllowed : undefined;
  const blockedSites = changed("blocked");
  const unsaveable = saved === null || (!allowedSites && !blockedSites);
  const busy = saving || !saved;
  const run = async (request: Promise<NetworkFirewall>, keepDraft = false) => {
    setSaving(true);
    try {
      setSaved(await request);
      if (!keepDraft) setDraft(strict ? {} : { allowed: draft.allowed });
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };
  const save = () => run(updateNetworkFirewall({ allowedSites, blockedSites }, failed));
  const reached = connections
    .filter(({ verdict, host }) => verdict === "allowed" && !saved?.allowedSites.includes(host)
      && !saved?.blockedSites.some((site) => host === site || host.endsWith(`.${site}`)))
    .map(({ host }) => host);
  const disableMoves = busy || !!blockedSites || !!pendingAllowed;

  return (
    <SettingsSection title={t("settings.sandbox.network.title")}>
      <BrowserBlockingRows />
      <div className="mt-3 flex flex-col gap-3 text-xs text-muted-foreground">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="min-w-0 flex-[1_1_16rem]">
            <p className="text-sm font-medium text-foreground">{t("settings.sandbox.network.modeLabel")}</p>
            <p id={id} className="mt-0.5">{t(`settings.sandbox.network.modeDetails.${mode}`)}</p>
          </div>
          <fieldset aria-label={t("settings.sandbox.network.modeLabel")} aria-describedby={id}
            className="hub-tab-toggle inline-flex min-w-0 max-w-full items-stretch rounded-full">
            {NETWORK_MODES.map((option) => (
              <button
                key={option}
                type="button"
                aria-pressed={mode === option}
                disabled={busy}
                onClick={() => option !== mode && run(updateNetworkFirewall({ mode: option }, failed), true)}
                className="relative min-h-8 min-w-0 cursor-pointer rounded-full px-3 font-medium [overflow-wrap:anywhere] hover:text-foreground focus-visible:ring-1 focus-visible:ring-ring disabled:opacity-50 aria-pressed:text-foreground"
              >
                {mode === option && <SegmentedPill group={id} />}
                {t(`settings.sandbox.network.modes.${option}`)}
              </button>
            ))}
          </fieldset>
        </div>
        <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,15rem),1fr))] gap-3">
          {lists.map((key) => {
            if (!strict && key === "allowed") return null;
            const sites = saved?.[`${key}Sites`] ?? [];
            const hint = `${id}-${key}-hint`;
            const label = t(`settings.sandbox.network.${key}Label`);
            return (
              <div className="min-w-0" key={key}>
                <div className="mb-1.5 flex items-center gap-2">
                  <label htmlFor={id + key} className="text-sm font-medium text-foreground">{label}</label>
                  <span className="rounded-full bg-muted px-2 py-0.5 tabular-nums">
                    {draft[key] === undefined ? sites.length : parseSites(draft[key]).length}
                  </span>
                </div>
                <Textarea
                  id={id + key}
                  aria-describedby={hint}
                  fieldSizing="fixed"
                  value={draft[key] ?? sites.join("\n")}
                  disabled={busy}
                  spellCheck={false}
                  placeholder="example.com"
                  onChange={(e) => setDraft({ ...draft, [key]: e.target.value })}
                  className={cn("overflow-y-auto font-mono text-xs leading-5", strict ? "h-32" : "h-20")}
                />
                <p className="mt-1.5" id={hint}>{t(`settings.sandbox.network.${key}Description`)}</p>
              </div>
            );
          })}
        </div>
        <div className="flex items-center justify-end gap-4">
          {strict && saved && <p className="flex-1 leading-relaxed">{t(`settings.sandbox.network.${saved.level}`)}</p>}
          {error && <p role="alert" className="min-w-0 flex-1 break-words text-destructive">{error}</p>}
          <Button variant="outline" size="sm" disabled={saving || unsaveable} onClick={save}>
            {saving ? t("common.saving") : t("common.save")}
          </Button>
        </div>
        {saved && connections.length > 0 && (
          <div className="border-t border-border/60 pt-3">
            <p className="text-sm font-medium text-foreground">{t("settings.sandbox.network.recentLabel")}</p>
            <p>{t("settings.sandbox.network.recentDescription")}</p>
            <ul className="mt-2 space-y-1.5">
              {connections.map(({ host, verdict, sent }) => (
                <li key={host} className="flex flex-wrap items-center gap-2">
                  <span className="min-w-0 flex-1 truncate font-mono text-foreground" title={host}>{host}</span>
                  {verdict === "refused"
                    ? <span className="text-destructive">{t("settings.sandbox.network.recentRefused")}</span>
                    : t("settings.sandbox.network.recentSent", { size: formatBytes(sent) })}
                  {lists.map((key) => saved[`${key}Sites`].includes(host) ? null : (
                    <Button key={key} variant="outline" size="xs" disabled={disableMoves}
                      onClick={() => run(addNetworkSite(key, host, failed))}>
                      {t(key === "allowed" ? "settings.sandbox.network.recentAllow" : "settings.sandbox.network.recentBlock")}
                    </Button>
                  ))}
                </li>
              ))}
            </ul>
            {reached.length > 1 && (
              <Button className="mt-2" variant="outline" size="sm" disabled={disableMoves}
                onClick={() => run(updateNetworkFirewall({ allowedSites: [...saved.allowedSites, ...reached] }, failed))}>
                {t("settings.sandbox.network.recentAllowReached")}
              </Button>
            )}
          </div>
        )}
      </div>
    </SettingsSection>
  );
}
