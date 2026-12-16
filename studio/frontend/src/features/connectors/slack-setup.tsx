// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ArrowUpRightIcon, CheckIcon } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import { useT } from "@/i18n";
import { openExternalLink } from "@/lib/open-link";
import type { SlackPermission } from "../chat/api/mcp-servers-api";
import type { ConnectorEntry } from "./api";
import { CopyField, FieldRow } from "./connector-layout";
import { slackAppSetup } from "./connector-model";

const options = [
  ["private", "settings.connectors.slackPrivate"],
  ["messages", "settings.connectors.slackMessages"],
  ["send", "settings.connectors.slackSend"],
  ["upload", "settings.connectors.slackUpload"],
] as const;

export function SlackSetup({ groups, selected, onChange, personal, editing, changed, callback }: {
  groups: NonNullable<ConnectorEntry["slack_scopes"]>;
  selected: SlackPermission[];
  onChange: (permissions: SlackPermission[]) => void;
  personal: boolean;
  editing: boolean;
  changed: boolean;
  callback: string;
}) {
  const t = useT();
  const setup = slackAppSetup(callback, groups, selected);
  const temporary = new URL(callback).hostname.endsWith(".trycloudflare.com");
  return (
    <div className="flex flex-col gap-4" data-slack-setup="">
      {!personal && <p className="text-sm text-muted-foreground">{t("settings.connectors.slackManaged")}</p>}
      <section className="flex flex-col gap-2">
        <h2 className="text-sm font-semibold">{t("settings.connectors.slackAccess")}</h2>
        <div className="divide-y divide-border/60 rounded-2xl border border-border/80 px-4">
          <div className="flex items-center justify-between gap-4 py-3 text-sm">
            {t("settings.connectors.slackPublic")}
            <CheckIcon aria-hidden className="me-2 size-4 shrink-0 text-muted-foreground" />
          </div>
          {options.map(([key, label]) => (
            <label key={key} className="flex cursor-pointer items-center justify-between gap-4 py-3 text-sm" htmlFor={`slack-${key}`}>
              {t(label)}
              <Switch
                id={`slack-${key}`}
                aria-label={t(label)}
                checked={selected.includes(key)}
                onCheckedChange={(enabled) => onChange(enabled ? [...selected, key] : selected.filter((item) => item !== key))}
              />
            </label>
          ))}
        </div>
        {changed && <p className="text-xs text-amber-700 dark:text-amber-400">{t("settings.connectors.slackChange")}</p>}
      </section>
      {personal && !editing && (
        <div className="flex flex-col items-start gap-2">
          <Button type="button" size="sm" variant="outline" onClick={() => openExternalLink(setup.url)}>
            {t("settings.connectors.slackCreate")}
            <ArrowUpRightIcon className="size-4" />
          </Button>
          <p className="text-sm leading-relaxed text-muted-foreground">{t("settings.connectors.slackSetup")}</p>
        </div>
      )}
      {temporary && <p className="text-xs text-muted-foreground">{t("settings.connectors.slackTunnel")}</p>}
      <details className="text-xs text-muted-foreground" open={editing && personal}>
        <summary className="cursor-pointer font-medium">
          {personal && !editing ? t("settings.connectors.slackExisting") : t("settings.connectors.redirect")}
        </summary>
        <div className="mt-3 flex flex-col gap-3">
          <p>
            {t("settings.connectors.slackSettings")}{" "}
            {personal && (
              <button
                type="button"
                className="inline-flex items-center gap-1 font-medium underline"
                onClick={() => openExternalLink("https://api.slack.com/apps")}
              >
                Slack <ArrowUpRightIcon className="size-3" />
              </button>
            )}
          </p>
          <FieldRow stacked id="slack-redirect" label={t("settings.connectors.redirect")}>
            <CopyField id="slack-redirect" value={callback} />
          </FieldRow>
          <code className="select-all text-xs leading-relaxed [overflow-wrap:anywhere]">{setup.scopes.join(", ")}</code>
        </div>
      </details>
    </div>
  );
}
