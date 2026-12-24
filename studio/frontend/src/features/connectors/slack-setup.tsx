// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { DisclosureSummary } from "@/components/context-summary";
import { HugeiconsIcon } from "@hugeicons/react";
import { Tick02Icon } from "@/lib/tick-icon";
import { ArrowUpRight01Icon } from "@hugeicons/core-free-icons";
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

export function SlackSetup({ groups, selected, onChange, personal, changed, callback }: {
  groups: NonNullable<ConnectorEntry["slack_scopes"]>;
  selected: SlackPermission[];
  onChange: (permissions: SlackPermission[]) => void;
  personal: boolean;
  changed: boolean;
  callback: string;
}) {
  const t = useT();
  const setup = slackAppSetup(callback, groups, selected);
  const temporary = new URL(callback).hostname.endsWith(".trycloudflare.com");
  return (
    <div className="flex flex-col gap-4" data-slack-setup="">
      <section className="flex flex-col gap-2">
        <h2 className="text-sm font-semibold">{t("settings.connectors.slackAccess")}</h2>
        <div className="divide-y divide-border/60 rounded-xl border border-border/80 px-4 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]">
          <div className="flex items-center justify-between gap-4 py-3 text-sm">
            {t("settings.connectors.slackPublic")}
            <HugeiconsIcon icon={Tick02Icon} aria-hidden className="me-2 size-4 shrink-0 text-muted-foreground" />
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
      {temporary && <p className="text-xs text-muted-foreground">{t("settings.connectors.temporaryRedirect", { provider: "Slack" })}</p>}
      <details className="text-xs text-muted-foreground" open={personal}>
        <DisclosureSummary className="w-fit font-medium text-muted-foreground">
          {t("settings.connectors.redirect")}
        </DisclosureSummary>
        <div className="mt-3 flex flex-col gap-3">
          <p>
            {t("settings.connectors.slackSettings")}{" "}
            {personal && (
              <button
                type="button"
                className="inline-flex items-center gap-1 font-medium underline"
                onClick={() => openExternalLink("https://api.slack.com/apps")}
              >
                Slack <HugeiconsIcon icon={ArrowUpRight01Icon} className="size-3" />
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
