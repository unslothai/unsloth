// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { sitesToAsk } from "@/features/chat/api/chat-api";
import { type SiteChoice, suggestedHosts } from "@/features/chat/utils/typed-sites";
import { useT } from "@/i18n";
import { type RefObject, useEffect, useReducer, useRef, useState } from "react";

const TYPING_PAUSE_MS = 250;

export function SiteChoices({ text, choice }: { text: string; choice: RefObject<SiteChoice> }) {
  const t = useT();
  const [sites, setSites] = useState<string[]>([]);
  const [, redraw] = useReducer((n: number) => n + 1, 0);
  const asked = useRef("");

  useEffect(() => {
    let live = true;
    const timer = setTimeout(async () => {
      const hosts = suggestedHosts(text);
      if (hosts.join() === asked.current) return;
      const found = hosts.length > 0 ? await sitesToAsk(hosts).catch(() => null) : [];
      if (!live) return;
      asked.current = found ? hosts.join() : "";
      setSites(found ?? []);
    }, TYPING_PAUSE_MS);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [text]);

  if (sites.length === 0 || !text.trim()) return null;
  const picked = choice.current.sites;
  return (
    <div role="group" aria-label={t("networkRequest.pickSites")} className="flex flex-wrap items-center gap-1 px-3 pt-2 text-xs text-muted-foreground">
      <span aria-hidden>{t("networkRequest.pickSites")}</span>
      {sites.map((site) => {
        const active = picked.includes(site);
        return (
          <button
            key={site}
            type="button"
            aria-pressed={active}
            className="max-w-full truncate rounded-full border px-2 py-1 focus-visible:ring-1 focus-visible:ring-ring aria-pressed:bg-primary aria-pressed:text-primary-foreground"
            onClick={() => {
              choice.current = {
                ...choice.current,
                sites: active ? picked.filter((other) => other !== site) : [...picked, site],
              };
              redraw();
            }}
          >
            {site}
          </button>
        );
      })}
    </div>
  );
}
