// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { refreshSession } from "@/features/auth";
import { useLocale, useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { type ReactElement, useCallback, useEffect, useState } from "react";
import { settingsRequest } from "../api/request";
import { timeAgo } from "../lib/time-ago";
import { SettingsRow } from "./settings-row";

type SignedInDevice = {
  id: string;
  desktop: boolean;
  browser: string | null;
  system: string | null;
  last_used_at: string | null;
  current: boolean;
};

export function SignedInDevicesRow(): ReactElement {
  const t = useT();
  const locale = useLocale();
  const [open, setOpen] = useState(false);
  const [devices, setDevices] = useState<SignedInDevice[] | null>(null);
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    const list = () =>
      settingsRequest<{ sessions: SignedInDevice[] }>(
        "/api/auth/sessions",
        t("settings.general.devices.loadError"),
      );
    let { sessions } = await list();
    if (sessions.length && !sessions.some((d) => d.current) && await refreshSession()) {
      ({ sessions } = await list());
    }
    setDevices(sessions.sort((a, b) => Number(b.current) - Number(a.current)));
  }, [t]);

  useEffect(() => {
    if (!open) return;
    load().catch((error: unknown) => {
      setOpen(false);
      toast.error(t("settings.general.devices.loadError"), {
        description: error instanceof Error ? error.message : undefined,
      });
    });
  }, [open, load, t]);

  const signOut = async (path: string, method: "DELETE" | "POST") => {
    setBusy(true);
    try {
      await settingsRequest(path, t("settings.general.devices.signOutError"), { method });
    } catch (error) {
      toast.error(t("settings.general.devices.signOutError"), {
        description: error instanceof Error ? error.message : undefined,
      });
    }
    await load().catch(() => undefined);
    setBusy(false);
  };

  const name = (device: SignedInDevice): string => {
    if (device.desktop) return t("settings.general.devices.desktopApp");
    if (device.browser && device.system) {
      return t("settings.general.devices.browserOn", {
        browser: device.browser,
        system: device.system,
      });
    }
    return device.browser ?? device.system ?? t("settings.general.devices.unknown");
  };

  const identified = devices?.some((device) => device.current);
  const others = devices?.filter((device) => !device.current && !device.desktop) ?? [];

  return (
    <>
      <SettingsRow
        label={t("settings.general.devices.label")}
        description={t("settings.general.devices.description")}
        disclosure={{ open, onToggle: () => setOpen((shown) => !shown) }}
      >
        {open && identified && others.length > 1 ? (
          <Button
            variant="outline"
            size="sm"
            disabled={busy}
            onClick={() => void signOut("/api/auth/sessions/sign-out-others", "POST")}
          >
            {t("settings.general.devices.signOutOthers")}
          </Button>
        ) : null}
      </SettingsRow>
      {open && devices ? (
        <ul className="mb-3 divide-y divide-border/60 rounded-xl border border-border/60">
          {devices.map((device) => (
            <li
              key={device.id}
              className="flex min-h-12 items-center justify-between gap-4 px-4 py-2"
            >
              <div className="flex min-w-0 flex-col">
                <span className="truncate text-sm text-foreground">{name(device)}</span>
                <span className="text-xs text-muted-foreground">
                  {device.current
                    ? t("settings.general.devices.current")
                    : device.last_used_at
                      ? t("settings.general.devices.lastUsed", {
                          when: timeAgo(device.last_used_at, locale),
                        })
                      : null}
                </span>
              </div>
              {!identified || device.current || device.desktop ? null : (
                <Button
                  variant="outline"
                  size="sm"
                  disabled={busy}
                  aria-label={`${t("settings.general.devices.signOut")}: ${name(device)}`}
                  onClick={() =>
                    void signOut(`/api/auth/sessions/${encodeURIComponent(device.id)}`, "DELETE")
                  }
                >
                  {t("settings.general.devices.signOut")}
                </Button>
              )}
            </li>
          ))}
        </ul>
      ) : null}
    </>
  );
}
