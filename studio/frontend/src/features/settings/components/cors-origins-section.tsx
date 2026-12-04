// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import {
  type CorsOriginsSettings,
  changeCorsOrigins,
  loadCorsOrigins,
  onCorsOriginsChanged,
} from "@/features/settings/api/cors-origins";
import { Cancel01Icon, Globe02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useCallback, useEffect, useState } from "react";
import { SettingsRow } from "./settings-row";

function OriginRow({
  origin,
  children,
}: {
  origin: string;
  children: React.ReactNode;
}) {
  return (
    <div className="flex items-center justify-between gap-3 py-2">
      <code className="min-w-0 truncate text-xs text-foreground">{origin}</code>
      {children}
    </div>
  );
}

export function CorsOriginsSection() {
  const [settings, setSettings] = useState<CorsOriginsSettings | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [draft, setDraft] = useState("");

  const refresh = useCallback(() => {
    loadCorsOrigins()
      .then((next) => {
        setSettings(next);
        setError(null);
      })
      .catch((cause: unknown) => {
        setError(
          cause instanceof Error
            ? cause.message
            : "Couldn't load allowed web origins.",
        );
      });
  }, []);

  useEffect(() => {
    refresh();
    const onVisible = () => {
      if (document.visibilityState === "visible") refresh();
    };
    window.addEventListener("focus", refresh);
    document.addEventListener("visibilitychange", onVisible);
    const stopListening = onCorsOriginsChanged(refresh);
    return () => {
      window.removeEventListener("focus", refresh);
      document.removeEventListener("visibilitychange", onVisible);
      stopListening();
    };
  }, [refresh]);

  const save = async (change: Parameters<typeof changeCorsOrigins>[0]) => {
    setSaving(true);
    setError(null);
    try {
      setSettings(await changeCorsOrigins(change));
      return true;
    } catch (cause: unknown) {
      setError(
        cause instanceof Error
          ? cause.message
          : "Couldn't update allowed web origins.",
      );
      return false;
    } finally {
      setSaving(false);
    }
  };

  if (settings === null) {
    return error ? (
      <p className="text-xs leading-snug text-destructive">{error}</p>
    ) : null;
  }
  if (!settings.restricted) return null;

  const allow = (origin: string) =>
    save((current) => ({
      origins: [...new Set([...current.origins, origin])],
      allowLoopback: current.allowLoopback,
    }));
  const submitDraft = async () => {
    const value = draft.trim();
    if (!value) return;
    if (settings.origins.includes(value)) {
      setDraft("");
      return;
    }
    if (await allow(value)) setDraft("");
  };

  return (
    <section
      data-settings-label="Browser access"
      className="overflow-hidden rounded-xl border border-border/70"
    >
      <div className="flex items-start justify-between gap-4 bg-muted/30 p-4">
        <div className="flex min-w-0 items-start gap-3">
          <div className="flex size-8 shrink-0 items-center justify-center icon-disc">
            <HugeiconsIcon
              icon={Globe02Icon}
              className="size-4 text-foreground"
            />
          </div>
          <div className="flex min-w-0 flex-col gap-0.5">
            <h2 className="settings-heading text-base font-semibold font-heading">
              Browser access (CORS)
            </h2>
            <p className="text-xs text-muted-foreground leading-relaxed">
              Let a web page on another address, such as one running on
              localhost, call Unsloth from the browser. Unsloth Desktop itself
              is always allowed. Command-line tools and servers don&apos;t need
              this.
            </p>
          </div>
        </div>
      </div>

      {error ? (
        <p className="border-t border-border/60 px-4 py-2.5 text-xs leading-snug text-destructive">
          {error}
        </p>
      ) : null}

      {settings.blocked.length > 0 ? (
        <div className="border-t border-border/60 bg-amber-500/5 px-4 py-3">
          <p className="text-sm font-medium text-foreground">
            Blocked just now
          </p>
          <p className="text-xs text-muted-foreground leading-relaxed">
            These pages tried to reach Unsloth and your browser was refused.
            Allow only the ones you recognise.
          </p>
          <div className="mt-1 divide-y divide-border/50">
            {settings.blocked.map(({ origin }) => (
              <OriginRow key={origin} origin={origin}>
                <Button
                  size="sm"
                  variant="dark"
                  disabled={saving}
                  onClick={() => void allow(origin)}
                >
                  Allow
                </Button>
              </OriginRow>
            ))}
          </div>
        </div>
      ) : null}

      <div className="border-t border-border/60 px-4 py-3">
        <p className="text-sm font-medium text-foreground">Allowed addresses</p>
        {settings.origins.length === 0 && settings.envOrigins.length === 0 ? (
          <p className="pt-0.5 text-xs text-muted-foreground leading-relaxed">
            None yet. If a web app says it can&apos;t connect, come back here
            and its address will be listed above to allow.
          </p>
        ) : (
          <div className="divide-y divide-border/50">
            {settings.envOrigins.map((origin) => (
              <OriginRow key={`env-${origin}`} origin={origin}>
                <Badge variant="secondary">Set by UNSLOTH_CORS_ORIGINS</Badge>
              </OriginRow>
            ))}
            {settings.origins.map((origin) => (
              <OriginRow key={origin} origin={origin}>
                <Button
                  size="icon-xs"
                  variant="ghost"
                  disabled={saving}
                  aria-label={`Remove ${origin}`}
                  onClick={() =>
                    void save((current) => ({
                      origins: current.origins.filter(
                        (item) => item !== origin,
                      ),
                      allowLoopback: current.allowLoopback,
                    }))
                  }
                >
                  <HugeiconsIcon icon={Cancel01Icon} />
                </Button>
              </OriginRow>
            ))}
          </div>
        )}
        <form
          className="flex items-center gap-2 pt-2"
          onSubmit={(event) => {
            event.preventDefault();
            void submitDraft();
          }}
        >
          <Input
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            placeholder="http://localhost:3000"
            aria-label="Web address to allow"
            autoCapitalize="none"
            autoCorrect="off"
            spellCheck={false}
            disabled={saving}
          />
          <Button
            type="submit"
            size="sm"
            variant="dark"
            disabled={saving || draft.trim() === ""}
          >
            Add
          </Button>
        </form>
      </div>

      <div className="border-t border-border/60 px-4 py-1">
        <SettingsRow
          label="Any page on this computer"
          description={
            settings.envAllowLoopback
              ? "On for this launch (UNSLOTH_CORS_ALLOW_LOOPBACK)."
              : "Allow every page served from localhost, 127.0.0.1 or [::1], on any port. Handy for dev servers; any program on this computer can serve such a page."
          }
        >
          <Switch
            checked={settings.allowLoopback || settings.envAllowLoopback}
            disabled={saving || settings.envAllowLoopback}
            onCheckedChange={(on) =>
              void save((current) => ({
                origins: current.origins,
                allowLoopback: on,
              }))
            }
            aria-label="Any page on this computer"
          />
        </SettingsRow>
      </div>
    </section>
  );
}
