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
import { Switch } from "@/components/ui/switch";
import { authFetch } from "@/features/auth";
import { useSettingsDialogStore } from "@/features/settings";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { useLocation, useNavigate } from "@tanstack/react-router";
import { type ReactNode, useCallback, useEffect, useState } from "react";

import { type ConnectionAccess, connectedModelRows } from "../connected-models";

async function connectionAccess(
  change?: { key_id: number; model: string; enabled: boolean },
  signal?: AbortSignal,
): Promise<ConnectionAccess> {
  const response = await authFetch("/api/settings/connection-models", {
    signal,
    ...(change && {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(change),
    }),
  });
  if (!response.ok) {
    throw new Error(
      await readFastApiError(response, "Could not update connected models."),
    );
  }
  return response.json();
}

export function ConnectedModelsPanel({
  copyButton,
}: {
  copyButton: (model: string) => ReactNode;
}) {
  const navigate = useNavigate();
  const open = useLocation({
    select: (s) => s.hash === "connected-models",
  });
  const dialogOpen = useSettingsDialogStore((s) => s.open);
  function togglePanel() {
    return navigate({
      to: "/api-monitor",
      hash: open ? "" : "connected-models",
      replace: true,
      resetScroll: false,
      hashScrollIntoView: false,
    });
  }
  const [access, setAccess] = useState<ConnectionAccess>();
  const [keyId, setKeyId] = useState("");
  const [query, setQuery] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const reload = useCallback((signal?: AbortSignal) => {
    return connectionAccess(undefined, signal).then(
      (data) => {
        if (!signal?.aborted) {
          setAccess(data);
          setError("");
        }
      },
      () => {
        if (!signal?.aborted) {
          setAccess(undefined);
          setError("Could not load connected models.");
        }
      },
    );
  }, []);

  // Returning from Settings may add or revoke a key or change the provider list.
  useEffect(() => {
    if (dialogOpen) {
      return;
    }
    const controller = new AbortController();
    reload(controller.signal);
    return () => controller.abort();
  }, [dialogOpen, reload]);

  const { keys, selected, published, models, ids, visible, enabled } =
    connectedModelRows(access, keyId, query, open);

  async function toggle(model: string, enabled: boolean) {
    if (!selected || saving) {
      return;
    }
    setSaving(true);
    setError("");
    try {
      setAccess(
        await connectionAccess({ key_id: selected.id, model, enabled }),
      );
    } catch (cause) {
      setError(
        cause instanceof Error
          ? cause.message
          : "Could not change model access.",
      );
    } finally {
      setSaving(false);
    }
  }

  return (
    <section
      id="connected-models"
      aria-label="Connected models"
      className="scroll-mt-16 px-5 py-3"
    >
      <div className="flex items-center justify-between gap-3">
        <button
          type="button"
          className="flex min-w-0 flex-1 items-center gap-2 text-left text-sm font-medium"
          aria-expanded={open}
          onClick={togglePanel}
        >
          Connected models
          {access && published.size > 0 && (
            <span className="text-xs text-muted-foreground">
              {published.size} shared
            </span>
          )}
        </button>
        <Button type="button" variant="outline" size="sm" onClick={togglePanel}>
          {open ? "Done" : "Manage"}
        </Button>
      </div>
      {open && (
        <div className="mt-3 flex min-w-0 flex-col gap-3 pb-1">
          <p className="text-xs leading-relaxed text-muted-foreground">
            Allow an API key to use selected chat models. Requests go to the
            provider with your saved credentials and may incur charges. Changes
            take effect immediately.
          </p>
          {error && (
            <div
              role="alert"
              className="flex items-center gap-2 text-xs text-destructive"
            >
              {error}
              <Button size="sm" variant="outline" onClick={() => reload()}>
                Retry
              </Button>
            </div>
          )}
          {!(access || error) && <p className="text-xs">Loading…</p>}
          {access && (
            <>
              <div className="flex flex-wrap items-center gap-2">
                {keys.length > 0 && (
                  <Select
                    value={selected ? String(selected.id) : ""}
                    disabled={saving}
                    onValueChange={(id) => {
                      setKeyId(id);
                      setQuery("");
                    }}
                  >
                    <SelectTrigger
                      size="sm"
                      className="max-w-full"
                      aria-label="API key"
                    >
                      <SelectValue placeholder="Choose an API key" />
                    </SelectTrigger>
                    <SelectContent>
                      {keys.map((key) => (
                        <SelectItem key={key.id} value={String(key.id)}>
                          {key.name} · {key.key_prefix}…
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                )}
                <Button
                  size="sm"
                  variant="ghost"
                  disabled={saving}
                  onClick={() =>
                    useSettingsDialogStore.getState().openDialog("api-keys")
                  }
                >
                  {keys.length > 0 ? "Manage keys" : "Create an API key"}
                </Button>
                <Button
                  size="sm"
                  variant="ghost"
                  disabled={saving}
                  onClick={() =>
                    useSettingsDialogStore.getState().openDialog("connections")
                  }
                >
                  Manage connections
                </Button>
              </div>
              {ids.length === 0 && (
                <p className="text-xs text-muted-foreground">
                  Enable a chat model in Settings → Connections. Subscription
                  sign-ins and decision models are excluded.
                </p>
              )}
              {selected && ids.length > 0 && (
                <>
                  {(ids.length > 8 || query) && (
                    <Input
                      aria-label="Filter connected models"
                      placeholder="Find a model or connection"
                      value={query}
                      onChange={(e) => setQuery(e.target.value)}
                    />
                  )}
                  <div className="max-h-72 divide-y overflow-y-auto rounded-xl border px-4">
                    {visible.map((id) => {
                      const row = models[id];
                      const label = row
                        ? `${row.model} · ${row.connection}`
                        : "Unavailable connection";
                      return (
                        <div
                          key={id}
                          className="flex min-w-0 items-center gap-3 py-2"
                        >
                          <div className="min-w-0 flex-1">
                            <p className="break-words text-ui-13">{label}</p>
                            {enabled.has(id) && (
                              <div className="flex items-center gap-1">
                                <code
                                  className="truncate text-ui-11 text-muted-foreground"
                                  title={id}
                                >
                                  {id}
                                </code>
                                {row && copyButton(id)}
                              </div>
                            )}
                          </div>
                          <Switch
                            aria-label={`Allow ${label} for ${selected.name}`}
                            checked={enabled.has(id)}
                            disabled={saving}
                            onCheckedChange={(next) => toggle(id, next)}
                          />
                        </div>
                      );
                    })}
                    {visible.length === 0 && (
                      <p className="py-3 text-xs">No matches</p>
                    )}
                  </div>
                  <p className="text-xs text-muted-foreground">
                    Copy an enabled model ID into your client or refresh its
                    model list at /v1/models.
                  </p>
                </>
              )}
            </>
          )}
        </div>
      )}
    </section>
  );
}
