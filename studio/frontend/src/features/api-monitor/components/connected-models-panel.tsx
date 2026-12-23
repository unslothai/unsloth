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
import { SettingsRow } from "@/features/settings/components/settings-row";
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

  function renderModels() {
    if (error) {
      return (
        <div
          role="alert"
          className="flex items-center gap-2 text-xs text-destructive"
        >
          {error}
          <Button size="sm" variant="outline" onClick={() => reload()}>
            Retry
          </Button>
        </div>
      );
    }
    if (!access) {
      return <p className="text-xs">Loading…</p>;
    }
    if (keys.length === 0 || ids.length === 0) {
      const needsKey = keys.length === 0;
      return (
        <Button
          size="sm"
          variant="outline"
          className="self-start"
          onClick={() =>
            useSettingsDialogStore
              .getState()
              .openDialog(needsKey ? "api-keys" : "connections")
          }
        >
          {needsKey ? "Create an API key" : "Connect a chat model"}
        </Button>
      );
    }
    if (!selected) {
      return null;
    }
    return (
      <>
        <p className="text-xs text-muted-foreground">
          Requests use your saved provider credentials and may incur charges.
        </p>
        {(ids.length > 8 || query) && (
          <Input
            aria-label="Filter connected models"
            placeholder="Find a model or connection"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        )}
        <div className="max-h-72 divide-y overflow-y-auto">
          {visible.map((id) => {
            const row = models[id];
            const label = row
              ? `${row.model} · ${row.connection}`
              : "Unavailable connection";
            return (
              <div
                key={id}
                className="flex min-h-10 min-w-0 items-center gap-3 py-1.5"
              >
                <span className="min-w-0 flex-1 break-words text-ui-13">
                  {row ? label : `${label} · ${id}`}
                </span>
                {row && enabled.has(id) && copyButton(id)}
                <Switch
                  aria-label={`Allow ${label} for ${selected.name}`}
                  checked={enabled.has(id)}
                  disabled={saving}
                  onCheckedChange={(next) => toggle(id, next)}
                />
              </div>
            );
          })}
          {visible.length === 0 && <p className="py-3 text-xs">No matches</p>}
        </div>
      </>
    );
  }

  return (
    <section
      id="connected-models"
      aria-label="Connected models"
      className="scroll-mt-16 px-6"
    >
      <SettingsRow
        label="Connected models"
        disclosure={{ open, onToggle: togglePanel }}
      >
        {!open && published.size > 0 && (
          <span className="text-xs text-muted-foreground">
            {published.size} shared
          </span>
        )}
        {open && keys.length > 0 && (
          <Select
            value={selected ? String(selected.id) : ""}
            disabled={saving}
            onValueChange={(id) => {
              setKeyId(id);
              setQuery("");
            }}
          >
            <SelectTrigger size="sm" aria-label="API key">
              {selected && (
                <span className="text-xs text-muted-foreground">API key</span>
              )}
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
      </SettingsRow>
      {open && (
        <div className="flex min-w-0 flex-col gap-2 pb-3">{renderModels()}</div>
      )}
    </section>
  );
}
