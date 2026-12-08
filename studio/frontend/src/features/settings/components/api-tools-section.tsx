// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Switch } from "@/components/ui/switch";
import {
  type ApiToolsSettings,
  loadApiTools,
  updateApiTools,
} from "@/features/settings/api/api-tools";
import { type ReactElement, useEffect, useState } from "react";
import { SettingsRow } from "./settings-row";

/**
 * Whether requests that come in through an API key may use Unsloth's tools and MCP servers. Shown on
 * Settings > API and the API & Serving page; the chat in the app is not affected. Tools default to on,
 * MCP to off. Owner-only: a failed read (another account) shows nothing.
 */
export function ApiToolsRows(): ReactElement | null {
  const [settings, setSettings] = useState<ApiToolsSettings | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    loadApiTools().then(
      (loaded) => {
        if (!cancelled) {
          setSettings(loaded);
        }
      },
      () => undefined,
    );
    return () => {
      cancelled = true;
    };
  }, []);

  if (settings === null) {
    return null;
  }

  const change = async (next: {
    enableTools?: boolean;
    enableMcp?: boolean;
  }) => {
    setBusy(true);
    setError(null);
    try {
      setSettings(await updateApiTools(next));
    } catch (saveError) {
      setError(
        saveError instanceof Error
          ? saveError.message
          : "Failed to save the API tool settings",
      );
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <SettingsRow
        label="Enable tools"
        description="Let API requests use Unsloth's tools, such as web search and code execution. Chats in the app are not affected."
        below={
          error ? (
            <span role="alert" className="text-right text-xs text-destructive">
              {error}
            </span>
          ) : null
        }
      >
        <Switch
          checked={settings.enableTools}
          disabled={busy}
          onCheckedChange={(enableTools) => void change({ enableTools })}
          aria-label="Enable tools"
        />
      </SettingsRow>
      <SettingsRow
        label="Enable MCP"
        description="Let API requests use the tools of your enabled MCP servers."
      >
        <Switch
          checked={settings.enableMcp}
          disabled={busy}
          onCheckedChange={(enableMcp) => void change({ enableMcp })}
          aria-label="Enable MCP"
        />
      </SettingsRow>
    </>
  );
}
