// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { toast } from "sonner";
import { translate } from "@/i18n";
import { useCallback, useEffect, useRef, useState } from "react";
import { getClawSettings, patchClawSettings } from "../api";
import { onClawEffect, refreshClawStatus } from "../store";
import type { ClawSettings, DeepPartial } from "../types";

export type SaveState = { state: "idle" | "saving" | "saved" | "error"; error?: string };

function merge<T>(base: T, patch: DeepPartial<T>): T {
  const out = { ...base } as Record<string, unknown>;
  for (const [key, value] of Object.entries(patch as Record<string, unknown>)) {
    const current = out[key];
    out[key] =
      value && typeof value === "object" && !Array.isArray(value) && current && typeof current === "object"
        ? merge(current, value as DeepPartial<typeof current>)
        : value;
  }
  return out as T;
}

/** claw.json as the window edits it: each change saved at once, and reloaded when it changes
 * elsewhere (a command, the claw itself, another tab). */
export function useClawSettings(): {
  settings: ClawSettings | null;
  loadError: string | null;
  save: (patch: DeepPartial<ClawSettings>) => Promise<boolean>;
  saveState: SaveState;
} {
  const [settings, setSettings] = useState<ClawSettings | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [saveState, setSaveState] = useState<SaveState>({ state: "idle" });
  const savedTimer = useRef<number | undefined>(undefined);
  const load = useCallback(() => {
    getClawSettings().then(
      (next) => {
        setSettings(next);
        setLoadError(null);
      },
      (error: unknown) => setLoadError(error instanceof Error ? error.message : String(error)),
    );
  }, []);
  useEffect(() => {
    load();
    return onClawEffect((effect) => {
      if (effect.kind === "settingsChanged" || effect.kind === "jobsChanged") load();
    });
  }, [load]);
  const save = useCallback(async (patch: DeepPartial<ClawSettings>) => {
    window.clearTimeout(savedTimer.current);
    setSaveState({ state: "saving" });
    setSettings((current) => (current ? merge(current, patch) : current));
    try {
      setSettings(await patchClawSettings(patch));
      setSaveState({ state: "saved" });
      savedTimer.current = window.setTimeout(() => setSaveState({ state: "idle" }), 1800);
      void refreshClawStatus();
      return true;
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      setSaveState({ state: "error", error: message });
      // Said where it is seen: the row that changed may be far below the pane's save line.
      toast.error(translate("claw.settings.saveFailed"), { description: message });
      load();
      return false;
    }
  }, [load]);
  return { settings, loadError, save, saveState };
}
