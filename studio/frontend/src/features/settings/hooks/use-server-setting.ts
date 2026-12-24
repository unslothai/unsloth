// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useEffectEvent, useRef, useState } from "react";

/** A string is the fallback for a cause without a message; a function picks the whole text. */
type ErrorText = string | ((cause: unknown) => string);

function errorText(cause: unknown, text: ErrorText): string {
  if (typeof text === "function") return text(cause);
  return cause instanceof Error ? cause.message : text;
}

interface ServerSettingOptions<T> {
  enabled?: boolean;
  /** Reads again when it changes. A language change alone never does. */
  reloadKey?: unknown;
  load: () => Promise<T | null>;
  loadError: ErrorText;
  saveError: ErrorText;
}

/**
 * One stored setting: read on mount, then replaced by the answer to each save.
 * Keep unsaved typing in the caller, apart from `settings`, so a read cannot replace it.
 */
export function useServerSetting<T>({
  enabled = true,
  reloadKey,
  load,
  loadError,
  saveError,
}: ServerSettingOptions<T>) {
  const [settings, setSettings] = useState<T | null>(null);
  const [readError, setReadError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const savedCount = useRef(0);
  const read = useEffectEvent(load);
  const failRead = useEffectEvent((cause: unknown) =>
    setReadError(errorText(cause, loadError)),
  );

  // biome-ignore lint/correctness/useExhaustiveDependencies: reloadKey only triggers the re-read
  useEffect(() => {
    if (!enabled) return;
    let cancelled = false;
    // A read that a save overtook may hold the older value.
    const startedAt = savedCount.current;
    const stale = () => cancelled || startedAt !== savedCount.current;
    void read()
      .then((loaded) => {
        if (stale()) return;
        setSettings(loaded);
        setReadError(null);
      })
      .catch((cause) => {
        if (!stale()) failRead(cause);
      });
    return () => {
      cancelled = true;
    };
  }, [enabled, reloadKey]);

  /** Resolves to the stored settings, or to undefined when the request failed and `error` says why. */
  const save = async (request: () => Promise<T>): Promise<T | undefined> => {
    setSaving(true);
    setReadError(null);
    setError(null);
    try {
      const saved = await request();
      savedCount.current += 1;
      setSettings(saved);
      return saved;
    } catch (cause) {
      setError(errorText(cause, saveError));
      return undefined;
    } finally {
      setSaving(false);
    }
  };

  return { settings, error: error ?? readError, setError, saving, save };
}
