// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  AUTH_SESSION_STORED_EVENT,
  AUTH_SESSION_CLEARED_EVENT,
  getAuthSessionEpoch,
} from "@/features/auth";
import { useT } from "@/i18n";
import { useEffect, useState } from "react";
import {
  loadRuntimeOptions,
  RUNTIME_PROFILES_CHANGED,
  runtimeChoicesForSelection,
  type RuntimeOption,
} from "@/features/settings/api/llama-runtime-profiles";

/** Add a model-local chooser without changing the global backend selector or policies. */
export function LlamaRuntimeChoice({
  value,
  onChange,
  rowClass,
  labelClass,
  disabled,
}: {
  value?: string;
  onChange: (id: string) => void;
  rowClass: string;
  labelClass: string;
  disabled?: boolean;
}) {
  const t = useT();
  const [options, setOptions] = useState<RuntimeOption[] | null>(null);
  const [error, setError] = useState(false);
  useEffect(() => {
    let active = true;
    let generation = 0;
    let epoch = getAuthSessionEpoch();
    const refresh = () => {
      const request = ++generation;
      const current = getAuthSessionEpoch();
      if (current !== epoch) {
        epoch = current;
        setOptions(null);
        setError(false);
      }
      void loadRuntimeOptions()
        .then((next) => {
          if (
            active &&
            request === generation &&
            getAuthSessionEpoch() === current
          ) {
            setOptions(next.options);
            setError(next.registryUnavailable);
          }
        })
        .catch(() => {
          if (
            active &&
            request === generation &&
            getAuthSessionEpoch() === current
          ) {
            setOptions(null);
            setError(true);
          }
        });
    };
    refresh();
    for (const event of [
      RUNTIME_PROFILES_CHANGED,
      AUTH_SESSION_STORED_EVENT,
      AUTH_SESSION_CLEARED_EVENT,
      "storage",
    ]) {
      window.addEventListener(event, refresh);
    }
    return () => {
      active = false;
      for (const event of [
        RUNTIME_PROFILES_CHANGED,
        AUTH_SESSION_STORED_EVENT,
        AUTH_SESSION_CLEARED_EVENT,
        "storage",
      ]) {
        window.removeEventListener(event, refresh);
      }
    };
  }, []);
  if (!options && (!value || value === "default")) {
    return null;
  }
  const selected = value ?? "default";
  const choices = runtimeChoicesForSelection(
    options ?? [
      {
        id: "default",
        label: "Default",
        availability: "default",
        kind: "default",
      },
    ],
    selected,
    t("settings.resources.llamaBackend.runtimes.unavailableChoice"),
  );
  const unavailable =
    choices.find((row) => row.id === selected)?.availability === "blocked";
  return (
    <div className="space-y-1" data-testid="model-llama-runtime-choice">
      <div className={rowClass}>
        <span
          className={labelClass}
          title={t(
            "settings.resources.llamaBackend.runtimes.choiceDescription",
          )}
        >
          {t("settings.resources.llamaBackend.runtimes.choice")}
        </span>
        <Select value={selected} onValueChange={onChange} disabled={disabled}>
          <SelectTrigger
            className="max-w-[55%] min-w-0"
            aria-label={t("settings.resources.llamaBackend.runtimes.choice")}
          >
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {choices.map((row) => (
              <SelectItem
                key={row.id}
                value={row.id}
                disabled={row.availability === "blocked"}
              >
                {row.label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>
      {unavailable || (error && selected !== "default") ? (
        <p role="alert" className="text-ui-11 text-destructive">
          {t("settings.resources.llamaBackend.runtimes.choiceUnavailable")}
        </p>
      ) : null}
    </div>
  );
}
