// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import "@/i18n/en/surfaces";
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
import { useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import {
  AlertDialog, AlertDialogAction, AlertDialogCancel, AlertDialogContent,
  AlertDialogDescription, AlertDialogFooter, AlertDialogHeader, AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import {
  loadRuntimeOptions,
  loadRuntimeDevices,
  selectedRuntimePinForInventory,
  type RuntimeDeviceInventory,
  RUNTIME_PROFILES_CHANGED,
  runtimeChoicesForSelection,
  runtimeSwitchNeedsGpuReset,
  type RuntimeOption,
} from "@/features/settings/api/llama-runtime-profiles";

/** Add a model-local chooser without changing the global backend selector or policies. */
export function LlamaRuntimeChoice({
  value,
  gpuIds,
  tensorSplit,
  onChange,
  rowClass,
  labelClass,
  disabled,
}: {
  value?: string;
  gpuIds?: number[] | null;
  tensorSplit?: number[] | null;
  onChange: (id: string, resetGpuPin: boolean) => void;
  rowClass: string;
  labelClass: string;
  disabled?: boolean;
}) {
  const t = useT();
  const [options, setOptions] = useState<RuntimeOption[] | null>(null);
  const [error, setError] = useState(false);
  const [pendingSwitch, setPendingSwitch] = useState<{
    id: string; previous: string; pin: string; epoch: number;
  } | null>(null);
  // Omission preserves the server choice; it is not confirmation of Default.
  const selected = value ?? "";
  const pin = JSON.stringify([gpuIds ?? null, tensorSplit ?? null]);
  useEffect(() => { setPendingSwitch(null); }, [selected, pin, disabled]);
  useEffect(() => {
    let active = true;
    let generation = 0;
    let epoch = getAuthSessionEpoch();
    const refresh = () => {
      setPendingSwitch(null);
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
  if (!options && value === "default") {
    return null;
  }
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
  const selectable = (id: string) => choices.some((row) => row.id === id && row.availability !== "blocked");
  const awaitingConfirmation = pendingSwitch !== null &&
    pendingSwitch.previous === selected && pendingSwitch.pin === pin &&
    pendingSwitch.epoch === getAuthSessionEpoch() && selectable(pendingSwitch.id) && !disabled;
  const select = (id: string) => {
    if (id === selected || !selectable(id) || disabled) return;
    if (runtimeSwitchNeedsGpuReset(selected, id, gpuIds, tensorSplit)) {
      setPendingSwitch({id, previous: selected, pin, epoch: getAuthSessionEpoch()});
    } else {
      onChange(id, false);
    }
  };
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
        <Select value={selected} onValueChange={select} disabled={disabled}>
          <SelectTrigger
            className="max-w-[55%] min-w-0"
            aria-label={t("settings.resources.llamaBackend.runtimes.choice")}
          >
            <SelectValue placeholder={t("settings.resources.llamaBackend.runtimes.unspecifiedChoice")} />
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
      {unavailable || (error && selected !== "" && selected !== "default") ? (
        <p role="alert" className="text-ui-11 text-destructive">
          {t("settings.resources.llamaBackend.runtimes.choiceUnavailable")}
        </p>
      ) : null}
      <AlertDialog open={awaitingConfirmation} onOpenChange={(open) => { if (!open) setPendingSwitch(null); }}>
        <AlertDialogContent size="sm">
          <AlertDialogHeader>
            <AlertDialogTitle>{t("settings.resources.llamaBackend.runtimes.switchGpuTitle")}</AlertDialogTitle>
            <AlertDialogDescription>{t("settings.resources.llamaBackend.runtimes.switchGpuDescription")}</AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>{t("common.cancel")}</AlertDialogCancel>
            <AlertDialogAction onClick={() => {
              if (awaitingConfirmation && pendingSwitch && pendingSwitch.epoch === getAuthSessionEpoch()) {
                onChange(pendingSwitch.id, true);
              }
              setPendingSwitch(null);
            }}>{t("settings.resources.llamaBackend.runtimes.switchGpuAction")}</AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
}

/** No stock GPU list: explicit checks use the selected executable's ordinals. */
export function NamedRuntimeGpuChoice({
  runtimeId, ids, kind, onChange,
}: {
  runtimeId: string;
  ids?: number[] | null;
  kind?: string | null;
  onChange: (ids: number[] | null) => void;
}) {
  const t = useT();
  const [inventory, setInventory] = useState<RuntimeDeviceInventory | null>(null);
  const [pending, setPending] = useState(false);
  const [failed, setFailed] = useState(false);
  const generation = useRef(0);
  useEffect(() => {
    const invalidate = () => {
      generation.current += 1;
      setInventory(null);
      setPending(false);
      setFailed(false);
    };
    invalidate();
    for (const event of [RUNTIME_PROFILES_CHANGED, AUTH_SESSION_STORED_EVENT, AUTH_SESSION_CLEARED_EVENT]) {
      window.addEventListener(event, invalidate);
    }
    return () => {
      generation.current += 1;
      for (const event of [RUNTIME_PROFILES_CHANGED, AUTH_SESSION_STORED_EVENT, AUTH_SESSION_CLEARED_EVENT]) {
        window.removeEventListener(event, invalidate);
      }
    };
  }, [runtimeId]);
  const check = async () => {
    const request = ++generation.current;
    const epoch = getAuthSessionEpoch();
    const current = () => generation.current === request && epoch === getAuthSessionEpoch();
    setPending(true);
    setInventory(null);
    setFailed(false);
    try {
      const next = await loadRuntimeDevices(runtimeId);
      if (current()) setInventory(next);
    } catch {
      if (current()) setFailed(true);
    } finally {
      if (current()) setPending(false);
    }
  };
  const currentInventory = inventory?.id === runtimeId ? inventory : null;
  const verifiedPin = selectedRuntimePinForInventory(currentInventory, ids, kind);
  const selected = verifiedPin ?? [];
  return (
    <div className="space-y-2" data-testid="named-runtime-gpu-choice">
      <div className="flex items-center justify-between gap-2">
        <span className="text-ui-12 font-medium">{t("modelConfigPage.gpus.label")}</span>
        <Button variant="outline" size="sm" disabled={pending} onClick={() => void check()}>
          {t(pending ? "settings.resources.llamaBackend.runtimes.checkingDevices" : "settings.resources.llamaBackend.runtimes.checkDevices")}
        </Button>
      </div>
      <p className="text-ui-11 text-muted-foreground">
        {t("settings.resources.llamaBackend.runtimes.deviceMappingHint")}
      </p>
      {ids?.length ? (
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-ui-11 text-muted-foreground">
            {t("settings.resources.llamaBackend.runtimes.savedGpuPin", {ids: ids.join(", ")})}
          </span>
          <Button variant="ghost" size="sm" onClick={() => onChange(null)}>
            {t("settings.resources.llamaBackend.runtimes.useAutomaticDevices")}
          </Button>
        </div>
      ) : null}
      {ids?.length && !verifiedPin ? (
        <p role="status" className="text-ui-11 text-muted-foreground">{t("settings.resources.llamaBackend.runtimes.unverifiedGpuPin")}</p>
      ) : null}
      {failed || currentInventory?.availability === "probe_unavailable" ? (
        <p role="alert" className="text-ui-11 text-destructive">{t("settings.resources.llamaBackend.runtimes.deviceCheckFailed")}</p>
      ) : currentInventory?.availability === "mapping_unverified" ? (
        <p role="status" className="text-ui-11 text-muted-foreground">{t("settings.resources.llamaBackend.runtimes.physicalMappingUnavailable")}</p>
      ) : currentInventory?.availability === "verified" ? (
        <div className="space-y-1.5">
          {currentInventory.ordinals.length === 0 ? <p className="text-ui-11 text-muted-foreground">{t("settings.resources.llamaBackend.runtimes.noDevices")}</p> : null}
          {currentInventory.ordinals.map((ordinal) => {
            const checked = selected.includes(ordinal);
            const label = `Vulkan${ordinal}`;
            return (
              <div key={ordinal} className="flex items-center justify-between gap-2 rounded-md border border-border px-2 py-1.5">
                <span className="text-ui-12">{label}</span>
                <Switch aria-label={label} checked={checked} disabled={checked && selected.length === 1}
                  onCheckedChange={(enabled) => onChange(enabled ? [...selected, ordinal] : selected.filter((id) => id !== ordinal))} />
              </div>
            );
          })}
        </div>
      ) : null}
    </div>
  );
}
