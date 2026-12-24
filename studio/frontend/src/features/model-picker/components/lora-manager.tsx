// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useMemo, useState } from "react";
import { Button } from "@/components/ui/button";
import { InfoHint } from "@/components/ui/info-hint";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { usePlatformStore } from "@/config/env";
import { useChatRuntimeStore } from "@/features/chat";
import { useCachedLoraAdapters } from "@/features/hub";
import { useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import {
  attachedLoraAdapters,
  downloadedLoraRows,
  loraAdapterChoices,
  loraAdapterLabel,
  loraAdapterPathPlaceholder,
  loraArgsSignature,
  loraScaleSupported,
  splitLoraChoicesByBase,
  withLoraCollection,
} from "../model-config/lora-adapter-args";
import {
  type ShelvedLora,
  loadLoraShelf,
  loraCollection,
  pruneRemovedLoras,
  saveLoraShelf,
} from "../model-config/lora-shelf";
import type { PerModelConfig } from "../model-config/per-model-config";

const ROW_CLASS = "config-row flex min-h-8 items-center justify-between gap-3";
const LABEL_CLASS_WRAP =
  "min-w-0 text-ui-13 font-medium leading-[1.25] tracking-nav text-foreground";
const SELECT_TRIGGER_CLASS =
  "panel-select-trigger grid h-8! min-w-0 grid-cols-[minmax(0,1fr)_auto] items-center gap-2 w-auto max-w-full shrink-0 [&_[data-slot=select-value]]:min-w-0 [&_[data-slot=select-value]]:truncate [&>svg]:shrink-0";

// A Select value no adapter path can equal.
const OTHER_LORA_PATH = "__other_lora_path__";
const MAX_SCALE = 2;

/** True when the adapters the panel asks for differ from the ones the running model loaded. */
export function loraReloadPending(
  isActiveModel: boolean,
  draftArgs: readonly string[] | null | undefined,
  loadedArgs: readonly string[] | null | undefined,
): boolean {
  return isActiveModel && loraArgsSignature(draftArgs) !== loraArgsSignature(loadedArgs);
}

function clampScale(value: number): number {
  return Math.round(Math.min(MAX_SCALE, Math.max(0, value)) * 100) / 100;
}

function ScaleInput({
  value,
  disabled,
  title,
  label,
  onCommit,
}: {
  value: number;
  disabled: boolean;
  title?: string;
  label: string;
  onCommit: (value: number) => void;
}) {
  const [draft, setDraft] = useState(String(value));
  useEffect(() => setDraft(String(value)), [value]);
  const commit = () => {
    const parsed = Number(draft);
    if (draft.trim() === "" || !Number.isFinite(parsed)) {
      setDraft(String(value));
      return;
    }
    const next = clampScale(parsed);
    setDraft(String(next));
    if (next !== value) {
      onCommit(next);
    }
  };
  return (
    <input
      type="number"
      inputMode="decimal"
      min={0}
      max={MAX_SCALE}
      step={0.05}
      value={draft}
      disabled={disabled}
      title={title}
      aria-label={label}
      onChange={(event) => setDraft(event.target.value)}
      onBlur={commit}
      onKeyDown={(event) => {
        if (event.key === "Enter") {
          event.preventDefault();
          commit();
        }
      }}
      className="panel-field h-7 w-[calc(52px*var(--ui-space-scale,1))] shrink-0 text-ui-12 tabular-nums disabled:opacity-50"
    />
  );
}

/** Edits the same extra args the load sends, so reload and saved settings follow. */
export function LoraManager({
  config,
  update,
  modelKey,
  reloadPending = false,
  loadedArgs = null,
}: {
  config: PerModelConfig;
  update: (patch: Partial<PerModelConfig>) => void;
  modelKey: string;
  reloadPending?: boolean;
  loadedArgs?: readonly string[] | null;
}) {
  const t = useT();
  const loras = useChatRuntimeStore((s) => s.loras);
  const deviceType = usePlatformStore((s) => s.deviceType);
  const downloaded = useCachedLoraAdapters();
  const choices = useMemo(
    () => loraAdapterChoices([...loras, ...downloadedLoraRows(downloaded)]),
    [loras, downloaded],
  );
  const attached = attachedLoraAdapters(config.llamaExtraArgs);
  const [shelf, setShelf] = useState<ShelvedLora[]>(() => loadLoraShelf(modelKey));
  useEffect(() => setShelf(loadLoraShelf(modelKey)), [modelKey]);
  const collection = loraCollection(shelf, attached);
  // The draft is re-seeded from the loaded config on mount, so put the saved switches back on it.
  const reconciled = withLoraCollection(config.llamaExtraArgs, collection);
  const drifted =
    shelf.length > 0 &&
    loraArgsSignature(reconciled) !== loraArgsSignature(config.llamaExtraArgs);
  useEffect(() => {
    if (drifted) {
      update({ llamaExtraArgs: reconciled });
    }
    // biome-ignore lint/correctness/useExhaustiveDependencies: drifted settles once reconciled lands
  }, [drifted]);
  const visible = collection.filter((e) => !e.removed);
  const inCollection = new Set(visible.map((e) => e.path));
  const loadedKey = (loadedArgs ?? []).join("\u0000");
  useEffect(() => {
    const pruned = pruneRemovedLoras(shelf, attached, attachedLoraAdapters(loadedArgs));
    if (pruned.length !== shelf.length) {
      setShelf(pruned);
      saveLoraShelf(modelKey, pruned);
    }
    // biome-ignore lint/correctness/useExhaustiveDependencies: keyed on the loaded args' contents
  }, [loadedKey, modelKey]);
  const { matching, other } = splitLoraChoicesByBase(
    choices.filter((c) => !inCollection.has(c.path)),
    modelKey,
  );
  const available = matching.length + other.length;
  const enabledCount = visible.filter((e) => e.enabled).length;

  const [pathDraft, setPathDraft] = useState("");
  const [pickEpoch, setPickEpoch] = useState(0);
  // The dropdown's "Other path to LoRA" swaps it for the path field.
  const [otherOpen, setOtherOpen] = useState(false);
  const pathMode = available === 0 || otherOpen;
  const pathPlaceholder = choices.length > 0
    ? t("modelConfigPage.lora.otherPath")
    : t("modelConfigPage.lora.path");

  const commit = (entries: ShelvedLora[]) => {
    setShelf(entries);
    saveLoraShelf(modelKey, entries);
    update({ llamaExtraArgs: withLoraCollection(config.llamaExtraArgs, entries) });
  };
  const patchEntry = (path: string, patch: Partial<ShelvedLora>) =>
    commit(collection.map((e) => (e.path === path ? { ...e, ...patch } : e)));

  const attach = (path: string) => {
    const trimmed = path.trim();
    if (!trimmed) {
      return;
    }
    if (collection.some((e) => e.path === trimmed)) {
      patchEntry(trimmed, { enabled: true, removed: false });
    } else {
      commit([...collection, { path: trimmed, scale: 1, enabled: true }]);
    }
  };
  const attachDraft = () => {
    attach(pathDraft);
    setPathDraft("");
    setOtherOpen(false);
  };
    // A marker, not a delete: the running model's copy would otherwise be adopted back on remount.
  const remove = (path: string) => patchEntry(path, { enabled: false, removed: true });

  const choiceItems = (list: typeof matching) =>
    list.map((choice) => (
      <SelectItem key={choice.path} value={choice.path} title={choice.path}>
        {choice.label}
      </SelectItem>
    ));

  return (
    <div className="space-y-2" data-lora-adapter-row="">
      <div className={`${ROW_CLASS} gap-2`}>
        <div className="flex min-w-0 items-center gap-1.5">
          <span className={LABEL_CLASS_WRAP}>{t("modelConfigPage.lora.label")}</span>
          <InfoHint>{t("modelConfigPage.lora.hint")}</InfoHint>
        </div>
        <div className={`flex items-center justify-end gap-2 ${pathMode ? "min-w-0 flex-1" : "shrink-0"}`}>
          {pathMode ? (
            <>
              <input
                type="text"
                value={pathDraft}
                spellCheck={false}
                // The dropdown's last entry opens this field, so a focus here is always a request to type.
                autoFocus={otherOpen}
                placeholder={pathPlaceholder}
                title={loraAdapterPathPlaceholder(deviceType)}
                aria-label={t("modelConfigPage.lora.pathAria")}
                onChange={(event) => setPathDraft(event.target.value)}
                // A download listed while this field is in use must not swap it for the dropdown.
                onFocus={() => setOtherOpen(true)}
                onBlur={() => {
                  if (!pathDraft.trim()) {
                    setOtherOpen(false);
                  }
                }}
                onKeyDown={(event) => {
                  if (event.key === "Enter") {
                    event.preventDefault();
                    attachDraft();
                  } else if (event.key === "Escape" && available > 0) {
                    event.preventDefault();
                    setPathDraft("");
                    setOtherOpen(false);
                  }
                }}
                className="panel-field h-8 min-w-0 flex-1 truncate"
              />
              {pathDraft.trim() ? (
                <Button type="button" variant="secondary" size="sm" onClick={attachDraft}>
                  {t("modelConfigPage.lora.attach")}
                </Button>
              ) : null}
            </>
          ) : (
            <Select
              key={pickEpoch}
              onValueChange={(value) => {
                if (value === OTHER_LORA_PATH) {
                  setOtherOpen(true);
                } else {
                  attach(value);
                }
                setPickEpoch((epoch) => epoch + 1);
              }}
            >
              <SelectTrigger
                animateRadius={false}
                icon={ChevronDownStandardIcon}
                iconClassName="size-3.5"
                className={SELECT_TRIGGER_CLASS}
                aria-label={t("modelConfigPage.lora.addAria")}
              >
                <SelectValue placeholder={t("modelConfigPage.lora.addAdapter")} />
              </SelectTrigger>
              <SelectContent className="menu-soft-surface ring-0 border-0 rounded-lg">
                {matching.length > 0 && other.length > 0 ? (
                  <>
                    <SelectGroup>
                      <SelectLabel>{t("modelConfigPage.lora.forThisModel")}</SelectLabel>
                      {choiceItems(matching)}
                    </SelectGroup>
                    <SelectGroup>
                      <SelectLabel>{t("modelConfigPage.lora.otherAdapters")}</SelectLabel>
                      {choiceItems(other)}
                    </SelectGroup>
                  </>
                ) : (
                  choiceItems([...matching, ...other])
                )}
                <SelectItem value={OTHER_LORA_PATH}>{t("modelConfigPage.lora.otherPath")}</SelectItem>
              </SelectContent>
            </Select>
          )}
        </div>
      </div>
      {visible.length > 0 && (
        <ul className="space-y-1" aria-label={t("modelConfigPage.lora.listAria")}>
          {visible.map((entry) => {
            const label = loraAdapterLabel(entry.path);
            const scalable = loraScaleSupported(entry.path);
            return (
              <li
                key={entry.path}
                title={entry.path}
                data-lora-entry=""
                data-enabled={entry.enabled ? "" : undefined}
                className="flex min-w-0 items-center gap-2 rounded-lg bg-primary/5 py-1 pl-2 pr-1"
              >
                <Switch
                  size="sm"
                  className="shrink-0"
                  checked={entry.enabled}
                  aria-label={
                    entry.enabled
                      ? t("modelConfigPage.lora.switchOff", { name: label })
                      : t("modelConfigPage.lora.switchOn", { name: label })
                  }
                  onCheckedChange={(on) => patchEntry(entry.path, { enabled: on })}
                />
                <span
                  // Adapters for one base share a long prefix, so wrap instead of cutting the part that differs.
                  className={`line-clamp-2 min-w-0 flex-1 break-all text-ui-12 leading-tight ${entry.enabled ? "text-foreground" : "text-muted-foreground"}`}
                >
                  {label}
                </span>
                <ScaleInput
                  value={entry.scale}
                  disabled={!scalable}
                  title={
                    scalable
                      ? t("modelConfigPage.lora.scaleHint")
                      : t("modelConfigPage.lora.scaleUnsupported")
                  }
                  label={t("modelConfigPage.lora.scaleAria", { name: label })}
                  onCommit={(scale) => patchEntry(entry.path, { scale })}
                />
                <button
                  type="button"
                  aria-label={t("modelConfigPage.lora.removeAria", { name: label })}
                  className="grid size-5 shrink-0 place-items-center rounded-full text-muted-foreground hover:bg-primary/15"
                  onClick={() => remove(entry.path)}
                >
                  <HugeiconsIcon icon={Cancel01Icon} strokeWidth={2} className="size-3" />
                </button>
              </li>
            );
          })}
          {reloadPending && (
            <li className="px-2 text-ui-11 font-medium text-control-accent" data-lora-pending="">
              {t("modelConfigPage.lora.reloadToApply")}
            </li>
          )}
          {enabledCount > 1 && (
            <li className="px-2 text-ui-11 text-muted-foreground" data-lora-stack-note="">
              {t("modelConfigPage.lora.stacked", { count: enabledCount })}
            </li>
          )}
        </ul>
      )}
    </div>
  );
}
