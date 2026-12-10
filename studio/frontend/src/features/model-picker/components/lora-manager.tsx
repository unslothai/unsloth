// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import {
  attachedLoraAdapters,
  loraAdapterChoices,
  loraAdapterLabel,
  loraAdapterPathPlaceholder,
  loraScaleSupported,
  splitLoraChoicesByBase,
  withLoraAdapter,
  withLoraScale,
  withoutLoraAdapter,
} from "../model-config/lora-adapter-args";
import {
  type ShelvedLora,
  loadLoraShelf,
  loraCollection,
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

const LORA_HINT =
  "LoRA adapter GGUFs for this base model. Switch on several to stack them; each one's scale sets how strongly it applies. Reload the model to apply changes.";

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
      className="panel-field h-7 w-[calc(64px*var(--ui-space-scale,1))] shrink-0 text-ui-12 tabular-nums disabled:opacity-50"
    />
  );
}

/** Edits the same extra args the load sends, so reload and saved settings follow. */
export function LoraManager({
  config,
  update,
  modelKey,
}: {
  config: PerModelConfig;
  update: (patch: Partial<PerModelConfig>) => void;
  modelKey: string;
}) {
  const loras = useChatRuntimeStore((s) => s.loras);
  const deviceType = usePlatformStore((s) => s.deviceType);
  const choices = useMemo(() => loraAdapterChoices(loras), [loras]);
  const attached = attachedLoraAdapters(config.llamaExtraArgs);
  const [shelf, setShelf] = useState<ShelvedLora[]>(() => loadLoraShelf(modelKey));
  useEffect(() => setShelf(loadLoraShelf(modelKey)), [modelKey]);
  const collection = loraCollection(shelf, attached);
  const inCollection = new Set(collection.map((e) => e.path));
  const { matching, other } = splitLoraChoicesByBase(
    choices.filter((c) => !inCollection.has(c.path)),
    modelKey,
  );
  const available = matching.length + other.length;
  const enabledCount = collection.filter((e) => e.enabled).length;

  const [pathDraft, setPathDraft] = useState("");
  const [pickEpoch, setPickEpoch] = useState(0);
  // The dropdown's "Other path to LoRA" swaps it for the path field.
  const [otherOpen, setOtherOpen] = useState(false);
  const pathMode = available === 0 || otherOpen;
  const pathPlaceholder = choices.length > 0 ? "Other path to LoRA" : "Path to LoRA";

  const writeShelf = (next: ShelvedLora[]) => {
    setShelf(next);
    saveLoraShelf(modelKey, next);
  };
  const shelfFrom = (patch: (entry: ShelvedLora) => ShelvedLora | null) =>
    collection
      .map((e) => patch({ path: e.path, scale: e.scale }))
      .filter((e): e is ShelvedLora => e !== null);

  const attach = (path: string) => {
    const trimmed = path.trim();
    if (!trimmed) {
      return;
    }
    update({ llamaExtraArgs: withLoraAdapter(config.llamaExtraArgs, trimmed) });
    if (!inCollection.has(trimmed)) {
      writeShelf([...shelfFrom((e) => e), { path: trimmed, scale: 1 }]);
    }
  };
  const attachDraft = () => {
    attach(pathDraft);
    setPathDraft("");
    setOtherOpen(false);
  };
  const setEnabled = (path: string, scale: number, on: boolean) => {
    update({
      llamaExtraArgs: on
        ? withLoraScale(config.llamaExtraArgs, path, scale)
        : withoutLoraAdapter(config.llamaExtraArgs, path),
    });
    // Pin it on the shelf so switching it off keeps it in the collection.
    writeShelf(shelfFrom((e) => e));
  };
  const setScale = (path: string, enabled: boolean, scale: number) => {
    if (enabled) {
      update({ llamaExtraArgs: withLoraScale(config.llamaExtraArgs, path, scale) });
    }
    writeShelf(shelfFrom((e) => (e.path === path ? { ...e, scale } : e)));
  };
  const remove = (path: string) => {
    update({ llamaExtraArgs: withoutLoraAdapter(config.llamaExtraArgs, path) });
    writeShelf(shelfFrom((e) => (e.path === path ? null : e)));
  };

  const choiceItems = (list: typeof matching) =>
    list.map((choice) => (
      <SelectItem key={choice.path} value={choice.path} title={choice.path}>
        {choice.label}
      </SelectItem>
    ));

  return (
    <div className="space-y-2" data-lora-adapter-row="">
      <div className={`${ROW_CLASS} gap-2`}>
        <div className="flex shrink-0 items-center gap-1.5">
          <span className={LABEL_CLASS_WRAP}>LoRA Adapters</span>
          <InfoHint>{LORA_HINT}</InfoHint>
        </div>
        <div className="flex min-w-0 flex-1 items-center justify-end gap-2">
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
                aria-label="LoRA adapter GGUF path"
                onChange={(event) => setPathDraft(event.target.value)}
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
                className="panel-field h-8 min-w-0 flex-1 truncate font-mono text-ui-12"
              />
              {pathDraft.trim() ? (
                <Button type="button" variant="secondary" size="sm" onClick={attachDraft}>
                  Attach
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
                aria-label="Add a LoRA adapter GGUF"
              >
                <SelectValue placeholder="Add adapter" />
              </SelectTrigger>
              <SelectContent className="menu-soft-surface ring-0 border-0 rounded-lg">
                {matching.length > 0 && other.length > 0 ? (
                  <>
                    <SelectGroup>
                      <SelectLabel>For this model</SelectLabel>
                      {choiceItems(matching)}
                    </SelectGroup>
                    <SelectGroup>
                      <SelectLabel>Other base models</SelectLabel>
                      {choiceItems(other)}
                    </SelectGroup>
                  </>
                ) : (
                  choiceItems([...matching, ...other])
                )}
                <SelectItem value={OTHER_LORA_PATH}>Other path to LoRA</SelectItem>
              </SelectContent>
            </Select>
          )}
        </div>
      </div>
      {collection.length > 0 && (
        <ul className="space-y-1" aria-label="LoRA adapters for this model">
          {collection.map((entry) => {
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
                  aria-label={`${entry.enabled ? "Switch off" : "Switch on"} ${label}`}
                  onCheckedChange={(on) => setEnabled(entry.path, entry.scale, on)}
                />
                <span
                  className={`min-w-0 flex-1 truncate text-ui-12 ${entry.enabled ? "text-foreground" : "text-muted-foreground"}`}
                >
                  {label}
                </span>
                <ScaleInput
                  value={entry.scale}
                  disabled={!scalable}
                  title={
                    scalable
                      ? "Scale, 0 to 2. 1 applies the adapter as trained."
                      : "llama.cpp can't scale a path with ':' in it (a Windows drive letter), so this adapter runs at 1."
                  }
                  label={`Scale for ${label}`}
                  onCommit={(scale) => setScale(entry.path, entry.enabled, scale)}
                />
                <button
                  type="button"
                  aria-label={`Remove ${label}`}
                  className="grid size-5 shrink-0 place-items-center rounded-full text-muted-foreground hover:bg-primary/15"
                  onClick={() => remove(entry.path)}
                >
                  <HugeiconsIcon icon={Cancel01Icon} strokeWidth={2} className="size-3" />
                </button>
              </li>
            );
          })}
          {enabledCount > 1 && (
            <li className="px-2 text-ui-11 text-muted-foreground" data-lora-stack-note="">
              {enabledCount} adapters stacked on this model.
            </li>
          )}
        </ul>
      )}
    </div>
  );
}
