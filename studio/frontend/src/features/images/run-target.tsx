// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { CloudIcon, ComputerIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useState } from "react";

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
import { ApiProviderLogo } from "@/features/chat";
import { PillTabs } from "@/features/model-picker/components/model-selector/pill-tabs";
import type { ExternalModelOption } from "@/features/model-picker/components/model-selector/types";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import {
  billingNote,
  choiceOptionLabel,
  type ConnectedImageModel,
  connectedChoiceValues,
} from "./lib/connected-models";

const LAST_CONNECTED_KEY = "unsloth_images_connected_model";

function rememberedConnection(models: readonly ExternalModelOption[]): string | null {
  let last: string | null = null;
  try {
    last = localStorage.getItem(LAST_CONNECTED_KEY);
  } catch {
  }
  return (models.find((m) => m.id === last) ?? models[0])?.id ?? null;
}

function byProvider(models: readonly ExternalModelOption[]) {
  const groups = new Map<string, ExternalModelOption[]>();
  for (const model of models) {
    const rows = groups.get(model.providerId);
    if (rows) rows.push(model);
    else groups.set(model.providerId, [model]);
  }
  return [...groups.values()];
}

export function RunTarget({
  models,
  value,
  hosted,
  disabled,
  onPick,
  onLocal,
}: {
  models: readonly ExternalModelOption[];
  value: string | null;
  hosted: ConnectedImageModel | null;
  disabled: boolean;
  onPick: (id: string) => void;
  onLocal: () => void;
}) {
  const [asking, setAsking] = useState(false);
  const connected = value !== null || (asking && models.length === 0);
  const pick = (id: string) => {
    try {
      localStorage.setItem(LAST_CONNECTED_KEY, id);
    } catch {
    }
    onPick(id);
  };
  const change = (target: string) => {
    setAsking(target === "connected");
    if (target === "local") {
      onLocal();
      return;
    }
    const id = rememberedConnection(models);
    if (id) pick(id);
  };
  const openConnections = () => useSettingsDialogStore.getState().openDialog("connections");

  return (
    <div data-testid="images-run-target" className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="flex items-center gap-1 text-xs font-medium text-muted-foreground">
          Run on
          <InfoHint>
            This computer uses the model you load above. Connected uses an image model of a provider or server you added
            in Settings, such as OpenAI or Google Gemini.
          </InfoHint>
        </span>
        <PillTabs
          compact
          fit
          ariaLabel="Where to run"
          disabled={disabled}
          value={connected ? "connected" : "local"}
          onValueChange={change}
          tabs={[
            {
              value: "local",
              label: "This computer",
              icon: <HugeiconsIcon icon={ComputerIcon} className="size-3.5 shrink-0" />,
            },
            {
              value: "connected",
              label: "Connected",
              icon: <HugeiconsIcon icon={CloudIcon} className="size-3.5 shrink-0" />,
            },
          ]}
        />
      </div>
      {connected && models.length === 0 && (
        <div className="space-y-2 rounded-lg border border-dashed px-3 py-2.5 text-xs text-muted-foreground">
          <p>
            Add OpenAI, Google Gemini or your own image server once, and its image models show up here and in chat&apos;s
            Create image.
          </p>
          <Button type="button" size="sm" variant="secondary" className="text-xs" onClick={openConnections}>
            Add a provider
          </Button>
        </div>
      )}
      {value !== null && (
        <>
          <Select
            value={value}
            onValueChange={(id) => (id === "add" ? openConnections() : pick(id))}
            disabled={disabled}
          >
            <SelectTrigger aria-label="Connected image model" className="w-full">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {byProvider(models).map((rows) => (
                <SelectGroup key={rows[0].providerId}>
                  <SelectLabel>{rows[0].providerName}</SelectLabel>
                  {rows.map((model) => (
                    <SelectItem key={model.id} value={model.id} textValue={model.name}>
                      <span className="flex min-w-0 items-center gap-2">
                        <ApiProviderLogo
                          providerType={model.providerType}
                          providerId={model.providerId}
                          className="size-3.5"
                        />
                        <span className="truncate">{model.name}</span>
                      </span>
                    </SelectItem>
                  ))}
                </SelectGroup>
              ))}
              <SelectGroup>
                <SelectItem value="add">Add a provider…</SelectItem>
              </SelectGroup>
            </SelectContent>
          </Select>
          {hosted && (
            <p className="text-ui-11 leading-snug text-muted-foreground">
              {hosted.note} {billingNote(hosted)}
            </p>
          )}
        </>
      )}
    </div>
  );
}

export function ConnectedModelSettings({
  model,
  values,
  onChange,
}: {
  model: ConnectedImageModel;
  values: Readonly<Record<string, string>>;
  onChange: (field: string, value: string) => void;
}) {
  const current = connectedChoiceValues(model, values);
  return model.choices.map((choice) => (
    <div key={choice.field} className="grid gap-1.5">
      <span className="flex items-center gap-1 text-xs font-medium text-muted-foreground">
        {choice.label}
        {choice.hint ? <InfoHint>{choice.hint}</InfoHint> : null}
      </span>
      <Select value={current[choice.field]} onValueChange={(value) => onChange(choice.field, value)}>
        <SelectTrigger aria-label={choice.label} className="w-full">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {choice.options.map((option) => (
            <SelectItem key={option} value={option}>
              {choiceOptionLabel(option)}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  ));
}
