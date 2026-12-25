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
import { newConnectionRequest } from "@/features/chat/external-providers";
import { REMOTE_UNSLOTH_PROVIDER_TYPE } from "@/features/chat/provider-types";
import { PillTabs } from "@/features/model-picker/components/model-selector/pill-tabs";
import type { ExternalModelOption } from "@/features/model-picker/components/model-selector/types";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import {
  choiceOptionLabel,
  type ConnectedImageModel,
  connectedChoiceValues,
  connectionToOpen,
  lostComputer,
  runNote,
  type UnreachableComputer,
} from "./lib/connected-models";

const LAST_CONNECTED_KEY = "unsloth_images_connected_model";

function lastConnected(): string | null {
  try {
    return localStorage.getItem(LAST_CONNECTED_KEY);
  } catch {
    return null;
  }
}

const isComputer = (model: ExternalModelOption) => model.providerType === REMOTE_UNSLOTH_PROVIDER_TYPE;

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
  unreachable,
  value,
  checking,
  hosted,
  disabled,
  onPick,
  onLocal,
}: {
  models: readonly ExternalModelOption[];
  unreachable: readonly UnreachableComputer[];
  value: string | null;
  checking: boolean;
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
    const id = connectionToOpen(models, unreachable, lastConnected());
    if (id) pick(id);
  };
  const openConnections = () => useSettingsDialogStore.getState().openDialog("connections");
  const openAddComputer = () =>
    useSettingsDialogStore.getState().openConnectionSettings(newConnectionRequest(REMOTE_UNSLOTH_PROVIDER_TYPE));
  const computers = models.filter(isComputer);
  const providers = models.filter((model) => !isComputer(model));
  const lost = lostComputer(unreachable, value);
  const offKey = (computer: UnreachableComputer) => `off:${computer.provider_id}`;

  return (
    <div data-testid="images-run-target" className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="flex items-center gap-1 text-xs font-medium text-muted-foreground">
          Run on
          <InfoHint>
            This computer uses the model you load above. Connected uses an image model of a provider you added in
            Settings, such as OpenAI or Google Gemini, or the one loaded on another computer running Unsloth.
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
      {connected && value === null && (
        <div className="space-y-2 rounded-lg border border-dashed px-3 py-2.5 text-xs text-muted-foreground">
          {unreachable.map((computer) => (
            <p key={computer.provider_id}>
              <span className="font-medium text-foreground">{computer.provider_name}</span>: {computer.problem}
            </p>
          ))}
          <p>
            Add OpenAI, Google Gemini or your own image server once, and its image models show up here and in chat&apos;s
            Create image. Another computer running Unsloth works too.
          </p>
          <div className="flex flex-wrap gap-2">
            <Button type="button" size="sm" variant="secondary" className="text-xs" onClick={openConnections}>
              Add a provider
            </Button>
            {unreachable.length === 0 && (
              <Button type="button" size="sm" variant="secondary" className="text-xs" onClick={openAddComputer}>
                Another computer…
              </Button>
            )}
          </div>
        </div>
      )}
      {value !== null && (
        <>
          <Select
            value={checking ? "" : lost ? offKey(lost) : value}
            onValueChange={(id) => (id === "add" ? openConnections() : id === "computer" ? openAddComputer() : pick(id))}
            disabled={disabled}
          >
            <SelectTrigger aria-label="Connected image model" className="w-full">
              <SelectValue placeholder="Checking the connection…" />
            </SelectTrigger>
            <SelectContent>
              {computers.length + unreachable.length > 0 && (
                <SelectGroup>
                  <SelectLabel>Other computers</SelectLabel>
                  {computers.map((model) => (
                    <SelectItem key={model.id} value={model.id} textValue={model.providerName}>
                      <span className="flex min-w-0 items-center gap-2">
                        <HugeiconsIcon icon={ComputerIcon} className="size-3.5 shrink-0" />
                        <span className="shrink-0">{model.providerName}</span>
                        <span className="truncate text-muted-foreground">{model.name}</span>
                      </span>
                    </SelectItem>
                  ))}
                  {unreachable.map((computer) => (
                    <SelectItem
                      key={offKey(computer)}
                      value={offKey(computer)}
                      textValue={computer.provider_name}
                      title={computer.problem}
                      disabled
                    >
                      <span className="flex min-w-0 items-center gap-2">
                        <HugeiconsIcon icon={ComputerIcon} className="size-3.5 shrink-0" />
                        <span className="shrink-0">{computer.provider_name}</span>
                        <span className="truncate text-muted-foreground">{computer.problem}</span>
                      </span>
                    </SelectItem>
                  ))}
                </SelectGroup>
              )}
              {byProvider(providers).map((rows) => (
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
                {computers.length + unreachable.length === 0 && (
                  <SelectItem value="computer">Another computer…</SelectItem>
                )}
              </SelectGroup>
            </SelectContent>
          </Select>
          {(hosted || lost) && (
            <p role={lost ? "status" : undefined} className="text-ui-11 leading-snug text-muted-foreground">
              {hosted ? runNote(hosted) : `${lost?.provider_name}: ${lost?.problem}`}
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
