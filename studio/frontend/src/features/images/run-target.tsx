// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ComputerIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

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
import { PANEL_SELECT, PanelRow, PanelSelect } from "@/features/create";
import type { ExternalModelOption } from "@/features/model-picker/components/model-selector/types";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import {
  choiceOptionLabel,
  type ConnectedImageModel,
  connectedChoiceValues,
  lostComputer,
  runNote,
  type UnreachableComputer,
} from "./lib/connected-models";

const LOCAL = "local";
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
  const openConnections = () => useSettingsDialogStore.getState().openDialog("connections");
  const openAddComputer = () =>
    useSettingsDialogStore.getState().openConnectionSettings(newConnectionRequest(REMOTE_UNSLOTH_PROVIDER_TYPE));
  const computers = models.filter(isComputer);
  const providers = models.filter((model) => !isComputer(model));
  const lost = lostComputer(unreachable, value);
  const offKey = (computer: UnreachableComputer) => `off:${computer.provider_id}`;

  return (
    <div data-testid="images-run-target" className="grid gap-1.5">
      <PanelRow
        label="Run on"
        hint="This computer uses the model you load above. Or pick an image model of a provider you added, such as OpenAI or Google Gemini, or the one loaded on another computer running Unsloth."
      >
        <Select
          value={checking ? "" : lost ? offKey(lost) : (value ?? LOCAL)}
          onValueChange={(id) => {
            if (id === LOCAL) onLocal();
            else if (id === "add") openConnections();
            else if (id === "computer") openAddComputer();
            else onPick(id);
          }}
          disabled={disabled}
        >
          <SelectTrigger aria-label="Where to run" className={PANEL_SELECT}>
            <SelectValue placeholder="Checking the connection…" />
          </SelectTrigger>
          <SelectContent align="end" className="create-menu">
            <SelectGroup>
              <SelectItem value={LOCAL}>This computer</SelectItem>
            </SelectGroup>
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
      </PanelRow>
          {(hosted || lost) && (
            <p role={lost ? "status" : undefined} className="text-ui-12 leading-snug text-muted-foreground">
              {hosted ? runNote(hosted) : `${lost?.provider_name}: ${lost?.problem}`}
            </p>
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
    <PanelSelect
      key={choice.field}
      label={choice.label}
      hint={choice.hint}
      value={current[choice.field]}
      onChange={(value) => onChange(choice.field, value)}
      options={choice.options.map((option) => [option, choiceOptionLabel(option)])}
    />
  ));
}
