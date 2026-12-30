// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Cancel01Icon, ComputerIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

import { Fragment } from "react";

import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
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
import { cn } from "@/lib/utils";
import type { ComputerLoadControl } from "./computer-models-api";
import { type ComputerModels, loadChoice, loadingLine, mayUnloadNote, parseLoadChoice } from "./lib/computer-models";
import {
  choiceOptionLabel,
  type ConnectedImageModel,
  connectedChoiceValues,
  lostComputer,
  runNote,
  type UnreachableComputer,
} from "./lib/connected-models";

const LOCAL = "local";
const LOADING = "loading";
const NO_MODEL = "No image model is loaded. Pick one to load it there.";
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
  downloaded,
  loads,
  loadPicked,
  onOpen,
  onPick,
  onLoad,
  onLocal,
}: {
  models: readonly ExternalModelOption[];
  unreachable: readonly UnreachableComputer[];
  value: string | null;
  checking: boolean;
  hosted: ConnectedImageModel | null;
  disabled: boolean;
  /** Models the other computers could load; null while they are asked. */
  downloaded: readonly ComputerModels[] | null;
  loads: ComputerLoadControl;
  /** The picked model is the one being loaded. */
  loadPicked: boolean;
  onOpen: () => void;
  onPick: (id: string) => void;
  onLoad: (providerId: string, model: { id: string; label: string }) => void;
  onLocal: () => void;
}) {
  const openConnections = () => useSettingsDialogStore.getState().openDialog("connections");
  const openAddComputer = () =>
    useSettingsDialogStore.getState().openConnectionSettings(newConnectionRequest(REMOTE_UNSLOTH_PROVIDER_TYPE));
  const computers = models.filter(isComputer);
  const providers = models.filter((model) => !isComputer(model));
  const lost = lostComputer(unreachable, value);
  const offKey = (computer: UnreachableComputer) => `off:${computer.provider_id}`;
  const offered = (providerId: string) => downloaded?.find((computer) => computer.provider_id === providerId);
  const { load, failed } = loads;
  const nameOf = (providerId: string) =>
    [...unreachable.map((c) => [c.provider_id, c.provider_name]), ...computers.map((m) => [m.providerId, m.providerName])]
      .find(([id]) => id === providerId)?.[1] ?? "the other computer";
  const loadable = (providerId: string) => {
    const computer = offered(providerId);
    if (!computer) return null;
    const note = mayUnloadNote(computer.may_unload);
    return (
      <>
        {note && (
          <p className="max-w-80 px-2 pb-1.5 pl-7.5 text-ui-12 leading-snug text-muted-foreground">{note}</p>
        )}
        {computer.models.map((model) => (
          <SelectItem
            key={model.id}
            value={loadChoice(providerId, model.id)}
            textValue={`${computer.provider_name} ${model.label}`}
            disabled={load !== null}
          >
            <span className="flex min-w-0 items-center gap-2 pl-5.5">
              <span className="truncate">{model.label}</span>
              <span className="shrink-0 text-muted-foreground">Load</span>
            </span>
          </SelectItem>
        ))}
      </>
    );
  };

  return (
    <div data-testid="images-run-target" className="grid gap-1.5">
      <PanelRow
        label="Run on"
        hint="This computer uses the model you load above. Or pick an image model of a provider you added, such as OpenAI or Google Gemini, or a model of another computer running Unsloth."
      >
        <Select
          value={load && loadPicked ? LOADING : checking ? "" : lost ? offKey(lost) : (value ?? LOCAL)}
          onOpenChange={(open) => open && onOpen()}
          onValueChange={(id) => {
            const toLoad = parseLoadChoice(id);
            if (toLoad) {
              const model = offered(toLoad.providerId)?.models.find((m) => m.id === toLoad.modelId);
              if (model) onLoad(toLoad.providerId, model);
            } else if (id === LOCAL) onLocal();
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
                  {load && loadPicked && (
                    <SelectItem value={LOADING} disabled>
                      {`${nameOf(load.provider_id)}: loading ${load.label}`}
                    </SelectItem>
                  )}
                  {computers.map((model) => (
                    <Fragment key={model.id}>
                      <SelectItem value={model.id} textValue={model.providerName}>
                        <span className="flex min-w-0 items-center gap-2">
                          <HugeiconsIcon icon={ComputerIcon} className="size-3.5 shrink-0" />
                          <span className="shrink-0">{model.providerName}</span>
                          <span className="truncate text-muted-foreground">{model.name}</span>
                        </span>
                      </SelectItem>
                      {loadable(model.providerId)}
                    </Fragment>
                  ))}
                  {unreachable.map((computer) => {
                    const problem = offered(computer.provider_id) ? NO_MODEL : computer.problem;
                    return (
                      <Fragment key={offKey(computer)}>
                        <SelectItem
                          value={offKey(computer)}
                          textValue={computer.provider_name}
                          title={problem}
                          disabled
                        >
                          <span className="flex min-w-0 items-center gap-2">
                            <HugeiconsIcon icon={ComputerIcon} className="size-3.5 shrink-0" />
                            <span className="shrink-0">{computer.provider_name}</span>
                            <span className="truncate text-muted-foreground">{problem}</span>
                          </span>
                        </SelectItem>
                        {loadable(computer.provider_id)}
                      </Fragment>
                    );
                  })}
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
          {load && (
            <div role="status" className="grid gap-1.5 text-ui-12 leading-snug text-muted-foreground">
              <div className="flex items-center justify-between gap-2">
                <span className="min-w-0 break-words">{loadingLine(load, nameOf(load.provider_id))}</span>
                <Button type="button" size="sm" variant="ghost" className="h-6 gap-1 px-1.5 text-xs" onClick={loads.cancel}>
                  <HugeiconsIcon icon={Cancel01Icon} className="size-3.5" />
                  Cancel
                </Button>
              </div>
              <Progress
                className="h-1.5"
                value={load.fraction === null ? undefined : load.fraction * 100}
                indeterminate={load.fraction === null}
              />
            </div>
          )}
          {failed && (
            <p
              role={failed.phase === "error" ? "alert" : "status"}
              className={cn(
                "text-ui-12 leading-snug break-words",
                failed.phase === "error" ? "text-destructive" : "text-muted-foreground",
              )}
            >
              {`${failed.label} on ${nameOf(failed.provider_id)}: ${failed.error}`}
            </p>
          )}
          {(hosted || lost) && !(load && loadPicked) && (
            <p role={lost ? "status" : undefined} className="text-ui-12 leading-snug text-muted-foreground">
              {hosted
                ? runNote(hosted)
                : `${lost?.provider_name}: ${lost && offered(lost.provider_id) ? NO_MODEL : lost?.problem}`}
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
