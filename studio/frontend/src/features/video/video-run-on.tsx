// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { CloudIcon, ComputerIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useState } from "react";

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
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import type { ConnectedVideoModel } from "./api";
import {
  type ConnectedVideoSettings,
  connectedVideoId,
  connectedVideoSettings,
  findConnectedVideo,
} from "./connected-video";

const LAST_MODEL_KEY = "unsloth_video_connected_model";

function rememberedModel(models: readonly ConnectedVideoModel[]): string | null {
  let last: string | null = null;
  try {
    last = localStorage.getItem(LAST_MODEL_KEY);
  } catch {
  }
  const model = findConnectedVideo(models, last) ?? models[0];
  return model ? connectedVideoId(model) : null;
}

function byProvider(models: readonly ConnectedVideoModel[]): ConnectedVideoModel[][] {
  const groups = new Map<string, ConnectedVideoModel[]>();
  for (const model of models) {
    const rows = groups.get(model.provider_id);
    if (rows) rows.push(model);
    else groups.set(model.provider_id, [model]);
  }
  return [...groups.values()];
}

export function VideoRunOn({
  models,
  hosted,
  localReason,
  onPick,
  onLocal,
}: {
  models: readonly ConnectedVideoModel[];
  hosted: ConnectedVideoModel | null;
  localReason: ReactNode;
  onPick: (id: string) => void;
  onLocal: () => void;
}) {
  const [asking, setAsking] = useState(localReason !== null);
  const connected = hosted !== null || (asking && models.length === 0);
  const pick = (id: string) => {
    try {
      localStorage.setItem(LAST_MODEL_KEY, id);
    } catch {
    }
    onPick(id);
  };
  const change = (target: string) => {
    setAsking(target === "connected");
    const id = target === "connected" ? rememberedModel(models) : null;
    if (id) pick(id);
    else onLocal();
  };
  const openConnections = () => useSettingsDialogStore.getState().openDialog("connections");

  return (
    <div data-testid="video-run-on" className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="flex items-center gap-1 text-xs font-medium text-muted-foreground">
          Run on
          <InfoHint>
            This computer uses the video model you load above. Connected uses a video model of a provider you added in
            Settings.
          </InfoHint>
        </span>
        <PillTabs
          compact
          fit
          ariaLabel="Where to run"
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
      {!connected && localReason}
      {connected && models.length === 0 && (
        <div className="space-y-2 rounded-lg border border-dashed px-3 py-2.5 text-xs text-muted-foreground">
          <p>Add a provider with video models, such as Google Gemini or OpenRouter, and its models show up here.</p>
          <Button type="button" size="sm" variant="secondary" className="text-xs" onClick={openConnections}>
            Add a provider
          </Button>
        </div>
      )}
      {hosted && (
        <>
          <Select
            value={connectedVideoId(hosted)}
            onValueChange={(id) => (id === "add" ? openConnections() : pick(id))}
          >
            <SelectTrigger aria-label="Connected video model" className="w-full">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {byProvider(models).map((rows) => (
                <SelectGroup key={rows[0].provider_id}>
                  <SelectLabel>{rows[0].provider_name}</SelectLabel>
                  {rows.map((model) => (
                    <SelectItem key={connectedVideoId(model)} value={connectedVideoId(model)} textValue={model.label}>
                      <span className="flex min-w-0 items-center gap-2">
                        <ApiProviderLogo
                          providerType={model.provider_type}
                          providerId={model.provider_id}
                          className="size-3.5"
                        />
                        <span className="truncate">{model.label}</span>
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
          <p className="text-ui-11 leading-snug text-muted-foreground">
            {hosted.note} Your prompt and pictures go to {hosted.provider_name}, which charges for each clip.
          </p>
        </>
      )}
    </div>
  );
}

function ChoiceSelect({
  label,
  hint,
  value,
  options,
  onChange,
}: {
  label: string;
  hint?: string;
  value: string;
  options: ReadonlyArray<{ value: string; label: string }>;
  onChange: (value: string) => void;
}) {
  return (
    <div className="grid gap-1.5">
      <span className="flex items-center gap-1 text-xs font-medium text-muted-foreground">
        {label}
        {hint ? <InfoHint>{hint}</InfoHint> : null}
      </span>
      <Select value={value} onValueChange={onChange} disabled={options.length < 2}>
        <SelectTrigger aria-label={label} className="w-full">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {options.map((option) => (
            <SelectItem key={option.value} value={option.value}>
              {option.label}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  );
}

const capitalized = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

export function ConnectedVideoFields({
  model,
  kept,
  onChange,
}: {
  model: ConnectedVideoModel;
  kept: ConnectedVideoSettings;
  onChange: (next: ConnectedVideoSettings) => void;
}) {
  const now = connectedVideoSettings(model, kept);
  return (
    <>
      <ChoiceSelect
        label="Aspect ratio"
        value={now.ratio}
        options={model.ratios.map((ratio) => ({ value: ratio, label: capitalized(ratio) }))}
        onChange={(ratio) => onChange({ ...kept, ratio })}
      />
      <ChoiceSelect
        label="Duration"
        hint="Longer clips cost more."
        value={String(now.duration)}
        options={model.durations.map((s) => ({ value: String(s), label: `${s} seconds` }))}
        onChange={(duration) => onChange({ ...kept, duration: Number(duration) })}
      />
      {model.choices.map((choice) => (
        <ChoiceSelect
          key={choice.field}
          label={choice.label}
          hint={choice.hint}
          value={now.choices[choice.field]}
          options={choice.options.map((option) => ({ value: option, label: capitalized(option) }))}
          onChange={(value) => onChange({ ...kept, choices: { ...kept.choices, [choice.field]: value } })}
        />
      ))}
    </>
  );
}
