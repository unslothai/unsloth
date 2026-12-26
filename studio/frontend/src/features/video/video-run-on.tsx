// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Clock01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ReactNode } from "react";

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
import {
  ComposerChip,
  PANEL_SELECT,
  PanelRow,
  PanelSelect,
  RatioGlyph,
} from "@/features/create";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import type { ConnectedVideoModel } from "./api";
import {
  type ConnectedVideoSettings,
  connectedVideoId,
  connectedVideoSettings,
} from "./connected-video";

const LOCAL = "local";

function byProvider(
  models: readonly ConnectedVideoModel[],
): ConnectedVideoModel[][] {
  const groups = new Map<string, ConnectedVideoModel[]>();
  for (const model of models)
    groups.set(model.provider_id, [
      ...(groups.get(model.provider_id) ?? []),
      model,
    ]);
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
  const openConnections = () =>
    useSettingsDialogStore.getState().openDialog("connections");

  return (
    <div data-testid="video-run-on" className="grid gap-1.5">
      <PanelRow
        label="Run on"
        hint="This computer uses the video model you load above. Or pick a video model of a provider you added, such as Google Gemini or OpenRouter."
      >
        <Select
          value={hosted ? connectedVideoId(hosted) : LOCAL}
          onValueChange={(id) => {
            if (id === LOCAL) onLocal();
            else if (id === "add") openConnections();
            else onPick(id);
          }}
        >
          <SelectTrigger aria-label="Where to run" className={PANEL_SELECT}>
            <SelectValue />
          </SelectTrigger>
          <SelectContent align="end" className="create-menu">
            <SelectGroup>
              <SelectItem value={LOCAL}>This computer</SelectItem>
            </SelectGroup>
            {byProvider(models).map((rows) => (
              <SelectGroup key={rows[0].provider_id}>
                <SelectLabel>{rows[0].provider_name}</SelectLabel>
                {rows.map((model) => (
                  <SelectItem
                    key={connectedVideoId(model)}
                    value={connectedVideoId(model)}
                    textValue={model.label}
                  >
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
      </PanelRow>
      {hosted ? (
        <p className="text-ui-12 leading-snug text-muted-foreground">
          {hosted.note} Your prompt and pictures go to {hosted.provider_name},
          which bills your account for each clip.
        </p>
      ) : (
        localReason
      )}
    </div>
  );
}

const capitalized = (text: string) =>
  text.charAt(0).toUpperCase() + text.slice(1);

interface FieldsProps {
  model: ConnectedVideoModel;
  kept: ConnectedVideoSettings;
  onChange: (next: ConnectedVideoSettings) => void;
}

const isSize = (field: string) => field === "resolution";

function ratioOf(ratio: string): number {
  const [w, h] = ratio.split(":").map(Number);
  return w > 0 && h > 0 ? w / h : 16 / 9;
}

export function ConnectedVideoChips({
  runs,
  clipCount,
  ...fields
}: FieldsProps & { runs: number; clipCount: ReactNode }) {
  const now = connectedVideoSettings(fields.model, fields.kept);
  const size = fields.model.choices
    .filter((c) => isSize(c.field))
    .map((c) => now.choices[c.field]);
  return (
    <>
      <ComposerChip
        icon={<RatioGlyph ratio={ratioOf(now.ratio)} />}
        label="Size"
        popover={<ConnectedVideoFields {...fields} only="size" />}
      >
        {[capitalized(now.ratio), ...size].join(" · ")}
      </ComposerChip>
      <ComposerChip
        icon={
          <HugeiconsIcon
            icon={Clock01Icon}
            strokeWidth={1.75}
            className="size-4"
          />
        }
        label="Length"
        popover={
          <>
            <ConnectedVideoFields {...fields} only="length" />
            {clipCount}
          </>
        }
      >
        {now.duration} s{runs > 1 ? ` × ${runs}` : ""}
      </ComposerChip>
    </>
  );
}

export function ConnectedVideoFields({
  model,
  kept,
  onChange,
  only,
}: FieldsProps & { only?: "size" | "length" }) {
  const now = connectedVideoSettings(model, kept);
  return (
    <>
      {only !== "length" && (
        <PanelSelect
          label="Aspect ratio"
          value={now.ratio}
          options={model.ratios.map((ratio) => [ratio, capitalized(ratio)])}
          onChange={(ratio) => onChange({ ...kept, ratio })}
        />
      )}
      {only !== "size" && (
        <PanelSelect
          label="Duration"
          hint="Longer clips cost more."
          value={String(now.duration)}
          options={model.durations.map((s) => [String(s), `${s} seconds`])}
          onChange={(duration) =>
            onChange({ ...kept, duration: Number(duration) })
          }
        />
      )}
      {model.choices
        .filter((c) => !only || (only === "size" && isSize(c.field)))
        .map((choice) => (
          <PanelSelect
            key={choice.field}
            label={choice.label}
            hint={choice.hint}
            value={now.choices[choice.field]}
            options={choice.options.map((option) => [
              option,
              capitalized(option),
            ])}
            onChange={(value) =>
              onChange({
                ...kept,
                choices: { ...kept.choices, [choice.field]: value },
              })
            }
          />
        ))}
    </>
  );
}
