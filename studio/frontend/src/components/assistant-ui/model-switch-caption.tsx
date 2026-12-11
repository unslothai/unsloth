// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { RecordedModelMark } from "@/components/assistant-ui/composer-model-picker/composer-model-picker";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import {
  customProviderDisplayName,
  parseExternalModelId,
  useChatRuntimeStore,
  useExternalProvidersStore,
} from "@/features/chat";
import {
  type ModelStamp,
  type ModelSwitch,
  modelSwitchRows,
} from "@/features/chat/model-switch";
import { cn } from "@/lib/utils";
import { useAuiState } from "@assistant-ui/react";
import { ArrowRight02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { FC } from "react";

type StampDisplay = {
  label: string;
  providerType?: string;
  providerName: string;
};

function stampDisplay(
  stamp: ModelStamp,
  other: ModelStamp,
  models: readonly { id: string; name?: string }[],
  providers: readonly {
    id: string;
    name?: string;
    providerType?: string | null;
  }[],
): StampDisplay {
  const external = parseExternalModelId(stamp.modelId);
  const provider = external
    ? providers.find((candidate) => candidate.id === external.providerId)
    : undefined;
  const name =
    external?.modelId ??
    stamp.label ??
    models.find((model) => model.id === stamp.modelId)?.name ??
    stamp.modelId.split(/[\\/]/).pop() ??
    stamp.modelId;
  // Same model, another quant: the name alone would read as no change.
  const quant =
    stamp.modelId === other.modelId && stamp.ggufVariant
      ? stamp.ggufVariant
      : null;
  const providerType = external
    ? (provider?.providerType ?? stamp.providerType)
    : undefined;
  // Only custom presets have a display name here; a built-in type would show as its raw id.
  const typeName = customProviderDisplayName(providerType);
  return {
    label: quant ? `${name} ${quant}` : name,
    providerType: providerType ?? undefined,
    // Decided here, not from what the reply stored: older replies wrote "Local model", stamped ones nothing.
    providerName: external
      ? (provider?.name ??
        stamp.providerName ??
        (typeName === providerType ? "External provider" : typeName))
      : "Local model",
  };
}

function useSwitchDisplays(change: ModelSwitch): [StampDisplay, StampDisplay] {
  const models = useChatRuntimeStore((s) => s.models);
  const providers = useExternalProvidersStore((s) => s.providers);
  const from = stampDisplay(change.from, change.to, models, providers);
  const to = stampDisplay(change.to, change.from, models, providers);
  // One model on two connections would read "gpt-5 -> gpt-5": name the connections.
  if (from.label === to.label && from.providerName !== to.providerName) {
    return [
      { ...from, label: `${from.label} (${from.providerName})` },
      { ...to, label: `${to.label} (${to.providerName})` },
    ];
  }
  return [from, to];
}

const Side: FC<{ modelId: string; display: StampDisplay }> = ({
  modelId,
  display: { label, providerType, providerName },
}) => (
  // A button only so the keyboard reaches the tooltip; the native title flickered between the mark and the name.
  <Tooltip>
    <TooltipTrigger asChild={true}>
      <button
        type="button"
        className="flex min-w-0 cursor-default! items-center gap-1.5 rounded-sm focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
      >
        <RecordedModelMark
          modelId={modelId}
          label={label}
          providerType={providerType}
          providerName={providerName}
        />
        <span className="min-w-0 truncate">{label}</span>
      </button>
    </TooltipTrigger>
    <TooltipContent side="top" sideOffset={6} className="tooltip-compact">
      {label.endsWith(`(${providerName})`)
        ? label
        : `${label} · ${providerName}`}
    </TooltipContent>
  </Tooltip>
);

const Caption: FC<{ change: ModelSwitch; align: "start" | "end" }> = ({
  change,
  align,
}) => {
  const [from, to] = useSwitchDisplays(change);
  return (
    <div
      data-model-switch=""
      className={cn(
        "flex w-full min-w-0 max-w-[80%] items-center gap-2 text-ui-13 text-muted-foreground",
        align === "end" ? "justify-end self-end" : "justify-start self-start",
      )}
    >
      <span className="sr-only">Model switched from</span>
      <Side modelId={change.from.modelId} display={from} />
      <HugeiconsIcon
        icon={ArrowRight02Icon}
        strokeWidth={1.75}
        aria-hidden={true}
        className="size-3.5 shrink-0 opacity-70 rtl:-scale-x-100"
      />
      <span className="sr-only">to</span>
      <Side modelId={change.to.modelId} display={to} />
    </div>
  );
};

/** Over the user message whose reply came from another model than the reply before it. */
export const ModelSwitchCaption: FC<{ align?: "start" | "end" }> = ({
  align = "end",
}) => {
  const change = useAuiState(
    ({ thread, message }) =>
      modelSwitchRows(thread.messages).get(message.id) ?? null,
  );
  return change ? <Caption change={change} align={align} /> : null;
};
