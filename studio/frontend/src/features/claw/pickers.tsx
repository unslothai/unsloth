// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { type ComponentProps, type ReactElement, Suspense, lazy, useEffect, useMemo, useRef } from "react";
import { useComposerModelPickerSource } from "@/components/assistant-ui/composer-model-picker/context";
import { Skeleton } from "@/components/ui/skeleton";
import {
  connectionModelLabel,
  isExternalModelId,
  parseExternalModelId,
  useChatRuntimeStore,
  useExternalProvidersStore,
} from "@/features/chat";
import { toast } from "@/lib/toast";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { getClawJobs } from "./api";
import { modelLabel } from "./chat/claw-state";
import { showAgentRunSettings } from "./chat/panel-room";
import { SettingsRow } from "./settings/settings-ui";
import { refreshClawStatus, useClawStore } from "./store";

const FILLED_CHIP =
  "[&_.composer-model-chip]:w-full! [&_.composer-model-chip]:gap-1! [&_.composer-model-chip]:after:hidden! [&_.composer-model-chip_.unsloth-thinking-label]:block! [&_.composer-model-chip]:h-9! [&_.composer-model-chip]:rounded-full! [&_.composer-model-chip]:border! [&_.composer-model-chip]:border-border! [&_.composer-model-chip]:bg-background! [&_.composer-model-chip]:px-2.5! [&_.composer-model-chip]:justify-between! [&_.composer-model-chip>svg:last-child]:ml-auto! [&_.composer-model-chip]:text-sm! [&_.composer-model-chip]:font-normal! [&_.composer-model-chip]:hover:bg-accent/50! dark:[&_.composer-model-chip]:border-transparent! dark:[&_.composer-model-chip]:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]! dark:[&_.composer-model-chip]:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))]! dark:[&_.composer-model-chip[data-state=open]]:bg-[rgb(255_255_255_/_calc(0.12*var(--contrast-wash-gain,1)))]!";

const LazyModelPicker = lazy(() =>
  import("@/features/scheduled-tasks/task-model-picker").then((module) => ({
    default: module.TaskModelPicker,
  })),
);
const LazyZonePicker = lazy(() =>
  import("@/features/scheduled-tasks/zone-picker").then((module) => ({
    default: module.ZonePicker,
  })),
);

export function ClawModelPicker({
  inMessageBox = false,
  ...props
}: ComponentProps<typeof LazyModelPicker> & { inMessageBox?: boolean }): ReactElement {
  const t = useT();
  const chat = useComposerModelPickerSource() ?? undefined;
  const resident = useChatRuntimeStore((state) => state.loadedModels);
  // biome-ignore lint/correctness/useExhaustiveDependencies: a model loaded or ejected is the refetch trigger.
  useEffect(() => void refreshClawStatus(), [resident]);
  const loaded = useClawStore((state) => {
    const model = state.status?.model;
    return model && model.state !== "none" ? modelLabel(model.name ?? model.id) : null;
  });
  const serving = useClawStore((state) => {
    const model = state.status?.model;
    return model ? `${model.state}:${model.name}:${model.variant}` : null;
  });
  const loading = useClawStore((state) => state.status?.model.state === "loading");
  const rereadModels = useRef(chat?.onModelsChange);
  rereadModels.current = chat?.onModelsChange;
  const seen = useRef(serving);
  useEffect(() => {
    if (seen.current === serving) return;
    if (seen.current !== null && !loading) rereadModels.current?.();
    seen.current = serving;
  }, [serving, loading]);
  const { value } = props;
  // Its settings are the agent's Run settings, not the box Chat keeps for a connected model.
  const connectedSettings = useMemo(
    () => (value && isExternalModelId(value) ? { id: value, open: showAgentRunSettings } : null),
    [value],
  );
  return (
    <Suspense fallback={<Skeleton className="h-9 w-full rounded-full" />}>
      <LazyModelPicker
        placeholder={loaded || t("studio.modelPicker.selectModel")}
        ejects={chat}
        chevron={!(inMessageBox && (value || loaded))}
        loading={loading}
        connectedSettings={connectedSettings}
        {...props}
      />
    </Suspense>
  );
}

/** The name the owner knows, with the connection it comes through. */
export function useModelName(model: string | null | undefined): string {
  const providers = useExternalProvidersStore((state) => state.providers);
  if (!model) return "";
  const parsed = parseExternalModelId(model);
  if (!parsed) return modelLabel(model);
  const provider = providers.find((item) => item.id === parsed.providerId);
  const name = provider ? connectionModelLabel(provider.providerType, parsed.modelId) : parsed.modelId;
  return provider ? `${name} (${provider.name})` : name;
}

export function useIsCloudModel(model: string | null): boolean {
  return isExternalModelId(model);
}

/** Saves the agent's own model. Moving to a cloud one says so when jobs follow it there. */
export function useAgentModelPick(
  current: string | null,
  save: (patch: { model: string | null }) => Promise<boolean>,
): (model: string | null) => void {
  const t = useT();
  return (model) => {
    void save({ model }).then(async (saved) => {
      if (!saved || isExternalModelId(current) || !isExternalModelId(model)) return;
      const work = await getClawJobs().catch(() => null);
      const follows =
        work?.jobs.some((job) => job.enabled && !job.finished && !job.model) ||
        (work?.heartbeat.enabled && !work.heartbeat.model);
      if (follows) toast.info(t("claw.composer.cloudJobs"));
    });
  };
}

function useSameAsAgent(): string {
  const t = useT();
  const model = useClawStore((state) => state.status?.model.id ?? state.status?.model.name ?? null);
  const name = model ? (parseExternalModelId(model)?.modelId ?? modelLabel(model)) : "";
  return name ? t("claw.jobs.sameModelNamed", { model: name }) : t("claw.jobs.sameModel");
}

/** A job's or the heartbeat's model: null follows the agent. */
export function ClawModelChoice({
  value,
  onChange,
  disabled,
}: {
  value: string | null;
  onChange: (model: string | null) => void;
  disabled?: boolean;
}): ReactElement {
  const same = useSameAsAgent();
  const choose = useRef(onChange);
  choose.current = onChange;
  const first = useMemo(
    () => ({ label: same, selected: value === null, onPick: () => choose.current(null) }),
    [same, value],
  );
  return (
    <div className="flex min-w-0 max-w-full items-center justify-end [&>button:first-child]:min-w-0">
      <Suspense fallback={<Skeleton className="h-9 w-32 rounded-full" />}>
        <LazyModelPicker
          value={value}
          onChange={onChange}
          disabled={disabled}
          placeholder={same}
          first={first}
          connectedSettings={null}
        />
      </Suspense>
    </div>
  );
}

export const MODEL_GONE_TEXT = "text-amber-700 dark:text-amber-400";

/** Shown where a saved model can no longer run. */
export function ModelGone({ model, className }: { model: string | null; className?: string }): ReactElement {
  const t = useT();
  const name = useModelName(model);
  return (
    <p role="status" className={cn("text-ui-13", MODEL_GONE_TEXT, className)} data-claw-model-gone="">
      {t("claw.jobs.modelGone", { model: name })}
    </p>
  );
}

export function ClawZonePicker(props: ComponentProps<typeof LazyZonePicker>): ReactElement {
  return (
    <Suspense fallback={<Skeleton className="h-9 w-32 rounded-full" />}>
      <LazyZonePicker {...props} />
    </Suspense>
  );
}

export function ClawModelRow({
  value,
  onChange,
  name,
  gone = false,
}: {
  value: string | null;
  onChange: (model: string | null) => void;
  name: string;
  gone?: boolean;
}): ReactElement {
  const t = useT();
  return (
    <SettingsRow
      label={t("claw.settings.model.label")}
      description={
        gone ? (
          <span className={MODEL_GONE_TEXT}>{t("claw.jobs.modelMissing")}</span>
        ) : isExternalModelId(value) ? undefined : (
          t("claw.settings.model.hint", { name })
        )
      }
      field={true}
    >
      <div className={cn("flex min-w-0 max-w-full items-center [&>*]:min-w-0 [&>*]:flex-1", FILLED_CHIP)}>
        <ClawModelPicker value={value} onChange={onChange} />
      </div>
    </SettingsRow>
  );
}
