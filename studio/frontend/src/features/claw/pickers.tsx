// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { ReloadIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { type ComponentProps, type ReactElement, Suspense, lazy, useEffect } from "react";
import { useComposerModelPickerSource } from "@/components/assistant-ui/composer-model-picker/context";
import { Skeleton } from "@/components/ui/skeleton";
import { isExternalModelId, useChatRuntimeStore } from "@/features/chat";
import { useT } from "@/i18n";
import { FilterHorizontalCircleIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";
import { modelLabel } from "./chat/claw-state";
import { showAgentRunSettings } from "./chat/panel-room";
import { SettingsRow } from "./settings/settings-ui";
import { refreshClawStatus, useClawStore } from "./store";

// The chip drops its name in any container under 36rem, as the message box needs; a settings row has room.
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

/** Ejects as Chat does: this page sits inside Chat's own picker source. */
export function ClawModelPicker(props: ComponentProps<typeof LazyModelPicker>): ReactElement {
  const t = useT();
  const chat = useComposerModelPickerSource() ?? undefined;
  const resident = useChatRuntimeStore((state) => state.loadedModels);
  // biome-ignore lint/correctness/useExhaustiveDependencies: a model loaded or ejected is the refetch trigger.
  useEffect(() => void refreshClawStatus(), [resident]);
  const loaded = useClawStore((state) => {
    const model = state.status?.model;
    return model && model.state !== "none" ? modelLabel(model.name ?? model.id) : null;
  });
  return (
    <Suspense fallback={<Skeleton className="h-9 w-full rounded-full" />}>
      <LazyModelPicker placeholder={loaded || t("studio.modelPicker.selectModel")} ejects={chat} {...props} />
    </Suspense>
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
}: {
  value: string | null;
  onChange: (model: string | null) => void;
  name: string;
}): ReactElement {
  const t = useT();
  return (
    <SettingsRow
      label={t("claw.settings.model.label")}
      description={
        value ? (
          <button
            type="button"
            onClick={() => onChange(null)}
            className="cursor-pointer text-start underline decoration-muted-foreground/40 underline-offset-3 transition-colors hover:text-foreground hover:decoration-current"
            data-claw-row-action="model-reset"
          >
            {t("claw.settings.model.useLoaded")}
          </button>
        ) : (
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

const FOOT_ROW =
  "flex h-[calc(32px*var(--ui-space-scale,1))] w-full cursor-pointer items-center gap-2.5 rounded-full px-3 text-start text-ui-14 outline-none transition-colors hover:bg-sidebar-accent focus-visible:bg-sidebar-accent disabled:cursor-default disabled:opacity-50 disabled:hover:bg-transparent max-md:h-10";

/** What the message box's picker adds: everything about the model in the one place it is chosen. */
export function ClawPickerFoot({
  model,
  onReset,
  close,
}: {
  model: string | null;
  onReset: () => void;
  close: () => void;
}): ReactElement {
  const t = useT();
  const running = useClawStore((state) => state.status?.model?.id);
  const cloud = isExternalModelId(model ?? running);
  const row = (icon: IconSvgElement, label: string, run: () => void, rest?: ComponentProps<"button">) => (
    <button
      type="button"
      className={FOOT_ROW}
      onClick={() => {
        close();
        run();
      }}
      {...rest}
    >
      <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-4 shrink-0" />
      <span className="truncate">{label}</span>
    </button>
  );
  return (
    <>
      {model
        ? row(ReloadIcon, t("claw.settings.model.useLoaded"), onReset, {
            "data-claw-row-action": "model-reset",
          } as ComponentProps<"button">)
        : null}
      {row(FilterHorizontalCircleIcon, t("runSettings.title"), showAgentRunSettings, {
        disabled: cloud,
        title: cloud ? t("claw.actions.runSettingsCloud") : undefined,
        "data-claw-run-settings": "",
      } as ComponentProps<"button">)}
    </>
  );
}
