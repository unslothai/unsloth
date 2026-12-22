// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { type ComponentProps, type ReactElement, Suspense, lazy } from "react";
import { Skeleton } from "@/components/ui/skeleton";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { modelLabel } from "./chat/claw-state";
import { SettingsRow } from "./settings/settings-ui";
import { useClawStore } from "./store";

const FILLED_CHIP =
  "[&_.composer-model-chip]:h-9! [&_.composer-model-chip]:rounded-full! [&_.composer-model-chip]:border! [&_.composer-model-chip]:border-border! [&_.composer-model-chip]:bg-background! [&_.composer-model-chip]:px-3! [&_.composer-model-chip]:justify-between! [&_.composer-model-chip>svg:last-child]:ml-auto! [&_.composer-model-chip]:text-sm! [&_.composer-model-chip]:font-normal! [&_.composer-model-chip]:hover:bg-accent/50! dark:[&_.composer-model-chip]:border-transparent! dark:[&_.composer-model-chip]:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]! dark:[&_.composer-model-chip]:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))]! dark:[&_.composer-model-chip[data-state=open]]:bg-[rgb(255_255_255_/_calc(0.12*var(--contrast-wash-gain,1)))]!";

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

/** With no model chosen, the chip names the model Studio has loaded, or asks for one. */
export function ClawModelPicker(props: ComponentProps<typeof LazyModelPicker>): ReactElement {
  const t = useT();
  const loaded = useClawStore((state) => {
    const model = state.status?.model;
    return model && model.state !== "none" ? modelLabel(model.name ?? model.id) : null;
  });
  return (
    <Suspense fallback={<Skeleton className="h-9 w-full rounded-full" />}>
      <LazyModelPicker placeholder={loaded || t("studio.modelPicker.selectModel")} {...props} />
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
      description={t("claw.settings.model.hint", { name })}
      action={
        value ? { label: t("claw.settings.model.useLoaded"), onClick: () => onChange(null), id: "model-reset", icon: Cancel01Icon } : undefined
      }
      field={true}
    >
      <div className={cn("flex min-w-0 max-w-full items-center [&>*]:min-w-0 [&>*]:flex-1", FILLED_CHIP)}>
        <ClawModelPicker value={value} onChange={onChange} />
      </div>
    </SettingsRow>
  );
}
