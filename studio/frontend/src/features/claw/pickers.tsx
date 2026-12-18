// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { type ComponentProps, type ReactElement, Suspense, lazy } from "react";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { SettingsRow } from "./settings/settings-ui";

// The picker's trigger is the composer's model chip, which takes no class: drawn here as
// SELECT_TRIGGER's filled pill (settings-ui), so it matches the selects in the rows around it.
const FILLED_CHIP =
  "[&_.composer-model-chip]:h-9! [&_.composer-model-chip]:rounded-full! [&_.composer-model-chip]:border! [&_.composer-model-chip]:border-border! [&_.composer-model-chip]:bg-background! [&_.composer-model-chip]:px-3.5! [&_.composer-model-chip]:text-sm! [&_.composer-model-chip]:font-normal! [&_.composer-model-chip]:hover:bg-accent/50! dark:[&_.composer-model-chip]:border-transparent! dark:[&_.composer-model-chip]:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]! dark:[&_.composer-model-chip]:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))]! dark:[&_.composer-model-chip[data-state=open]]:bg-[rgb(255_255_255_/_calc(0.12*var(--contrast-wash-gain,1)))]!";

// Scheduled tasks' own pickers, loaded with the pane that shows them.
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

export function ClawModelPicker(props: ComponentProps<typeof LazyModelPicker>): ReactElement {
  return (
    <Suspense fallback={<Skeleton className="h-9 w-full rounded-full" />}>
      <LazyModelPicker {...props} />
    </Suspense>
  );
}

export function ClawZonePicker(props: ComponentProps<typeof LazyZonePicker>): ReactElement {
  // Beside the label as the picker is: a full-width placeholder takes a line of its own, and the
  // row then shrinks under a section a Settings link has just scrolled to.
  return (
    <Suspense fallback={<Skeleton className="h-9 w-32 rounded-full" />}>
      <LazyZonePicker {...props} />
    </Suspense>
  );
}

/** The claw's model: the picker, what the choice means, and (once a model is chosen) the way back
 * to "Whichever model is loaded", which the picker only shows while nothing is chosen. */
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
        value ? t("claw.settings.model.hintChosen", { name }) : t("claw.settings.model.hint", { name })
      }
    >
      <div className={cn("flex min-w-0 max-w-full flex-wrap items-center justify-end gap-1 [&>button:last-child]:min-w-0", FILLED_CHIP)}>
        {value ? (
          <Button size="sm" variant="ghost" className="text-muted-foreground" onClick={() => onChange(null)} data-claw-model-reset="">
            {t("claw.settings.model.useLoaded")}
          </Button>
        ) : null}
        <ClawModelPicker value={value} onChange={onChange} />
      </div>
    </SettingsRow>
  );
}
