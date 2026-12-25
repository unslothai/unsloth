// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { InfoHint } from "@/components/ui/info-hint";
import { COMPOSER_INPUT } from "@/features/create";
import { useSettingsDialogStore } from "@/features/settings";
import { cn } from "@/lib/utils";
import { type ReactNode, createContext, useContext } from "react";
import { createPortal } from "react-dom";
import { FieldLabel, FieldTag } from "./field";

/** The chips' place on the prompt bar's last row, which the open tool fills. */
export const ComposerChipsSlot = createContext<HTMLElement | null>(null);

export function ComposerChips({ children }: { children: ReactNode }) {
  const slot = useContext(ComposerChipsSlot);
  return slot ? createPortal(children, slot) : null;
}

const NOT_DOWNLOADED = /is not downloaded yet/;

export const COMPOSER_FIELD_INPUT = cn(
  COMPOSER_INPUT,
  "max-h-40 min-h-6 !px-0 !py-0 !text-ui-14 !leading-relaxed",
);

export function ComposerField({
  htmlFor,
  label,
  tag,
  hint,
  action,
  children,
}: {
  htmlFor: string;
  label: string;
  tag?: string;
  hint?: string;
  action?: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="create-rise grid min-w-0 content-start gap-1.5 rounded-[20px] bg-wash-5 px-3.5 py-2.5">
      <div className="flex min-w-0 items-center justify-between gap-3">
        <span className="flex min-w-0 items-center gap-1">
          <FieldLabel
            htmlFor={htmlFor}
            className="truncate text-ui-12 font-medium text-muted-foreground"
          >
            {label}
            {tag ? <FieldTag>{tag}</FieldTag> : null}
          </FieldLabel>
          {hint ? <InfoHint>{hint}</InfoHint> : null}
        </span>
        {action}
      </div>
      {children}
    </div>
  );
}

export const COMPOSER_FIELD_ACTION =
  "h-auto shrink-0 gap-1 px-0 py-0 text-ui-12 text-muted-foreground hover:bg-transparent hover:text-foreground dark:hover:bg-transparent [&_svg]:size-3.5";

/** Why the words were not filled in. A missing model is fetched in Settings, so trying again would not help. */
export function TranscriberError({
  error,
  onRetry,
}: { error: string | null; onRetry: () => void }) {
  if (!error) return null;
  const missing = NOT_DOWNLOADED.test(error);
  return (
    <p
      role="alert"
      className={cn(
        "text-ui-12 leading-snug",
        missing ? "text-muted-foreground" : "text-destructive",
      )}
    >
      {missing
        ? "Type the words, or get a speech-to-text model to fill them in."
        : error}{" "}
      <Button
        type="button"
        variant="link"
        className="h-auto p-0 text-ui-12 font-medium text-foreground underline decoration-foreground/25 underline-offset-2"
        onClick={
          missing
            ? () => useSettingsDialogStore.getState().openDialog("voice")
            : onRetry
        }
      >
        {missing ? "Get one" : "Try again"}
      </Button>
    </p>
  );
}
