// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

/** Reset beside a page or section title; absent until something differs from the defaults. */
export function SettingsResetButton({
  pristine,
  onReset,
  label,
  size,
  variant = "outline",
  className,
}: {
  pristine: boolean;
  onReset: () => void;
  label: string;
  /** "sm" beside a section heading; the default beside a page title. */
  size?: "sm";
  variant?: "outline" | "ghost";
  className?: string;
}) {
  if (pristine) return null;
  return (
    <Button
      type="button"
      variant={variant}
      size={size}
      onClick={onReset}
      className={cn("shrink-0 rounded-xl", className)}
    >
      {label}
    </Button>
  );
}
