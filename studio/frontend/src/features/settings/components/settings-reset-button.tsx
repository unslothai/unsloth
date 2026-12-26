// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

export function SettingsResetButton({
  pristine,
  onReset,
  label,
  size,
  className,
}: {
  pristine: boolean;
  onReset: () => void;
  label: string;
  /** For section headings. */
  size?: "sm";
  className?: string;
}) {
  if (pristine) return null;
  return (
    <Button
      type="button"
      variant="outline"
      size={size}
      onClick={onReset}
      className={cn("shrink-0 rounded-xl", className)}
    >
      {label}
    </Button>
  );
}
