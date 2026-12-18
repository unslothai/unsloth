// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  formatMediaModelName,
  formatMediaTimestamp,
} from "@/lib/media-metadata";
import { cn } from "@/lib/utils";
import { Tag01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

export interface MediaMetadataOverlayProps {
  model?: string | null;
  quant?: string | null;
  createdAt?: number | string | null;
  visible: boolean;
  positioned?: boolean;
  className?: string;
}

export function MediaMetadataOverlay({
  model,
  quant,
  createdAt,
  visible,
  positioned = true,
  className,
}: MediaMetadataOverlayProps) {
  if (!visible) return null;
  const modelLabel = formatMediaModelName(model, quant);
  const timeLabel = formatMediaTimestamp(createdAt);
  if (!modelLabel && !timeLabel) return null;

  return (
    <div
      data-testid="media-metadata-overlay"
      className={cn(
        positioned && "pointer-events-none absolute",
        "flex max-w-[min(28rem,calc(100%-2rem))] items-center gap-1.5 rounded-full bg-background/80 px-2.5 py-1 text-ui-11 text-foreground shadow-lg ring-1 ring-border backdrop-blur",
        className,
      )}
    >
      {modelLabel ? (
        <span
          className="truncate font-medium"
          title={model?.trim() || modelLabel}
        >
          {modelLabel}
        </span>
      ) : null}
      {modelLabel && timeLabel ? (
        <span aria-hidden="true" className="shrink-0 text-muted-foreground">
          ·
        </span>
      ) : null}
      {timeLabel ? (
        <span className="shrink-0 text-muted-foreground tabular-nums">
          {timeLabel}
        </span>
      ) : null}
    </div>
  );
}

export interface MediaMetadataToggleButtonProps {
  pressed: boolean;
  onToggle: () => void;
  className?: string;
}

export function MediaMetadataToggleButton({
  pressed,
  onToggle,
  className,
}: MediaMetadataToggleButtonProps) {
  const label = pressed ? "Hide metadata overlay" : "Show metadata overlay";
  return (
    <Button
      type="button"
      size="icon-sm"
      variant="ghost"
      aria-pressed={pressed}
      aria-label={label}
      title={label}
      onClick={onToggle}
      className={cn(pressed && "bg-muted text-foreground", className)}
    >
      <HugeiconsIcon icon={Tag01Icon} strokeWidth={1.6} className="size-4" />
    </Button>
  );
}
