// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  formatMediaModelName,
  formatMediaTimestamp,
} from "@/lib/media-metadata";
import { cn } from "@/lib/utils";

export interface MediaMetadataOverlayProps {
  model?: string | null;
  quant?: string | null;
  createdAt?: number | string | null;
  locale?: string;
  visible: boolean;
  positioned?: boolean;
  className?: string;
}

export function MediaMetadataOverlay({
  model,
  quant,
  createdAt,
  locale,
  visible,
  positioned = true,
  className,
}: MediaMetadataOverlayProps) {
  if (!visible) {
    return null;
  }
  const modelLabel = formatMediaModelName(model, quant);
  const timeLabel = formatMediaTimestamp(createdAt, locale);
  if (!(modelLabel || timeLabel)) {
    return null;
  }

  return (
    <div
      data-testid="media-metadata-overlay"
      className={cn(
        positioned && "pointer-events-none absolute",
        "flex max-w-[min(28rem,calc(100%-2rem))] items-center gap-1.5 rounded-full bg-black/65 px-2.5 py-0.5 text-ui-11 text-white shadow-sm ring-1 ring-white/15 backdrop-blur-sm",
        className,
      )}
    >
      {modelLabel ? (
        <span
          className="min-w-0 truncate font-medium"
          title={model?.trim() || modelLabel}
        >
          {modelLabel}
        </span>
      ) : null}
      {modelLabel && timeLabel ? (
        <span aria-hidden="true" className="shrink-0 text-white/70">
          ·
        </span>
      ) : null}
      {timeLabel ? (
        <span className="shrink-0 tabular-nums text-white/80" title={timeLabel}>
          {timeLabel}
        </span>
      ) : null}
    </div>
  );
}
