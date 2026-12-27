// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useLocale } from "@/i18n";
import {
  type GalleryTimestampInput,
  buildGalleryMetadataDisplay,
} from "@/lib/gallery-metadata";
import { useCurrentDay, useTimeFormat } from "@/lib/time-format";
import { cn } from "@/lib/utils";

export function GalleryItemMetadata({
  model,
  modelLabel,
  createdAt,
  prefix,
  suffix,
  extraTitle,
  layout = "tile",
  visible = true,
  className,
}: {
  model?: string | null;
  modelLabel?: string | null;
  createdAt?: GalleryTimestampInput;
  prefix?: string | null;
  suffix?: string | null;
  extraTitle?: string | null;
  layout?: "tile" | "inline";
  visible?: boolean;
  className?: string;
}) {
  const locale = useLocale();
  useTimeFormat();
  useCurrentDay(visible && createdAt != null);

  const display = buildGalleryMetadataDisplay({
    model,
    modelLabel,
    createdAt,
    extraTitle,
    locale,
  });

  if (layout === "inline") {
    const parts = [
      prefix?.trim(),
      visible ? display.modelText : null,
      visible ? display.timeText : null,
      suffix?.trim(),
    ].filter((part): part is string => Boolean(part));

    if (parts.length === 0) {
      return null;
    }

    const fallbackTitle = extraTitle?.trim() || undefined;
    return (
      <span
        data-gallery-metadata=""
        title={visible ? display.title : fallbackTitle}
        className={cn(
          "truncate text-ui-11p5 tabular-nums text-muted-foreground",
          className,
        )}
      >
        {parts.join(" · ")}
      </span>
    );
  }

  if (!(visible && display.hasContent)) {
    return null;
  }

  return (
    <div
      data-gallery-metadata=""
      title={display.title}
      className={cn(
        "mt-1 flex w-full min-w-0 flex-col px-0.5 text-left text-ui-10 leading-tight text-muted-foreground",
        className,
      )}
    >
      {display.modelText ? (
        <span className="truncate font-medium text-foreground/80">
          {display.modelText}
        </span>
      ) : null}
      {display.timeText ? (
        <span className="truncate tabular-nums text-muted-foreground">
          {display.timeText}
        </span>
      ) : null}
    </div>
  );
}
