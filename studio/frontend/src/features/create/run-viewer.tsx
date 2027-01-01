// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { MediaViewer } from "@/components/media-viewer";

import { StopRing } from "./composer";
import type { WallPending } from "./media-wall";

const blank = (ratio: number) =>
  `data:image/svg+xml,${encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" width="${Math.round(ratio * 1000)}" height="1000"/>`)}`;

export const previewBlur = (progress: number | null, most: number) => ({
  filter: `blur(${Math.round((1 - (progress ?? 0)) * most)}px)`,
});

export function runText({ label, run, steps, left, progress }: Omit<WallPending, "id" | "ratio">): string {
  if (steps) return [run, `Step ${steps[0]} of ${steps[1]}`, left].filter(Boolean).join(" · ");
  const part = progress !== null && progress < 1 && !label.includes("%") ? `${Math.round(progress * 100)}%` : null;
  return [run, label.replace(" \u2022 ", " · "), part].filter(Boolean).join(" · ");
}

export function RunViewer({
  tile,
  noun,
  keepRailRoom,
  onClose,
}: {
  tile: WallPending;
  noun: "image" | "video";
  keepRailRoom: boolean;
  onClose: () => void;
}) {
  return (
    <MediaViewer
      open={true}
      onOpenChange={onClose}
      title={noun === "image" ? "Making your image" : "Making your video"}
      media={true}
      zoomable={false}
      keepRailRoom={keepRailRoom}
      noun={noun}
      variant="lightbox"
      actions={{}}
      footer={
        <output className="flex min-h-9 min-w-0 flex-1 items-center gap-2.5 text-ui-13 font-medium">
          <StopRing progress={tile.progress} square={false} />
          <span className="min-w-0 truncate tabular-nums">{runText(tile)}</span>
        </output>
      }
    >
      <span
        data-covered={tile.preview ? "" : undefined}
        className="create-develop block size-full overflow-hidden"
      >
        <img
          src={tile.preview ?? blank(tile.ratio)}
          alt=""
          draggable={false}
          style={tile.preview ? previewBlur(tile.progress, 24) : undefined}
          className="size-full scale-105 object-cover transition-[filter] duration-500"
        />
      </span>
    </MediaViewer>
  );
}
