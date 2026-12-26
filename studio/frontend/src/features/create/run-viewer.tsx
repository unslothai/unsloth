// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { MediaViewer } from "@/components/media-viewer";

import { StopRing } from "./composer";
import type { WallPending } from "./media-wall";

/** An empty picture of the run's shape, so the viewer sizes it like the finished one. */
const blank = (ratio: number) =>
  `data:image/svg+xml,${encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" width="${Math.round(ratio * 1000)}" height="1000"/>`)}`;

export const previewBlur = (progress: number | null, most: number) => ({
  filter: `blur(${Math.round((1 - (progress ?? 0)) * most)}px)`,
});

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
      title={noun === "image" ? "Making your picture" : "Making your video"}
      media={true}
      zoomable={false}
      keepRailRoom={keepRailRoom}
      noun={noun}
      variant="lightbox"
      actions={{}}
      footer={
        <output className="flex min-h-9 min-w-0 flex-1 items-center gap-2.5 text-ui-13 font-medium">
          <StopRing progress={tile.progress} square={false} />
          <span className="min-w-0 truncate tabular-nums">{tile.label}</span>
        </output>
      }
    >
      <span className="create-develop block size-full overflow-hidden">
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
