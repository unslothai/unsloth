// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { X } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";

import { useT } from "@/i18n";

import type { MoreClip } from "./more-clips";
import { queuedVideoLabel } from "./video-queue";

export function VideoQueuePanel({
  clips,
  onCancel,
  onCancelAll,
}: {
  clips: MoreClip[];
  onCancel: (clip: MoreClip) => void;
  onCancelAll: () => void;
}) {
  const t = useT();
  if (clips.length === 0) return null;
  const stoppable = clips.filter((clip) => !clip.late).length;
  const waiting = clips.filter((clip) => clip.status === "waiting").length;
  return (
    <div className="mx-4 mb-2 rounded-lg border bg-muted/30 text-xs" data-testid="video-queue-panel">
      <div className="flex items-center justify-between px-3 pt-2 pb-1">
        <span className="font-medium">
          {waiting > 0 ? `Queue · ${waiting} waiting` : `${clips.length}${stoppable > 0 ? " more" : ""} in progress`}
        </span>
        {stoppable > 0 && (
          <Button variant="ghost" size="sm" className="h-6 px-2 text-xs" onClick={onCancelAll}>
            {stoppable > 1 ? `Cancel all ${stoppable}` : "Cancel"}
          </Button>
        )}
      </div>
      <ol className="max-h-48 overflow-y-auto pb-1">
        {clips.map((clip) => {
          const label = clip.status === "rendering" ? "Stop this clip" : "Remove from queue";
          return (
            <li key={clip.videoId} className="flex items-center gap-2 px-3 py-1" data-status={clip.status}>
              <span className="flex w-4 shrink-0 justify-center text-muted-foreground">
                {clip.status === "rendering" ? <Spinner className="size-3" /> : (clip.position ?? "·")}
              </span>
              <div className="min-w-0 flex-1">
                <div className="truncate" title={clip.prompt ?? undefined}>
                  {clip.prompt || "Untitled clip"}
                </div>
                <div className="text-muted-foreground tabular-nums">
                  {clip.late ? t("clipStop.coming") : clip.stopping ? "Stopping…" : clip.status === "rendering" ? (clip.provider ? `${clip.provider} is making it` : "Rendering") : queuedVideoLabel(clip.position, clip.etaSeconds)}
                </div>
              </div>
              {!clip.late && (
                <Button
                  variant="ghost"
                  size="icon"
                  className="size-6 shrink-0 pointer-coarse:size-10"
                  aria-label={`${label}: ${clip.prompt || "Untitled clip"}`}
                  title={label}
                  disabled={clip.stopping}
                  onClick={() => onCancel(clip)}
                >
                  <X className="size-3.5" />
                </Button>
              )}
            </li>
          );
        })}
      </ol>
    </div>
  );
}
