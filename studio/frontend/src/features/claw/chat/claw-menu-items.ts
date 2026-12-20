// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Clock01Icon,
  CpuIcon,
  HelpCircleIcon,
  InformationCircleIcon,
  PencilEdit02Icon,
  PieChartIcon,
  PlayIcon,
  Pulse01Icon,
  Refresh01Icon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import { useEffect, useState } from "react";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { PauseIcon, StopIcon } from "@/lib/media-control-icons";
import { getClawJobs, listClawFiles } from "../api";
import { CLAW_COMMANDS, type ClawCommand } from "../commands";

export { CLAW_COMMANDS, type ClawCommand };

// Studio's own glyphs where it has one: New chat's pencil, Scheduled's clock, the media Stop and Pause.
export const CLAW_COMMAND_ICONS: Record<string, IconSvgElement> = {
  help: HelpCircleIcon,
  status: InformationCircleIcon,
  context: PieChartIcon,
  jobs: Clock01Icon,
  run: PlayIcon,
  pause: PauseIcon,
  resume: PlayIcon,
  delete: TrashIcon,
  heartbeat: Pulse01Icon,
  model: CpuIcon,
  stop: StopIcon,
  retry: Refresh01Icon,
  new: PencilEdit02Icon,
};

export interface ClawMention {
  kind: "job" | "file";
  name: string;
  detail: string;
}

/** Jobs and memory files the composer can @-mention, fetched each time the menu opens. */
export function useClawMentions(open: boolean): ClawMention[] {
  const [mentions, setMentions] = useState<ClawMention[]>([]);
  useEffect(() => {
    if (!open) return;
    let live = true;
    void Promise.all([getClawJobs().catch(() => null), listClawFiles().catch(() => null)]).then(([jobs, files]) => {
      if (!live) return;
      setMentions([
        ...(jobs?.jobs ?? [])
          .filter((job) => job.kind === "job")
          .map((job) => ({ kind: "job" as const, name: job.slug, detail: job.title })),
        ...(files?.files ?? []).map((file) => ({ kind: "file" as const, name: file.name, detail: "" })),
      ]);
    });
    return () => {
      live = false;
    };
  }, [open]);
  return mentions;
}
