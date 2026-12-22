// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Clock01Icon,
  DashboardCircleIcon,
  FavouriteIcon,
  HelpCircleIcon,
  InformationCircleIcon,
  PencilEdit02Icon,
  PieChartIcon,
  Refresh01Icon,
  Scroll01Icon,
  Telescope02Icon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import { useEffect, useState } from "react";
import { TestTubeOutlineIcon, TrashIcon } from "@/lib/hugeicons-derived";
import { PauseIcon, StopIcon } from "@/lib/media-control-icons";
import { PlayGlyph } from "@/lib/play-icon";
import { listSkills } from "@/features/chat";
import { getClawJobs, getClawSettings, listClawFiles } from "../api";
import { CLAW_COMMANDS, type ClawCommand } from "../commands";

export { CLAW_COMMANDS, type ClawCommand };

// The rest have their own row in the menu or page, or need a name typed; typing / lists them all.
const IN_MENU = ["new", "retry", "stop", "model", "status", "context", "training"];
export const CLAW_MENU_COMMANDS = IN_MENU.flatMap((key) => CLAW_COMMANDS.filter((item) => item.key === key));

export const CLAW_COMMAND_ICONS: Record<string, IconSvgElement> = {
  help: HelpCircleIcon,
  status: InformationCircleIcon,
  context: PieChartIcon,
  jobs: Clock01Icon,
  run: PlayGlyph,
  pause: PauseIcon,
  resume: PlayGlyph,
  delete: TrashIcon,
  heartbeat: FavouriteIcon,
  model: DashboardCircleIcon,
  training: TestTubeOutlineIcon,
  research: Telescope02Icon,
  skills: Scroll01Icon,
  stop: StopIcon,
  retry: Refresh01Icon,
  new: PencilEdit02Icon,
};

export interface ClawMention {
  kind: "skill" | "job" | "file";
  name: string;
  detail: string;
}

export function useClawMentions(open: boolean): ClawMention[] {
  const [mentions, setMentions] = useState<ClawMention[]>([]);
  useEffect(() => {
    if (!open) return;
    let live = true;
    void Promise.all([
      getClawJobs().catch(() => null),
      listClawFiles().catch(() => null),
      listSkills().catch(() => []),
      getClawSettings().catch(() => null),
    ]).then(([jobs, files, skills, settings]) => {
      if (!live) return;
      setMentions([
        ...(settings?.skills.enabled ? skills : [])
          .filter((skill) => skill.valid && !skill.shadowed && skill.enabled && skill.user_invocable !== false)
          .map((skill) => ({ kind: "skill" as const, name: skill.name, detail: skill.description })),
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
