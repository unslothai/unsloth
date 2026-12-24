// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { InformationCircleIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

import type { VideoStatus } from "./api";

export function loadedModelFacts(status: VideoStatus): Array<[label: string, value: string]> {
  const facts: Array<[string, string | null | undefined]> = [
    ["Family", status.family],
    ["Engine", status.engine],
    ["Kind", status.model_kind],
    ["Offload", status.offload_policy],
    ["Speed", status.speed_mode],
  ];
  return facts.filter((fact): fact is [string, string] => Boolean(fact[1]));
}

export function LoadedModelDetails({ status }: { status: VideoStatus }) {
  const facts = loadedModelFacts(status);
  if (facts.length === 0) return null;
  return (
    <div
      data-testid="video-model-details"
      className="pointer-events-auto col-start-1 mt-[var(--studio-chat-header-padding-top,11px)] flex h-[var(--studio-chat-control-height,34px)] min-w-0 items-center gap-1.5 overflow-hidden pl-2 text-ui-11"
    >
      <Tooltip>
        <TooltipTrigger asChild={true}>
          <button
            type="button"
            aria-label="About the loaded model"
            className="inline-flex size-6 shrink-0 cursor-help items-center justify-center rounded-full text-muted-foreground outline-none transition-colors hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
          >
            <HugeiconsIcon icon={InformationCircleIcon} strokeWidth={1.75} className="size-3.5" />
          </button>
        </TooltipTrigger>
        <TooltipContent side="bottom">
          <span className="grid grid-cols-[auto_auto] gap-x-3 gap-y-0.5">
            {facts.map(([label, value]) => (
              <span key={label} className="contents">
                <span className="opacity-70">{label}</span>
                <span className="font-medium">{value}</span>
              </span>
            ))}
          </span>
        </TooltipContent>
      </Tooltip>
      <div className="flex h-full min-w-0 flex-1 flex-wrap content-start gap-x-3 overflow-hidden leading-[var(--studio-chat-control-height,34px)]">
        {/* Takes the first line, so a first fact too wide for it wraps out of sight like the others. */}
        <span aria-hidden={true} className="-mr-3 h-full w-0" />
        {facts.map(([label, value]) => (
          <span key={label} className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap">
            <span className="text-muted-foreground/70">{label}</span>
            <span className="font-medium text-foreground">{value}</span>
          </span>
        ))}
      </div>
    </div>
  );
}
