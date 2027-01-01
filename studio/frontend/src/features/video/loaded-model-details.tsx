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

/** Takes only the room the search leaves: details that do not fit wrap out of sight, the button stays. */
export function LoadedModelDetails({ status }: { status: VideoStatus }) {
  const facts = loadedModelFacts(status);
  if (facts.length === 0) return null;
  return (
    <div
      data-testid="video-model-details"
      className="@container pointer-events-none! h-[var(--studio-chat-control-height,34px)] min-w-6 flex-1 overflow-hidden text-ui-11 leading-[var(--studio-chat-control-height,34px)]"
    >
      <div className="flex flex-wrap justify-end gap-x-3 [&>button+span]:-ml-1.5 [&>*]:pointer-events-auto">
        <Tooltip>
          <TooltipTrigger asChild={true}>
            <button
              type="button"
              aria-label="About the loaded model"
              className="my-[calc((var(--studio-chat-control-height,34px)-1.5rem)/2)] inline-flex size-6 shrink-0 cursor-help items-center justify-center rounded-full text-muted-foreground outline-none transition-colors hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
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
        {facts.map(([label, value]) => (
          <span key={label} className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap @max-[56rem]/header:hidden">
            <span className="text-muted-foreground/70">{label}</span>
            <span className="font-medium text-foreground">{value}</span>
          </span>
        ))}
      </div>
    </div>
  );
}
