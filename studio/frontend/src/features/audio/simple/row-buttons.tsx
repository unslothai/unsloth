// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

import { SegmentedControl } from "@/components/segmented-control";
import { TooltipIconButton } from "@/components/assistant-ui/tooltip-icon-button";
import { StopIcon } from "@/lib/media-control-icons";
import { MicIcon } from "@/lib/mic-icon";
import { cn } from "@/lib/utils";
import { recordingSupported } from "../hooks/use-audio-source";
import type { SimpleTool } from "./jobs";
import { ICON } from "./look";
import { pairOf, tabOf } from "./tools";

export function AddButton({
  label,
  disabled,
  onClick,
}: { label: string; disabled?: boolean; onClick: () => void }) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      disabled={disabled}
      onClick={onClick}
      className={cn(ICON, "text-foreground [&_svg]:size-5.5")}
    >
      <HugeiconsIcon icon={PlusSignIcon} strokeWidth={1.75} />
    </button>
  );
}

export function SideSwitch({
  tool,
  over = false,
  onPick,
}: {
  tool: SimpleTool;
  over?: boolean;
  onPick: (tool: SimpleTool) => void;
}) {
  const pair = pairOf(tool);
  if (!pair) return null;
  const side = ({ id, label, icon }: (typeof pair)[number]) => ({
    value: id,
    label: (
      <span title={label} className="flex items-center gap-1.5 whitespace-nowrap text-ui-13">
        <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-4 shrink-0" />
        <span
          className={
            over
              ? undefined
              : tabOf(tool) === "speak"
                ? "@max-[33rem]/composer:sr-only"
                : "@max-[37rem]/composer:sr-only"
          }
        >
          {label}
        </span>
      </span>
    ),
  });
  return (
    <SegmentedControl
      ariaLabel="What to do"
      value={tool}
      options={[side(pair[0]), side(pair[1])]}
      onValueChange={onPick}
      className={
        cn(
          "w-max justify-self-start [&>label]:flex-none",
          over
            ? "@min-[30rem]/composer:hidden!"
            : "h-9 shrink-0 @max-[30rem]/composer:hidden! [&_label>span:last-child]:px-2.5",
        )
      }
    />
  );
}

export function RecordButton({
  recording,
  disabled,
  onStart,
  onStop,
}: {
  recording: boolean;
  disabled?: boolean;
  onStart: () => void;
  onStop: () => void;
}) {
  if (!recordingSupported()) return null;
  const label = recording ? "Stop recording" : "Record";
  return (
    <TooltipIconButton
      type="button"
      variant="ghost"
      side="top"
      tooltip={label}
      aria-label={label}
      disabled={disabled}
      onClick={recording ? onStop : onStart}
      className={cn(
        "size-9 shrink-0 rounded-full",
        recording ? "text-destructive" : "text-foreground",
      )}
    >
      {recording ? (
        <HugeiconsIcon
          icon={StopIcon}
          className="composer-glyph-snap size-3.5 animate-pulse fill-current"
        />
      ) : (
        <MicIcon className="size-4.5" />
      )}
    </TooltipIconButton>
  );
}
