// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { VolumeHighIcon, VolumeMute02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ReactNode } from "react";

import { cn } from "@/lib/utils";
import type { RecordSound } from "../records/record-sound";
import { Wave } from "./wave";

export function PartLane({
  name,
  sound,
  length,
  off,
  loaded,
  playing,
  onToggle,
  onSeek,
  children,
}: {
  name: string;
  sound: RecordSound | null;
  length: number | null;
  off: boolean;
  loaded: boolean;
  playing: boolean;
  onToggle: () => void;
  onSeek: (seconds: number) => void;
  children?: ReactNode;
}) {
  return (
    <li className="flex min-h-13 min-w-0 items-center gap-3 rounded-[20px] bg-wash-4 py-2 pl-3.5 pr-2">
      <button
        type="button"
        aria-pressed={!off}
        title={off ? "Turn it on" : "Turn it off"}
        onClick={onToggle}
        className="-ml-1.5 flex h-9 w-32 shrink-0 cursor-pointer items-center gap-2.5 rounded-full pl-1.5 text-left outline-none focus-visible:ring-2 focus-visible:ring-ring max-sm:w-28"
      >
        <HugeiconsIcon
          icon={off ? VolumeMute02Icon : VolumeHighIcon}
          strokeWidth={1.75}
          className="size-4.5 shrink-0"
        />
        <span
          className={cn("truncate text-ui-15 font-medium", off && "opacity-45")}
        >
          {name}
        </span>
      </button>
      <Wave
        sound={sound}
        length={length}
        loaded={loaded}
        playing={playing}
        height={34}
        name={name}
        muted={off}
        onSeek={onSeek}
        className={cn("flex-1", !children && "mr-1.5")}
      />
      {children}
    </li>
  );
}
