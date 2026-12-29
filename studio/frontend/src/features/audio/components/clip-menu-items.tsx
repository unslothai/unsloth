// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { DiceFaces03Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

import { DropdownMenuItem } from "@/components/ui/dropdown-menu";
import { Copy01Icon } from "@/lib/copy-icon";
import type { AudioGalleryClip } from "../api";
import { type ClipSendHandlers, ClipSendToMenu } from "./clip-card";
import { MusicSendToMenuItems } from "./music-send-to";

export function ClipMenuItems({
  clip,
  handlers,
  onReuseSeed,
  onCopyText,
}: {
  clip: AudioGalleryClip;
  handlers: ClipSendHandlers;
  onReuseSeed: (seed: number) => void;
  onCopyText: (text: string) => void;
}) {
  const seed = clip.settings?.seed;
  return (
    <>
      <ClipSendToMenu handlers={handlers} />
      {typeof seed === "number" && (
        <DropdownMenuItem onClick={() => onReuseSeed(seed)}>
          <HugeiconsIcon icon={DiceFaces03Icon} strokeWidth={1.75} className="size-icon" />
          Reuse seed
        </DropdownMenuItem>
      )}
      <DropdownMenuItem onClick={() => onCopyText(clip.prompt)}>
        <HugeiconsIcon icon={Copy01Icon} strokeWidth={1.75} className="size-icon" />
        Copy text
      </DropdownMenuItem>
      <MusicSendToMenuItems clip={clip} />
    </>
  );
}
