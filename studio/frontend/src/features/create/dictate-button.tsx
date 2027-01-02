// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useRef } from "react";

import { TooltipIconButton } from "@/components/assistant-ui/tooltip-icon-button";
import { useShortcut } from "@/features/settings/hooks/use-shortcut";
import { useDictation } from "@/features/translate/use-translate-voice";
import { useT } from "@/i18n";
import "@/i18n/en/surfaces";
import { StopIcon } from "@/lib/media-control-icons";
import { MicIcon } from "@/lib/mic-icon";
import { cn } from "@/lib/utils";

import { promptBox } from "./composer";
import { useCreateView } from "./create-store";
import { withSpoken } from "./spoken-text";

export function usePromptDictation(
  getBox: () => HTMLTextAreaElement | null,
  active = true,
) {
  const { dictating, finalizing, start, stop } = useDictation((transcript) => {
    const box = getBox();
    if (!box || box.readOnly || box.disabled) return;
    Object.getOwnPropertyDescriptor(
      HTMLTextAreaElement.prototype,
      "value",
    )?.set?.call(box, withSpoken(box.value, transcript));
    box.dispatchEvent(new Event("input", { bubbles: true }));
    box.focus({ preventScroll: true });
  });
  const setDictating = useCreateView((s) => s.setDictating);
  useEffect(() => {
    if (!dictating) return;
    setDictating(true);
    return () => setDictating(false);
  }, [dictating, setDictating]);
  useEffect(() => {
    if (!active && dictating && !finalizing) stop();
  }, [active, dictating, finalizing, stop]);
  useShortcut("startDictation", dictating ? stop : start, { enabled: active });
  return { dictating, finalizing, start, stop };
}

export function DictateButton({
  active,
  className,
}: { active: boolean; className?: string }) {
  const t = useT();
  const button = useRef<HTMLButtonElement>(null);
  const covered = useCreateView(
    (s) => Boolean(s.favorites && s.favoriteKind === null),
  ) === true;
  const { dictating, finalizing, start, stop } = usePromptDictation(
    () => promptBox(button.current),
    active && !covered,
  );
  const label = t(
    finalizing
      ? "chatComposer.cancelTranscription"
      : dictating
        ? "chatComposer.stopDictation"
        : "chatComposer.dictate",
  );
  return (
    <TooltipIconButton
      ref={button}
      type="button"
      variant="ghost"
      side="top"
      tooltip={label}
      aria-label={label}
      onClick={dictating ? stop : start}
      className={cn(
        "size-9 shrink-0 rounded-full",
        dictating ? "text-destructive" : "text-foreground",
        className,
      )}
    >
      {dictating ? (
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
