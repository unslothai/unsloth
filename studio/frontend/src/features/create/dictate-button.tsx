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

import { useCreateView } from "./create-store";
import { withSpoken } from "./spoken-text";

const promptOf = (button: HTMLElement | null) =>
  button
    ?.closest(".create-composer")
    ?.querySelector<HTMLTextAreaElement>("textarea:not(:disabled)") ?? null;

/** Chat's microphone: what is said goes to the end of the prompt bar's first box. */
export function DictateButton({
  active,
  className,
}: { active: boolean; className?: string }) {
  const t = useT();
  const button = useRef<HTMLButtonElement>(null);
  const { dictating, finalizing, start, stop } = useDictation((transcript) => {
    const box = promptOf(button.current);
    if (!box || box.readOnly) return;
    // Through the box itself, so each page's own state takes it as typing.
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
  // The page stays mounted when left, and must not keep listening.
  useEffect(() => {
    if (!active && dictating && !finalizing) stop();
  }, [active, dictating, finalizing, stop]);
  useShortcut("startDictation", dictating ? stop : start, { enabled: active });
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
        <MicIcon className="unsloth-dictate-icon size-6" />
      )}
    </TooltipIconButton>
  );
}
