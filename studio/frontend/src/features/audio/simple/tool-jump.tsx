// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Cancel01Icon, GridViewIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useRef, useState } from "react";

import {
  Command,
  CommandEmpty,
  CommandInput,
  CommandItem,
  CommandList,
} from "@/components/ui/command";
import { Dialog, DialogContent, DialogTitle } from "@/components/ui/dialog";
import { useShortcut, useShortcutLabel } from "@/features/settings";
import { MODAL_SURFACE, hasTrackedSurface } from "@/lib/surface-registry";
import { ALL_AUDIO_TOOLS, type AudioIntentId, matchesTool } from "./tools";

const OPEN_MODAL = '[role="dialog"][data-state="open"], [role="alertdialog"][data-state="open"]';

export function ToolJump({
  active,
  current,
  onPick,
}: {
  active: boolean;
  current: AudioIntentId;
  onPick: (id: AudioIntentId) => void;
}) {
  const [open, setOpen] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const opener = useRef<HTMLElement | null>(null);
  const chord = useShortcutLabel("openAudioTools");
  const show = () => {
    opener.current = document.activeElement as HTMLElement | null;
    setOpen(true);
  };
  if (!active && open) setOpen(false);

  useShortcut("openAudioTools", () => (open ? setOpen(false) : show()), {
    enabled: active,
    claims: () => open || !hasTrackedSurface(MODAL_SURFACE, OPEN_MODAL),
  });

  return (
    <>
      <button
        ref={button}
        type="button"
        onClick={show}
        aria-label="All audio tools"
        title={chord ? `All audio tools (${chord})` : "All audio tools"}
        className="inline-flex min-h-[calc(34px*var(--ui-space-scale,1))] shrink-0 cursor-pointer items-center gap-1.5 rounded-full bg-wash-5 px-3 py-1 text-ui-13 font-medium text-muted-foreground outline-none transition-colors [-webkit-tap-highlight-color:transparent] hover:bg-wash-10 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring @max-[30rem]/header:size-[calc(34px*var(--ui-space-scale,1))] @max-[30rem]/header:justify-center @max-[30rem]/header:px-0 in-data-window-buttons:@max-[58rem]/header:size-[calc(34px*var(--ui-space-scale,1))] in-data-window-buttons:@max-[58rem]/header:justify-center in-data-window-buttons:@max-[58rem]/header:px-0"
      >
        <HugeiconsIcon icon={GridViewIcon} strokeWidth={1.8} className="size-3.5 shrink-0" />
        <span className="@max-[30rem]/header:hidden in-data-window-buttons:@max-[58rem]/header:hidden">All tools</span>
      </button>

      <Dialog open={active && open} onOpenChange={setOpen}>
        <DialogContent
          showCloseButton={false}
          aria-describedby={undefined}
          onCloseAutoFocus={(event) => {
            event.preventDefault();
            if (document.activeElement !== document.body) return;
            const from = opener.current;
            (from?.isConnected && from !== document.body ? from : button.current)?.focus({
              preventScroll: true,
            });
          }}
          className="grid-cols-1 content-start gap-0 overflow-hidden border border-transparent bg-popover p-0 shadow-[var(--popup-shadow)] sm:max-w-[min(calc(30rem*var(--ui-space-scale,1)),calc(100%-2rem))] sm:rounded-[24px]"
        >
          <DialogTitle className="sr-only">Jump to an audio tool</DialogTitle>
          <Command label="Audio tools" filter={matchesTool} className="min-h-0 bg-transparent p-2">
            <div className="flex min-w-0 items-start gap-1.5 [&>[data-slot=command-input-wrapper]]:min-w-0 [&>[data-slot=command-input-wrapper]]:flex-1">
              <CommandInput
                autoFocus={true}
                maxLength={200}
                placeholder="Jump to any audio tool (podcast, story, stems, clone…)"
              />
              <button
                type="button"
                onClick={() => setOpen(false)}
                aria-label="Close"
                className="grid size-9 shrink-0 cursor-pointer place-items-center rounded-full text-muted-foreground outline-none transition-colors hover:bg-wash-8 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
              >
                <HugeiconsIcon icon={Cancel01Icon} strokeWidth={1.9} className="size-4" />
              </button>
            </div>
            <CommandList className="max-h-[min(24rem,60dvh)] overscroll-contain max-sm:max-h-none max-sm:flex-1">
              <CommandEmpty className="text-ui-14 text-muted-foreground">
                No audio tool matches that.
              </CommandEmpty>
              {ALL_AUDIO_TOOLS.map(({ id, name, label, description, icon, keywords }) => (
                <CommandItem
                  key={id}
                  value={name}
                  keywords={[label, description, keywords ?? ""]}
                  data-checked={id === current}
                  aria-current={id === current ? "page" : undefined}
                  onSelect={() => {
                    setOpen(false);
                    onPick(id);
                  }}
                  className="cursor-pointer gap-3 rounded-[16px]"
                >
                  <HugeiconsIcon icon={icon} strokeWidth={1.8} className="size-4.5" />
                  <span className="min-w-0 flex-1">
                    <span className="block truncate text-ui-14 font-medium">{name}</span>
                    <span title={description} className="block truncate text-ui-12p5 text-muted-foreground">
                      {description}
                    </span>
                  </span>
                </CommandItem>
              ))}
            </CommandList>
          </Command>
        </DialogContent>
      </Dialog>
    </>
  );
}
