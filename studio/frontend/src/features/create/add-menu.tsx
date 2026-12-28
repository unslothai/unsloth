// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { Fragment, useRef, useState } from "react";

import { ClearCornerCards } from "@/components/clear-corner-cards";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Popover } from "@/components/ui/popover";
import type { LibraryItem } from "@/features/library";
import { cn } from "@/lib/utils";

import { COMPOSER_CHIP, ComposerPopover, promptBox } from "./composer";
import { PictureGrid } from "./picture-thumbs";

export interface AddChoice {
  id: string;
  label: string;
  icon: IconSvgElement;
  blocked?: string | true;
  apart?: boolean;
  onPick?: () => void;
  file?: { accept: string; onFile: (file: File) => void };
  grid?: {
    title: string;
    kind?: "image" | "video";
    onFile?: (file: File) => void;
    onItem: (item: LibraryItem) => void;
  };
}

export function AddMenu({
  active,
  title,
  choices,
  picking = null,
  onPicking,
  needs,
}: {
  active: boolean;
  title?: string;
  choices: readonly AddChoice[];
  picking?: string | null;
  onPicking?: (id: string | null) => void;
  needs?: { id: string; label: string };
}) {
  const button = useRef<HTMLButtonElement>(null);
  const input = useRef<HTMLInputElement>(null);
  const read = useRef<((file: File) => void) | null>(null);
  // Opened once the menu is gone, whose last focus would close it again.
  const next = useRef<string | null>(null);
  const [open, setOpen] = useState(false);
  const [gap, setGap] = useState(8);
  const opened = active && choices.find(({ id }) => id === picking);
  const grid = opened ? opened.grid : undefined;
  const focusPrompt = () => promptBox(button.current)?.focus();

  const pick = ({ id, file, grid, onPick }: AddChoice) => {
    if (onPick) onPick();
    else if (grid) next.current = id;
    else if (file && input.current) {
      read.current = file.onFile;
      input.current.accept = file.accept;
      input.current.click();
    }
  };
  const toggle = (show: boolean) => {
    if (show && needs) return onPicking?.(needs.id);
    const own = button.current?.getBoundingClientRect();
    const bar = button.current
      ?.closest(".create-composer")
      ?.getBoundingClientRect();
    if (show && own && bar) setGap(own.y - bar.y + 8);
    setOpen(show);
  };
  return (
    <>
      <input
        ref={input}
        type="file"
        aria-label="Add a file"
        className="hidden"
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = "";
          if (file) read.current?.(file);
        }}
      />
      <DropdownMenu open={active && open} onOpenChange={toggle}>
        <DropdownMenuTrigger asChild={true}>
          <Button
            ref={button}
            type="button"
            variant="ghost"
            aria-label={needs?.label ?? "Add"}
            aria-expanded={open || Boolean(grid)}
            title={needs ? undefined : "Add"}
            className={cn(
              COMPOSER_CHIP,
              needs
                ? "create-pop ring-1 ring-inset ring-control-accent/60"
                : "w-[calc(34px*var(--ui-space-scale,1))] bg-transparent px-0",
            )}
          >
            <HugeiconsIcon
              icon={PlusSignIcon}
              strokeWidth={1.75}
              className="size-[calc(20px*var(--ui-space-scale,1))]"
            />
            {needs && <span data-chip-name={true}>{needs.label}</span>}
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent
          side="top"
          align="start"
          sideOffset={gap}
          onCloseAutoFocus={(event) => {
            event.preventDefault();
            if (next.current) onPicking?.(next.current);
            else focusPrompt();
            next.current = null;
          }}
          className="unsloth-plus-menu sidebar-row-menu create-menu create-pill-menu w-auto min-w-60"
        >
          <ClearCornerCards of=".create-pill-menu" />
          {title && <DropdownMenuLabel>{title}</DropdownMenuLabel>}
          {choices.map((choice) => (
            <Fragment key={choice.id}>
              {choice.apart && <DropdownMenuSeparator />}
              <DropdownMenuItem
                disabled={Boolean(choice.blocked)}
                onSelect={() => pick(choice)}
                className="data-[disabled]:text-muted-foreground/60 data-[disabled]:opacity-100"
              >
                <HugeiconsIcon icon={choice.icon} strokeWidth={1.75} />
                <span className="flex-1 whitespace-nowrap">{choice.label}</span>
                {typeof choice.blocked === "string" && (
                  <span className="whitespace-nowrap pl-4 text-ui-12 text-muted-foreground">
                    {choice.blocked}
                  </span>
                )}
              </DropdownMenuItem>
            </Fragment>
          ))}
        </DropdownMenuContent>
      </DropdownMenu>
      <Popover
        open={Boolean(grid)}
        onOpenChange={(show) => !show && onPicking?.(null)}
      >
        <ComposerPopover
          button={button}
          aria-label={grid?.title}
          onCloseAutoFocus={(event) => {
            event.preventDefault();
            focusPrompt();
          }}
          className="w-104 gap-3 outline-none"
        >
          <p className="px-1 text-ui-14 font-medium">{grid?.title}</p>
          {grid && (
            <PictureGrid
              active={true}
              kind={grid.kind ?? "image"}
              onFile={
                grid.onFile &&
                ((file) => {
                  onPicking?.(null);
                  grid.onFile?.(file);
                })
              }
              onPick={(item) => {
                onPicking?.(null);
                grid.onItem(item);
              }}
            />
          )}
        </ComposerPopover>
      </Popover>
    </>
  );
}
