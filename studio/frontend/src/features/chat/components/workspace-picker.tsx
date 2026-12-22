// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ListScrollbar } from "@/components/assistant-ui/composer-model-picker/list-scrollbar";
import { DropdownMenuContent } from "@/components/ui/dropdown-menu";
import { isImeComposing } from "@/features/settings";
import { MenuTickIcon } from "@/lib/tick-icon";
import { cn } from "@/lib/utils";
import { Search01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import {
  type KeyboardEvent as ReactKeyboardEvent,
  type ReactNode,
  type RefObject,
  useEffect,
  useRef,
} from "react";

export const ROW_BUTTON =
  "flex h-[calc(24px*var(--ui-space-scale,1))] min-w-0 cursor-pointer select-none items-center gap-1.5 rounded-full px-2.5 font-medium transition-colors hover:bg-accent hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-40";
export const ROW_ICON = "size-[calc(14px*var(--ui-space-scale,1))] shrink-0";
export const PILL = `${ROW_BUTTON} data-[state=open]:bg-accent data-[state=open]:text-foreground`;

const PICKER = "unsloth-plus-menu workspace-picker-menu";
const PICKER_ICON = "workspace-picker-icon";

export function Tick() {
  return (
    <HugeiconsIcon
      icon={MenuTickIcon}
      strokeWidth={2}
      className="ml-auto size-4 shrink-0"
    />
  );
}

const menuRows = (from: Element): HTMLElement[] =>
  Array.from(
    from
      .closest('[role="menu"]')
      ?.querySelectorAll<HTMLElement>(
        '[role="menuitem"]:not([data-disabled])',
      ) ?? [],
  );

export function MenuSearch({
  value,
  onChange,
  placeholder,
}: { value: string; onChange: (value: string) => void; placeholder: string }) {
  const input = useRef<HTMLInputElement | null>(null);
  useEffect(() => {
    if (!window.matchMedia("(hover: hover)").matches) return;
    const frame = requestAnimationFrame(() => input.current?.focus());
    return () => cancelAnimationFrame(frame);
  }, []);
  return (
    <div className="workspace-picker-search">
      <HugeiconsIcon
        icon={Search01Icon}
        strokeWidth={1.75}
        className={cn(PICKER_ICON, "text-muted-foreground")}
      />
      <input
        ref={input}
        data-menu-search=""
        type="text"
        value={value}
        aria-label={placeholder}
        placeholder={placeholder}
        autoComplete="off"
        spellCheck={false}
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={(event) => {
          if (["Escape", "Tab"].includes(event.key)) return;
          event.stopPropagation();
          if (isImeComposing(event.nativeEvent)) return;
          const rows = menuRows(event.currentTarget);
          if (event.key === "ArrowDown" || event.key === "ArrowUp") {
            event.preventDefault();
            rows.at(event.key === "ArrowDown" ? 0 : -1)?.focus();
          } else if (event.key === "Enter" && value.trim()) {
            event.preventDefault();
            rows.find((row) => row.closest(".workspace-picker-list"))?.click();
          }
        }}
        className="h-full min-w-0 flex-1 bg-transparent outline-none placeholder:text-muted-foreground"
      />
    </div>
  );
}

export function Note({ children }: { children: ReactNode }) {
  return (
    <p className="workspace-picker-note text-muted-foreground">{children}</p>
  );
}

export function PickerIcon({ icon }: { icon: IconSvgElement }) {
  return (
    <HugeiconsIcon icon={icon} strokeWidth={1.75} className={PICKER_ICON} />
  );
}

const MIN_MENU_ROOM = 260;

export type Placement = { side: "top" | "bottom"; alignOffset: number };
const MENU_WIDTH = 272;
const EDGE = 8;

export function placeMenu(trigger: HTMLElement | null): Placement {
  const rect = trigger?.getBoundingClientRect();
  if (!rect) return { side: "bottom", alignOffset: 0 };
  const below = window.innerHeight - rect.bottom;
  const scale =
    Number.parseFloat(
      getComputedStyle(document.documentElement).getPropertyValue(
        "--ui-space-scale",
      ),
    ) || 1;
  const past = rect.left + MENU_WIDTH * scale + EDGE - window.innerWidth;
  return {
    side: below < MIN_MENU_ROOM && rect.top > below ? "top" : "bottom",
    alignOffset: -Math.max(0, Math.min(past, rect.left - EDGE)),
  };
}

function returnToSearch(event: ReactKeyboardEvent<HTMLDivElement>): void {
  const target = event.target as HTMLElement;
  if (target.matches("[data-menu-search]")) return;
  const types =
    event.key.length === 1 &&
    event.key !== " " &&
    !event.ctrlKey &&
    !event.metaKey &&
    !event.altKey;
  const leaves =
    event.key === "ArrowUp" && menuRows(event.currentTarget)[0] === target;
  if (!types && !leaves && event.key !== "Backspace") return;
  const input =
    event.currentTarget.querySelector<HTMLInputElement>("[data-menu-search]");
  if (!input) return;
  event.stopPropagation();
  if (leaves) event.preventDefault();
  input.focus();
}

export function PickerMenu({
  trigger,
  placement,
  onClosed,
  children,
}: {
  trigger: RefObject<HTMLButtonElement | null>;
  placement: Placement;
  onClosed?: () => void;
  children: ReactNode;
}) {
  return (
    <DropdownMenuContent
      side={placement.side}
      alignOffset={placement.alignOffset}
      align="start"
      sideOffset={6}
      onKeyDownCapture={returnToSearch}
      avoidCollisions={false}
      collisionPadding={8}
      className={cn(PICKER, "w-[calc(272px*var(--ui-space-scale,1))]")}
      onCloseAutoFocus={(event) => {
        onClosed?.();
        // Without this the browser treats focus returning from the search box as keyboard focus.
        event.preventDefault();
        trigger.current?.focus({
          preventScroll: true,
          focusVisible: false,
        } as FocusOptions);
      }}
    >
      {children}
    </DropdownMenuContent>
  );
}

export function PickerList({ children }: { children: ReactNode }) {
  const list = useRef<HTMLDivElement | null>(null);
  return (
    <div className="workspace-picker-scroll">
      <div ref={list} className="workspace-picker-list">
        {children}
      </div>
      <ListScrollbar target={list} edge={true} />
    </div>
  );
}
