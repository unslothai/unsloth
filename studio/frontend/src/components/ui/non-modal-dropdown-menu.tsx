// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ComponentProps, ReactNode, RefObject } from "react";
import { useEffect, useRef, useState } from "react";

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { MenuDismissGuard } from "@/lib/menu-dismiss-guard";

/** Pass list items as a function so they are built only once the menu opens. */
export function NonModalDropdownMenu({
  trigger,
  children,
  onCloseAutoFocus,
  ...contentProps
}: {
  trigger: (ref: RefObject<HTMLButtonElement | null>) => ReactNode;
  children: ReactNode | (() => ReactNode);
} & Omit<ComponentProps<typeof DropdownMenuContent>, "children">) {
  const triggerRef = useRef<HTMLButtonElement>(null);
  // `open` gates the guard: the content outlives the close, and a lingering guard swallows the next click.
  const [open, setOpen] = useState(false);
  const [opened, setOpened] = useState(false);
  if (open && !opened) setOpened(true);
  const closedByScroll = useRef(false);
  useEffect(() => {
    if (!open) return;
    const onScroll = (event: Event) => {
      const trigger = triggerRef.current;
      const target = event.target;
      if (!trigger || !(target instanceof Node) || !target.contains(trigger)) return;
      closedByScroll.current = true;
      setOpen(false);
    };
    document.addEventListener("scroll", onScroll, { capture: true, passive: true });
    return () => document.removeEventListener("scroll", onScroll, { capture: true });
  }, [open]);
  return (
    <DropdownMenu modal={false} open={open} onOpenChange={setOpen}>
      <DropdownMenuTrigger asChild={true}>
        {trigger(triggerRef)}
      </DropdownMenuTrigger>
      {opened ? (
        <DropdownMenuContent
          {...contentProps}
          onCloseAutoFocus={(event) => {
            onCloseAutoFocus?.(event);
            if (!closedByScroll.current) return;
            closedByScroll.current = false;
            if (event.defaultPrevented) return;
            event.preventDefault();
            const active = document.activeElement;
            const claimedByTheUser =
              active !== null &&
              active !== document.body &&
              active !== document.documentElement &&
              active.closest("[data-slot='dropdown-menu-content']") === null;
            if (claimedByTheUser) return;
            triggerRef.current?.focus({ preventScroll: true });
          }}
        >
          {/* The guard's arming survives this unmount, as `arm` registers on `document`. */}
          {open ? <MenuDismissGuard triggerRef={triggerRef} /> : null}
          {typeof children === "function" ? children() : children}
        </DropdownMenuContent>
      ) : null}
    </DropdownMenu>
  );
}
