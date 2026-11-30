// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/* eslint-disable react-refresh/only-export-components */

import { type VariantProps, cva } from "class-variance-authority";
import { Slot } from "radix-ui";
import type * as React from "react";

import { cn } from "@/lib/utils";

export const buttonVariants = cva(
  "focus-visible:border-ring dark:focus-visible:border-ring aria-invalid:ring-destructive/20 dark:aria-invalid:ring-destructive/40 aria-invalid:border-destructive dark:aria-invalid:border-destructive/50 rounded-full border border-transparent text-sm font-medium aria-invalid:ring-[3px] [&_svg:not([class*='size-'])]:size-4 inline-flex items-center justify-center whitespace-nowrap transition-all disabled:cursor-default disabled:opacity-50 [&_svg]:pointer-events-none shrink-0 [&_svg]:shrink-0 outline-none group/button select-none cursor-pointer",
  {
    variants: {
      variant: {
        default: "bg-secondary text-secondary-foreground hover:bg-secondary/80",
        dark: "bg-action text-background hover:bg-action/85",
        primary: "bg-primary text-primary-foreground hover:bg-primary/80",
        // Filled, not bordered: a border is reserved for fields and value pickers (`picker`).
        outline:
          "btn-fill hover:text-foreground aria-expanded:bg-muted aria-expanded:text-foreground",
        // A menu trigger that shows the current value, dressed as a select trigger.
        picker:
          "border-border bg-background hover:bg-accent/50 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] hover:text-foreground aria-expanded:text-foreground",
        secondary:
          "bg-secondary text-secondary-foreground hover:bg-secondary/80 aria-expanded:bg-secondary aria-expanded:text-secondary-foreground",
        ghost:
          "hover:bg-muted hover:text-foreground dark:hover:bg-muted/50 aria-expanded:bg-muted aria-expanded:text-foreground",
        // Neutral grey at rest, unlike `secondary`, whose token carries a hue in some themes.
        muted: "bg-muted text-foreground hover:bg-muted/80",
        // Rebinds --destructive on the button so callers' destructive classes share its shade.
        destructive:
          "[--destructive:var(--destructive-button)] bg-destructive/10 hover:bg-destructive/15 focus-visible:ring-destructive/20 dark:focus-visible:ring-destructive/40 text-destructive focus-visible:border-destructive/40",
        link: "text-foreground underline-offset-4 hover:underline",
      },
      size: {
        default:
          "h-9 gap-1.5 px-3 has-data-[icon=inline-end]:pr-2.5 has-data-[icon=inline-start]:pl-2.5",
        xs: "h-6 gap-1 px-2.5 text-xs has-data-[icon=inline-end]:pr-2 has-data-[icon=inline-start]:pl-2 [&_svg:not([class*='size-'])]:size-3",
        sm: "h-8 gap-1 px-3 has-data-[icon=inline-end]:pr-2 has-data-[icon=inline-start]:pl-2",
        lg: "h-10 gap-1.5 px-4 has-data-[icon=inline-end]:pr-3 has-data-[icon=inline-start]:pl-3",
        icon: "size-9",
        "icon-xs": "size-6 [&_svg:not([class*='size-'])]:size-3",
        "icon-sm": "size-8",
        "icon-lg": "size-10",
        // Screen actions (startup, update): taller than `lg`; height comes from the label.
        hero: "h-auto rounded-full px-5 py-2.5",
      },
    },
    // Filled: 12px sides, 8px around the label's line at every size; icons add no height. A trailing
    // icon (a dropdown chevron) gets 15px on the label side and 14px on its own, as its glyph sits inset.
    compoundVariants: [
      {
        variant: [
          "default",
          "dark",
          "primary",
          "outline",
          "secondary",
          "muted",
          "destructive",
        ],
        size: ["default", "sm", "lg", "hero"],
        class:
          "h-auto gap-1.5 px-[calc(11px*var(--ui-space-scale,1))] py-[calc(7px*var(--ui-space-scale,1))] has-data-[icon=inline-end]:pr-[calc(11px*var(--ui-space-scale,1))] has-data-[icon=inline-start]:pl-[calc(11px*var(--ui-space-scale,1))] has-[>svg:last-child]:pl-[calc(14px*var(--ui-space-scale,1))] has-[>svg:last-child]:pr-[calc(13px*var(--ui-space-scale,1))] [&_svg]:-my-2",
      },
    ],
    defaultVariants: {
      variant: "default",
      size: "default",
    },
  },
);

export function Button({
  className,
  variant = "default",
  size = "default",
  asChild = false,
  onPointerDown,
  ...props
}: React.ComponentProps<"button"> &
  VariantProps<typeof buttonVariants> & {
    asChild?: boolean;
  }): React.ReactElement {
  const Comp = asChild ? Slot.Root : "button";

  return (
    <Comp
      data-slot="button"
      data-variant={variant}
      data-size={size}
      className={cn(buttonVariants({ variant, size, className }))}
      // Browsers still send a disabled button pointerdown; cancelling it here, after any Radix layer's
      // capture handler, keeps a Radix trigger around it (which skips cancelled events) from opening.
      onPointerDown={
        props.disabled
          ? (event: React.PointerEvent<HTMLButtonElement>) => {
              event.preventDefault();
              onPointerDown?.(event);
            }
          : onPointerDown
      }
      {...props}
    />
  );
}
