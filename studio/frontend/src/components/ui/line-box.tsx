// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type * as React from "react";

import { useSingleLine } from "@/hooks/use-single-line";
import { cn } from "@/lib/utils";

export function LineBox({
  as: Tag = "div",
  className,
  ...props
}: React.HTMLAttributes<HTMLElement> & { as?: "code" | "div" | "p" }) {
  const [ref, single] = useSingleLine<HTMLElement>();
  return (
    <Tag
      ref={ref}
      className={cn(className, single ? "rounded-full" : "rounded-lg")}
      {...props}
    />
  );
}
