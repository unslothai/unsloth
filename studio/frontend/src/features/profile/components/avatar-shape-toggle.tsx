// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ReactElement } from "react";
import { SegmentedControl } from "@/components/segmented-control";
import { cn } from "@/lib/utils";

type Option<T extends string> = { value: T; label: string };

/** Studio's standard segmented toggle, sized to its labels rather than the row. */
export function AvatarShapeToggle<T extends string>({
  value,
  options,
  onChange,
  label,
  className,
}: {
  value: T;
  options: readonly [Option<T>, Option<T>, ...Option<T>[]];
  onChange: (value: T) => void;
  label: string;
  className?: string;
}): ReactElement {
  return (
    <SegmentedControl
      value={value}
      options={options}
      onValueChange={onChange}
      ariaLabel={label}
      className={cn("w-fit [&>label]:flex-none [&>label>span]:px-5", className)}
    />
  );
}
