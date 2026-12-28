// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { cn } from "@/lib/utils";

const rem = (size: number) => `calc(${size}rem * var(--ui-space-scale, 1))`;

const FADE = `radial-gradient(circle at calc(100% - ${rem(3.5)}) ${rem(2)}, rgb(0 0 0 / 0.91), rgb(0 0 0 / 0.84) ${rem(2)}, rgb(0 0 0 / 0.63) ${rem(4)}, rgb(0 0 0 / 0.34) ${rem(6)}, rgb(0 0 0 / 0.12) ${rem(8)}, rgb(0 0 0 / 0.02) ${rem(10)}, transparent ${rem(11.5)})`;

export function CardGlow({
  colours: [one, two],
  className,
}: { colours: readonly [string, string]; className?: string }) {
  return (
    <span
      aria-hidden={true}
      className={cn("absolute inset-0 rounded-[inherit]", className)}
      style={{
        background: `linear-gradient(140deg, ${one} 25%, ${two} 75%) right ${rem(-9)} top ${rem(-10.5)} / ${rem(25)} ${rem(25)} no-repeat`,
        maskImage: FADE,
        WebkitMaskImage: FADE,
      }}
    />
  );
}
