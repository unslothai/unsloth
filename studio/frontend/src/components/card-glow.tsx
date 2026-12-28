// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { cn } from "@/lib/utils";

const FADE =
  "radial-gradient(circle at calc(100% - 3.5rem) 2rem, rgb(0 0 0 / 0.91), rgb(0 0 0 / 0.84) 2rem, rgb(0 0 0 / 0.63) 4rem, rgb(0 0 0 / 0.34) 6rem, rgb(0 0 0 / 0.12) 8rem, rgb(0 0 0 / 0.02) 10rem, transparent 11.5rem)";

export function CardGlow({
  colours: [one, two],
  className,
}: { colours: readonly [string, string]; className?: string }) {
  return (
    <span
      aria-hidden={true}
      className={cn("absolute inset-0 rounded-[inherit]", className)}
      style={{
        background: `linear-gradient(140deg, ${one} 25%, ${two} 75%) right -9rem top -10.5rem / 25rem 25rem no-repeat`,
        maskImage: FADE,
        WebkitMaskImage: FADE,
      }}
    />
  );
}
