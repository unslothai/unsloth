// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { memo, useEffect, useState } from "react";
import { useChatWelcomeShown } from "../chat-background/welcome";
import { useTheme } from "../settings/stores/theme-store";
import { HolidaySnowBand } from "./holiday-snow";
import { useHolidayDecor } from "./holiday-store";

// Where the six glints sit, near the crystal corners, and their delays. Physical sides: the
// layer itself is mirrored in RTL (index.css), which carries the glints with it.
const GLINTS = [
  { left: "4%", bottom: "16%", delay: 0 },
  { left: "12%", bottom: "38%", delay: 1.7 },
  { left: "21%", bottom: "9%", delay: 4.2 },
  { right: "6%", top: "18%", delay: 0.8 },
  { right: "15%", top: "9%", delay: 3.1 },
  { right: "3%", bottom: "22%", delay: 2.4 },
] as const;

/** Two holly leaves and three berries. Static SVG; sits on the snowcap's start end by default. */
export function HolidayHolly({
  className = "holiday-holly",
}: {
  className?: string;
}) {
  return (
    <svg
      aria-hidden="true"
      viewBox="0 0 58 40"
      className={className}
      data-testid="holiday-holly"
    >
      <path
        d="M28 24c-6-2-10-8-20-6 3 2 2 5 5 6-3 1-4 4-1 6 4-3 9-3 16-6z"
        fill="#1f7a2c"
      />
      <path
        d="M30 24c5-4 7-11 17-12-2 3 0 5-3 7 3 0 5 3 2 6-4-2-9-1-16-1z"
        fill="#2a8f39"
      />
      <path
        d="M28 24c-6-2-10-8-20-6M30 24c5-4 7-11 17-12"
        stroke="#5fdc78"
        strokeWidth="1"
        fill="none"
        opacity=".6"
      />
      <circle cx="26" cy="27" r="4.2" fill="#d6261c" />
      <circle cx="33" cy="28" r="4" fill="#e8372b" />
      <circle cx="29.5" cy="22" r="3.8" fill="#ff5247" />
      <path
        d="M24.8 25.6h.01M31.8 26.7h.01M28.4 20.8h.01"
        stroke="#fff"
        strokeWidth="2.1"
        strokeLinecap="round"
        opacity=".8"
      />
    </svg>
  );
}

/**
 * Holiday dressing for a composer, rendered inside `.unsloth-composer-surface`: a snowcap
 * on the top edge, holly at Christmas, rime in two corners, an icy inner edge and six glints (the frost setting),
 * and with `snowBand`, on the new-chat screen, snow falling onto the cap from above (the
 * snow setting). The rime tiles are painted once per mode by frost-texture.ts (loaded on use).
 */
export const HolidayComposerFrost = memo(function HolidayComposerFrost({
  snowBand = false,
}: {
  snowBand?: boolean;
}) {
  // The holly sits on 40% of composers, rolled once per mount (each new chat), like the greeting's.
  const [holly] = useState(() => Math.random() < 0.4);
  const { frost, phase } = useHolidayDecor();
  const welcome = useChatWelcomeShown();
  const { resolved } = useTheme();

  useEffect(() => {
    if (!frost) {
      return;
    }
    let cancelled = false;
    import("./frost-texture").then(({ applyFrost }) => {
      if (!cancelled) {
        applyFrost(resolved);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [frost, resolved]);

  const band = snowBand && welcome ? <HolidaySnowBand /> : null;
  if (!frost) {
    return band;
  }
  return (
    <>
      {band}
      <span aria-hidden="true" className="holiday-snowcap" />
      <span
        aria-hidden="true"
        className="holiday-frost"
        data-testid="holiday-frost"
      >
        {GLINTS.map(({ delay, ...at }) => (
          <span
            key={delay}
            className="holiday-glint"
            style={{ ...at, animationDelay: `${delay}s` }}
          />
        ))}
      </span>
      {phase === "christmas" && holly && <HolidayHolly />}
    </>
  );
});
