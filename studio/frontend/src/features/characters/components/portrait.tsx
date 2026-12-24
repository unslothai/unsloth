// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { cn } from "@/lib/utils";
import type { CSSProperties, MouseEvent } from "react";
import type { AvatarKind } from "../api";
import { useAvatarUrl, useIsCutout } from "../images";
import { RAISED_SURFACE } from "@/features/library/surface";
import { initials, nameHue } from "./portrait-monogram";

/** Whose avatar to show: a Character, Persona or ResolvedPersona fits as is. */
export type PortraitSubject = {
  id: string | null | undefined;
  name: string;
  hasAvatar: boolean;
  avatarRev: number;
  assistant?: { emoji?: string } | null;
};

type PortraitProps = {
  kind?: AvatarKind;
  subject: PortraitSubject;
  className?: string;
  /** "avatar" crops to the face area (top), "card" fills a portrait frame. */
  variant?: "avatar" | "card";
  onClick?: (event: MouseEvent<HTMLElement>) => void;
  label?: string;
  imageUrl?: string | null;
  dimmed?: boolean;
  /** An avatar on a transparent background shows whole, standing on the frame's bottom, with no tile behind it. */
  cutout?: boolean;
  liftEmoji?: boolean;
};

/** A character's or persona's avatar, or a tinted monogram when there is none. */
export function Portrait({
  kind = "character",
  subject,
  className,
  variant = "avatar",
  onClick,
  label,
  imageUrl,
  dimmed,
  cutout: allowCutout = false,
  liftEmoji = false,
}: PortraitProps) {
  const { id, name, hasAvatar, avatarRev } = subject;
  const loaded = useAvatarUrl(kind, id, avatarRev, hasAvatar && imageUrl === undefined);
  const url = imageUrl === undefined ? loaded : imageUrl;
  const cutout = useIsCutout(url, allowCutout);
  const hue = nameHue(name);
  const emoji = subject.assistant?.emoji?.trim();
  const neutral = Boolean(subject.assistant);
  const style: CSSProperties | undefined = neutral
    ? undefined
    : { background: `linear-gradient(150deg, hsl(${hue} 42% 62%), hsl(${(hue + 28) % 360} 46% 40%))` };
  const content = url ? (
    <img
      src={url}
      alt=""
      draggable={false}
      className={cn(
        "size-full",
        cutout ? "object-contain object-bottom" : "object-cover",
        !cutout && (variant === "avatar" ? "object-[50%_18%]" : "object-[50%_22%]"),
      )}
    />
  ) : (
    <span
      aria-hidden={true}
      className={cn(
        "flex size-full select-none items-center justify-center font-heading font-semibold leading-none",
        neutral ? "text-foreground/80" : "text-white/95",
        // Sized by the frame (a container), so a monogram fills a 20px dot and a full card alike.
        variant === "card" ? "text-[30cqw]" : "text-[40cqw]",
        emoji && liftEmoji && "pb-[32%]",
      )}
    >
      {emoji ? <span className={cn("leading-none", variant === "card" ? "text-[0.55em]" : "text-[1.2em]")}>{emoji}</span> : initials(name)}
    </span>
  );
  const classes = cn(
    "relative block shrink-0 overflow-hidden transition-[filter,opacity] [container-type:inline-size]",
    !cutout && (neutral && !url ? RAISED_SURFACE : "bg-muted"),
    dimmed && "opacity-55 grayscale-[35%]",
    className,
  );
  if (onClick) {
    return (
      <button
        type="button"
        onClick={onClick}
        aria-label={label ?? name}
        className={cn(
          classes,
          "cursor-zoom-in focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-1",
        )}
        style={url ? undefined : style}
        data-cutout={cutout || undefined}
      >
        {content}
      </button>
    );
  }
  return (
    <span
      className={classes}
      style={url ? undefined : style}
      aria-label={label}
      role={label ? "img" : undefined}
      data-cutout={cutout || undefined}
    >
      {content}
    </span>
  );
}
