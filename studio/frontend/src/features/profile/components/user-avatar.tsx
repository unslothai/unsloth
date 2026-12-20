// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { cn } from "@/lib/utils";
import { avatarBgStyle, initialsFromName } from "../utils/avatar-initials";
import {
  useUserProfileStore,
  type AvatarShape,
} from "../stores/user-profile-store";

type UserAvatarProps = {
  name: string;
  imageUrl: string | null;
  size: "sm" | "md" | "lg";
  className?: string;
  shape?: AvatarShape;
};

const SIZE: Record<"sm" | "md" | "lg", string> = {
  sm: "size-9 text-xs",
  md: "size-11 text-sm",
  lg: "size-[calc(106px*var(--ui-space-scale,1))] text-[calc(1.65rem*var(--ui-font-scale,1))]",
};

const SHAPE: Record<AvatarShape, string> = {
  circle: "rounded-full",
  rounded: "rounded-[22%]",
  none: "rounded-none",
};

export function UserAvatar({
  name,
  imageUrl,
  size,
  className,
  shape,
}: UserAvatarProps) {
  const label = initialsFromName(name);
  const storedShape = useUserProfileStore((s) => s.avatarShape);
  const resolved = shape ?? storedShape;
  // Initials have no picture to leave uncropped, so they keep the circle.
  const shapeClass = SHAPE[imageUrl || resolved !== "none" ? resolved : "circle"];

  if (imageUrl) {
    return (
      <span
        className={cn(
          "relative inline-flex shrink-0 overflow-hidden bg-transparent",
          shapeClass,
          SIZE[size],
          className,
        )}
      >
        <img
          src={imageUrl}
          alt=""
          className={cn("size-full", resolved === "none" ? "object-contain" : "object-cover")}
        />
      </span>
    );
  }

  return (
    <span
      style={avatarBgStyle()}
      className={cn(
        "inline-flex shrink-0 items-center justify-center font-semibold",
        shapeClass,
        SIZE[size],
        className,
      )}
      aria-hidden
    >
      {label}
    </span>
  );
}
