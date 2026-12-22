// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ReactElement } from "react";
import { publicAssetUrl } from "@/components/mascot-img";
import { cn } from "@/lib/utils";

/** The Telegram logo Connectors shows. */
export function TelegramLogo({ className, alt = "" }: { className?: string; alt?: string }): ReactElement {
  return (
    <img
      src={publicAssetUrl("connector-logos/telegram.svg")}
      alt={alt}
      className={cn("size-4 shrink-0", className)}
      draggable={false}
    />
  );
}
