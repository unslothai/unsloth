// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { PICKER_FOCUS_VISIBLE_CLASS } from "@/components/resource-picker/picker-focus";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { InformationCircleIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ReactNode } from "react";

/** The "i" beside a setting. With `docsHref` the tooltip ends in a link, so it stays hoverable. */
export function FieldHint({
  text,
  label,
  docsHref,
}: {
  text: ReactNode;
  label: string;
  docsHref?: string;
}) {
  const t = useT();
  return (
    <Tooltip disableHoverableContent={docsHref ? false : undefined}>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          aria-label={label}
          className={cn(
            "rounded-sm text-foreground/70 hover:text-foreground",
            PICKER_FOCUS_VISIBLE_CLASS,
          )}
        >
          <HugeiconsIcon icon={InformationCircleIcon} className="size-3" />
        </button>
      </TooltipTrigger>
      <TooltipContent className="max-w-xs">
        {text}
        {docsHref && (
          <>
            {" "}
            <a
              href={docsHref}
              target="_blank"
              rel="noopener noreferrer"
              className="text-primary underline"
            >
              {t("studio.params.readMore")}
            </a>
          </>
        )}
      </TooltipContent>
    </Tooltip>
  );
}
